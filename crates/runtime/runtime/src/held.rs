//! The values that a device has during a run, and those that stay for the next one.

use crate::moves::{moves, operand, Move};
use crate::store::{sum, Buffer, Device, Room, Share, Store, View};
use crate::{Backend, Block, Compute, Error, Format, Reason, Tensor};
use moonlet::{Name, Type, Value, ValueName};
use moonlet_split::Machine;
use std::collections::HashMap;

pub(crate) enum Held<'a> {
    /// In the memory of the host.
    Host(&'a dyn Backend, HashMap<&'a ValueName, Tensor>),
    Device(Stored<'a>),
}

/// What stays when a run ends: the memories of the device, and the values in them that the next run begins with.
pub(crate) struct Memories<'s> {
    device: &'s dyn Device,
    /// `None` if the values are in the memory of the host.
    store: Option<Box<dyn Store + 's>>,
    kept: Vec<(ValueName, Kept)>,
}

pub(crate) enum Kept {
    Host(Tensor),
    Device(View),
}

impl<'s> Memories<'s> {
    /// Opens the memories, which are empty.
    pub fn open(device: &'s dyn Device, shares: &[Share<'s>]) -> Result<Memories<'s>, Reason> {
        let store = if device.backend().is_some() { None } else { Some(device.open(shares)?) };
        Ok(Memories { device, store, kept: vec![] })
    }

    /// The values that a run begins with: those that [`Memories::keep`] was given.
    pub fn held<'a>(&'a mut self, names: &[&'a ValueName]) -> Result<Held<'a>, Error> {
        let mut kept = std::mem::take(&mut self.kept);
        let mut take = |v: &ValueName| kept.iter().position(|(k, _)| k == v).map(|k| kept.swap_remove(k).1).ok_or_else(|| Error::NotHere { value: v.clone() });
        let (mut host, mut views) = (HashMap::new(), HashMap::new());
        for v in names {
            match take(v)? {
                Kept::Host(x) => drop(host.insert(*v, x)),
                Kept::Device(x) => drop(views.insert(*v, x)),
            }
        }
        Ok(match (&mut self.store, self.device.backend()) {
            (Some(store), _) => Held::Device(Stored { store: &mut **store, views, aimed: HashMap::new() }),
            (None, Some(b)) => Held::Host(b, host),
            (None, None) => return Err(Error::HostOnly { backend: self.device.name().to_string() }),
        })
    }

    pub fn keep(&mut self, kept: Vec<(ValueName, Kept)>) {
        self.kept = kept;
    }

    /// Copies a kept value to the host.
    pub fn read(&mut self, v: &ValueName) -> Result<Tensor, Reason> {
        match (self.kept.iter().find(|(k, _)| k == v), &mut self.store) {
            (Some((_, Kept::Host(x))), _) => Ok(x.clone()),
            (Some((_, Kept::Device(x))), Some(store)) => store.read(x),
            _ => Err(Error::NotHere { value: v.clone() }.into()),
        }
    }
}

impl<'a> Held<'a> {
    /// All values, for [`Memories::keep`].
    pub fn end(self) -> Vec<(ValueName, Kept)> {
        match self {
            Held::Host(_, all) => all.into_iter().map(|(v, x)| (v.clone(), Kept::Host(x))).collect(),
            Held::Device(s) => s.views.into_iter().map(|(v, x)| (v.clone(), Kept::Device(x))).collect(),
        }
    }

    pub fn get(&mut self, v: &ValueName) -> Result<Tensor, Reason> {
        let none = || Error::NotHere { value: v.clone() };
        match self {
            // this copies nothing
            Held::Host(_, all) => Ok(all.get(v).ok_or_else(none)?.clone()),
            Held::Device(s) => s.store.read(s.views.get(v).ok_or_else(none)?),
        }
    }

    /// `x` has the shape of the local piece.
    pub fn put(&mut self, v: &'a Value, x: Tensor, machine: &Machine) -> Result<(), Reason> {
        match self {
            Held::Host(_, all) => drop(all.insert(&v.name, x)),
            Held::Device(s) => {
                let y = s.place(v, machine)?;
                s.store.write(&y, &x)?;
                s.views.insert(&v.name, y);
            }
        }
        Ok(())
    }

    /// Forgets all values but some.
    pub fn retain(&mut self, keep: impl Fn(&ValueName) -> bool) {
        self.turn(&[], keep).expect("no value is needed");
    }

    /// Forgets all values but some, and then the first value of every pair is what the second one was before. Copies nothing.
    pub fn turn(&mut self, pairs: &[(&'a ValueName, &ValueName)], keep: impl Fn(&ValueName) -> bool) -> Result<(), Error> {
        fn old<X: Clone>(all: &HashMap<&ValueName, X>, v: &ValueName) -> Result<X, Error> {
            all.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() })
        }
        match self {
            Held::Host(_, all) => {
                let new = pairs.iter().map(|(v, from)| Ok((*v, old(all, from)?))).collect::<Result<Vec<_>, Error>>()?;
                all.retain(|v, _| keep(v));
                all.extend(new);
            }
            Held::Device(Stored { store, views, .. }) => {
                let new = pairs.iter().map(|(v, from)| Ok((*v, old(views, from)?))).collect::<Result<Vec<_>, Error>>()?;
                let dead: Vec<_> = views.extract_if(|v, _| !keep(v)).map(|(_, x)| x.buffer).collect();
                views.extend(new);
                for (k, b) in dead.iter().enumerate() {
                    // several values can look at one place
                    if !dead[..k].contains(b) && views.values().all(|x| x.buffer != *b) {
                        store.free(*b);
                    }
                }
            }
        }
        Ok(())
    }

    /// Finds the place for a result that the rounds of a loop make together.
    pub fn begin(&mut self, v: &'a Value, machine: &Machine) -> Result<(), Reason> {
        match self {
            Held::Host(_, all) => drop(all.insert(&v.name, Tensor::full(machine.local_shape(&v.ty)?, 0.0))),
            Held::Device(s) => {
                let y = s.place(v, machine)?;
                s.views.insert(&v.name, y);
            }
        }
        Ok(())
    }

    /// The line that makes `v` next writes it to these cells of `whole`, if the device has memory of its own. Only if both have the same
    /// element type and are in the same memory.
    pub fn aim(&mut self, v: &'a ValueName, whole: &ValueName, cells: &Block) -> Result<(), Error> {
        if let Held::Device(s) = self {
            let y = s.views.get(whole).ok_or_else(|| Error::NotHere { value: whole.clone() })?.part(cells);
            s.aimed.insert(v, y);
        }
        Ok(())
    }

    /// Brings `v` to these cells of `whole`, if it is not there already.
    pub fn join(&mut self, v: &ValueName, whole: &ValueName, cells: &Block) -> Result<(), Reason> {
        let none = |v: &ValueName| Error::NotHere { value: v.clone() };
        match self {
            Held::Host(_, all) => {
                let x = all.get(v).ok_or_else(|| none(v))?.clone();
                let at: Vec<_> = cells.iter().map(|r| r.start).collect();
                all.get_mut(whole).ok_or_else(|| none(whole))?.put(&at, &x);
            }
            Held::Device(s) => {
                // it does not wait for a line that has not made it
                s.aimed.remove(v);
                let (from, to) = (s.views.get(v).ok_or_else(|| none(v))?, s.views.get(whole).ok_or_else(|| none(whole))?.part(cells));
                if *from != to {
                    s.store.copy(from, &to)?;
                }
            }
        }
        Ok(())
    }

    /// Adds `v` to `whole`, which has the same shape and the element type `format`.
    pub fn add(&mut self, v: &ValueName, whole: &ValueName, format: &Format) -> Result<(), Reason> {
        let none = |v: &ValueName| Error::NotHere { value: v.clone() };
        match self {
            Held::Host(_, all) => {
                let x = all.get(v).ok_or_else(|| none(v))?.clone();
                let y = all.get_mut(whole).ok_or_else(|| none(whole))?;
                *y = sum(std::mem::replace(y, Tensor::new(vec![0], vec![])), &x, format)?;
            }
            Held::Device(s) => s.store.add(s.views.get(v).ok_or_else(|| none(v))?, s.views.get(whole).ok_or_else(|| none(whole))?, format)?,
        }
        Ok(())
    }
}

/// Values in the memory of the device. Several can look at the same place, because no cell of a value changes as long as somebody can read it.
pub(crate) struct Stored<'a> {
    store: &'a mut (dyn Store + 'a),
    views: HashMap<&'a ValueName, View>,
    /// Where the line that makes a value has to write it, see [`Held::aim`].
    aimed: HashMap<&'a ValueName, View>,
}

impl<'a> Stored<'a> {
    fn make(&mut self, ty: &Type, machine: &Machine) -> Result<View, Reason> {
        let y = whole(machine, ty)?;
        let buffer = self.store.make(&room(y.cells(), ty))?;
        Ok(View { buffer, ..y })
    }

    /// The place of a result: a new one, if it is not to be written to a certain one.
    fn place(&mut self, v: &Value, machine: &Machine) -> Result<View, Reason> {
        match self.aimed.remove(&v.name) {
            Some(y) => Ok(y),
            None => self.make(&v.ty, machine),
        }
    }

    /// Executes one instruction. `outs` are its results, and `done` says whether nobody needs a value after it.
    pub fn run(&mut self, c: &Compute, outs: impl Iterator<Item = &'a Value>, done: impl Fn(&ValueName) -> bool) -> Result<(), Reason> {
        let held = c.inputs.iter().map(|v| Ok(self.views.get(&v.name).ok_or_else(|| Error::NotHere { value: v.name.clone() })?.clone())).collect::<Result<Vec<_>, Error>>()?;
        let mut outs = outs.peekable();
        let mut made = vec![];
        let first = outs.peek().ok_or(Error::Results { found: 0, expected: 1 })?;
        let aimed = self.aimed.contains_key(&first.name);
        let y = self.aimed.get(&first.name).cloned().map_or_else(|| whole(c.machine, &first.ty), Ok)?;
        match moves(c, &held, &y)?.as_deref() {
            // the result is nothing but cells of the operand
            Some([Move { from, to }]) if *to == y && shares(&c.inputs[0].ty, &held[0], &first.ty, from) => {
                self.views.insert(&first.name, from.clone());
                return Ok(());
            }
            Some(all) => {
                let y = self.place(first, c.machine)?;
                for Move { from, to } in all.iter().filter(|m| m.to.cells() > 0) {
                    self.store.copy(from, &View { buffer: y.buffer, ..to.clone() })?;
                }
                made.push((*first, y));
            }
            None => {
                let mut over = if aimed { None } else { self.over(c, &held, &y, done)? };
                for v in outs {
                    made.push((v, match over.take() {
                        Some(y) => y,
                        None => self.place(v, c.machine)?,
                    }));
                }
                self.compute(c, &held, &made)?;
            }
        }
        for (v, y) in made {
            self.pad(c, &v.ty, &y)?;
            self.views.insert(&v.name, y);
        }
        Ok(())
    }

    /// The place of an operand, if the first result can be written there. `y` is all of that, in a new place.
    fn over(&self, c: &Compute, held: &[View], y: &View, done: impl Fn(&ValueName) -> bool) -> Result<Option<View>, Reason> {
        let inputs = held.iter().enumerate().map(|(k, x)| operand(c, k, x)).collect::<Result<Vec<_>, _>>()?;
        for k in self.store.over(c) {
            let (Some(x), Some(v)) = (held.get(k), c.inputs.get(k)) else { continue };
            let y = View { buffer: x.buffer, start: x.start, axes: y.axes.clone() };
            // nobody reads the old cells after this line, under this name or another one
            let alone = done(&v.name) && self.views.values().filter(|o| o.buffer == x.buffer).count() == 1;
            // every cell of the result comes to the place of the same cell of the operand
            let same = *x == y && v.ty.elem == c.out.elem && v.ty.memory == c.out.memory && inputs[k] == y.part(&c.actual(c.out)?);
            // the other operands that are the same value are read in the same way
            let others = inputs.iter().filter(|o| o.buffer == x.buffer).all(|o| *o == inputs[k]);
            if alone && same && others {
                return Ok(Some(y));
            }
        }
        Ok(None)
    }

    fn compute(&mut self, c: &Compute, held: &[View], made: &[(&Value, View)]) -> Result<(), Reason> {
        let mut inputs = held.iter().enumerate().map(|(k, x)| operand(c, k, x)).collect::<Result<Vec<_>, _>>()?;
        let mut outputs = made.iter().map(|(v, y)| Ok(y.part(&c.actual(&v.ty)?))).collect::<Result<Vec<_>, Error>>()?;
        if outputs.iter().all(|y| y.cells() == 0) {
            return Ok(());
        }
        // copies whose cells are neighbours, if the device needs that
        let (mut lent, mut back) = (vec![], vec![]);
        if !self.store.strided(c) {
            for (x, v) in inputs.iter_mut().zip(&c.inputs).filter(|(x, _)| !x.is_dense()) {
                let near = self.near(x, &v.ty)?;
                self.store.copy(x, &near)?;
                lent.push(near.buffer);
                *x = near;
            }
            for (y, (v, _)) in outputs.iter_mut().zip(made).filter(|(y, _)| !y.is_dense()) {
                let near = self.near(y, &v.ty)?;
                lent.push(near.buffer);
                back.push((near.clone(), std::mem::replace(y, near)));
            }
        }
        self.store.run(c, &inputs, &outputs)?;
        for (near, y) in back {
            self.store.copy(&near, &y)?;
        }
        lent.into_iter().for_each(|b| self.store.free(b));
        Ok(())
    }

    /// A new place for as many cells as `x` has.
    fn near(&mut self, x: &View, ty: &Type) -> Result<View, Reason> {
        let buffer = self.store.make(&room(x.cells(), ty))?;
        Ok(View::whole(buffer, x.axes.iter().map(|a| (a.name.clone(), a.size))))
    }

    /// Writes into the padded cells of a result 0.
    fn pad(&mut self, c: &Compute, ty: &Type, y: &View) -> Result<(), Reason> {
        let mut block: Vec<_> = y.axes.iter().map(|a| 0..a.size).collect();
        for (k, r) in c.actual(ty)?.into_iter().enumerate() {
            if r.end < y.axes[k].size {
                block[k] = r.end..y.axes[k].size;
                self.store.clear(&y.part(&block))?;
            }
            // the padding of the axes before is done
            block[k] = r;
        }
        Ok(())
    }
}

fn room(cells: usize, ty: &Type) -> Room<'_> {
    Room { cells, ty, memory: ty.memory.as_ref() }
}

/// Whether a result that is nothing but the cells `from` of an operand can stay where they are. Not if it belongs into another memory. And not
/// if it is a part of a value in a memory with a name: the rest would stay there with it, and the verifier has not counted that.
fn shares(operand: &Type, held: &View, result: &Type, from: &View) -> bool {
    operand.memory == result.memory && (result.memory.is_none() || from.cells() == held.cells())
}

/// All that a device has of a value, in a buffer that does not exist yet.
pub(crate) fn whole(machine: &Machine, ty: &Type) -> Result<View, Error> {
    Ok(View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(machine.local_shape(ty)?)))
}

/// Whether a device with memory of its own can execute an instruction; if not, why.
pub(crate) fn supports(device: &dyn Device, c: &Compute) -> Result<(), Reason> {
    let held = c.inputs.iter().map(|v| whole(c.machine, &v.ty)).collect::<Result<Vec<_>, _>>()?;
    match moves(c, &held, &whole(c.machine, c.out)?)? {
        Some(_) => Ok(()),
        None => {
            held.iter().enumerate().try_for_each(|(k, x)| operand(c, k, x).map(drop))?;
            device.supports(c)
        }
    }
}

/// What one instruction makes from the local pieces of its inputs, in the memory of a device that has its own.
pub(crate) fn once(device: &dyn Device, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
    let types: Vec<&Type> = std::iter::once(c.out).chain(c.more.iter().copied()).collect();
    let outs: Vec<Value> = types.iter().enumerate().map(|(k, ty)| Value { name: ValueName { base: Name::new("result").expect("a name"), layer: Some(k.into()), suffix: vec![] }, ty: (*ty).clone() }).collect();
    let mut store = device.open(&[])?;
    let mut stored = Stored { store: &mut *store, views: HashMap::new(), aimed: HashMap::new() };
    for (v, x) in c.inputs.iter().zip(inputs) {
        let y = stored.make(&v.ty, c.machine)?;
        stored.store.write(&y, &x)?;
        stored.views.insert(&v.name, y);
    }
    // nobody needs the inputs again, so this also tries what the device says in `Store::over`
    stored.run(c, outs.iter(), |_| true)?;
    outs.iter().map(|v| stored.store.read(&stored.views[&v.name])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::ops::Kind;
    use moonlet_split::DeviceProgram;
    use std::cell::RefCell;
    use test_case::test_case;

    /// A device that writes down what it is asked to do. Every instruction adds its operands and 1.
    #[derive(Default)]
    struct Diary {
        log: RefCell<Vec<String>>,
        over: Vec<usize>,
        strided: bool,
        memories: Vec<Name>,
        able: bool,
        /// Whether reading is written down too.
        reads: bool,
        /// Whether it has an own [`Store::clear`].
        clears: bool,
    }

    struct Memory<'a>(&'a Diary, Vec<Vec<f64>>);

    fn names<'a>(views: impl IntoIterator<Item = &'a View>) -> String {
        views.into_iter().map(|v| format!("#{}", v.buffer.0)).collect::<Vec<_>>().join(" ")
    }

    impl Memory<'_> {
        fn log(&self, what: String) {
            self.0.log.borrow_mut().push(what);
        }
        fn cells(&self, x: &View) -> Vec<f64> {
            x.places().into_iter().map(|p| self.1[x.buffer.0 as usize][p]).collect()
        }
        fn set(&mut self, y: &View, cells: &[f64]) {
            y.places().into_iter().zip(cells).for_each(|(p, v)| self.1[y.buffer.0 as usize][p] = *v);
        }
    }

    impl Store for Memory<'_> {
        fn make(&mut self, room: &Room) -> Result<Buffer, Reason> {
            self.1.push(vec![f64::NAN; room.cells]);
            let place = room.memory.map_or(String::new(), |m| format!(" in {m}"));
            self.log(format!("make #{}{place}", self.1.len() - 1));
            Ok(Buffer(self.1.len() as u32 - 1))
        }
        fn free(&mut self, buffer: Buffer) {
            self.log(format!("free #{}", buffer.0));
        }
        fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
            self.log(format!("write {}", names([to])));
            self.set(to, x.data());
            Ok(())
        }
        fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
            if self.0.reads {
                self.log(format!("read {}", names([from])));
            }
            Ok(Tensor::new(from.shape(), self.cells(from)))
        }
        fn copy(&mut self, from: &View, to: &View) -> Result<(), Reason> {
            self.log(format!("copy {} → {}", names([from]), names([to])));
            self.set(to, &self.cells(from));
            Ok(())
        }
        fn run(&mut self, c: &Compute, inputs: &[View], outputs: &[View]) -> Result<(), Reason> {
            // what a device could ask before the run
            let shapes = |all: &[View]| all.iter().map(View::shape).collect::<Vec<_>>();
            let said = c.shapes()?;
            assert_eq!((said.inputs, said.results), (shapes(inputs), shapes(outputs)));
            self.log(format!("run {} → {}", names(inputs), names(outputs)));
            let x: Vec<_> = inputs.iter().map(|x| self.cells(x)).collect();
            let y: Vec<_> = (0..outputs[0].cells()).map(|k| 1.0 + x.iter().map(|x| x[k % x.len()]).sum::<f64>()).collect();
            self.set(&outputs[0], &y);
            Ok(())
        }
        fn over(&self, _: &Compute) -> Vec<usize> {
            self.0.over.clone()
        }
        fn strided(&self, _: &Compute) -> bool {
            self.0.strided
        }
    }

    /// The same with [`Store::clear`].
    struct Clearing<'a>(Memory<'a>);

    impl Store for Clearing<'_> {
        fn make(&mut self, room: &Room) -> Result<Buffer, Reason> {
            self.0.make(room)
        }
        fn free(&mut self, buffer: Buffer) {
            self.0.free(buffer);
        }
        fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
            self.0.write(to, x)
        }
        fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
            self.0.read(from)
        }
        fn copy(&mut self, from: &View, to: &View) -> Result<(), Reason> {
            self.0.copy(from, to)
        }
        fn run(&mut self, c: &Compute, inputs: &[View], outputs: &[View]) -> Result<(), Reason> {
            self.0.run(c, inputs, outputs)
        }
        fn clear(&mut self, to: &View) -> Result<(), Reason> {
            self.0.log(format!("clear {}", names([to])));
            self.0.set(to, &vec![0.0; to.cells()]);
            Ok(())
        }
    }

    impl Device for Diary {
        fn name(&self) -> &str {
            "diary"
        }
        fn supports(&self, _: &Compute) -> Result<(), Reason> {
            if self.able { Ok(()) } else { Err("nothing is supported".into()) }
        }
        fn open<'a>(&'a self, _: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
            let memory = Memory(self, vec![]);
            Ok(if self.clears { Box::new(Clearing(memory)) } else { Box::new(memory) })
        }
        fn memories(&self) -> &[Name] {
            &self.memories
        }
    }

    fn program(lines: &str) -> DeviceProgram {
        DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n{lines}\n")).unwrap()
    }

    /// Runs the lines on chip 1 and forgets what nobody reads any more, as a run does. A value that is loaded has the cells 1, 2, 3, …
    /// Returns what the device was asked after that, and the last value.
    fn run(device: &Diary, lines: &str) -> (String, Vec<f64>) {
        let p = program(lines);
        let mut memory = Memories::open(device, &[]).unwrap();
        let mut held = memory.held(&[]).unwrap();
        let last = &p.steps.last().unwrap().placed.instr.out.name;
        let mut log = vec![];
        for (k, step) in p.steps.iter().enumerate() {
            let i = &step.placed.instr;
            let later = |v: &ValueName| p.steps[k + 1..].iter().any(|s| s.reads().contains(&v));
            if let Kind::Load { .. } = i.op.kind() {
                let shape = p.machine.local_shape(&i.out.ty).unwrap();
                let cells = (1..=shape.iter().product()).map(|n: usize| n as f64).collect();
                held.put(&i.out, Tensor::new(shape, cells), &p.machine).unwrap();
                device.log.take();
                continue;
            }
            let Held::Device(s) = &mut held else { panic!("a device with memory of its own") };
            s.run(&Compute::new(&p, step, 1).unwrap(), i.outs(), |v| !later(v)).unwrap();
            log.extend(device.log.take());
            held.retain(|v| later(v) || v == last);
            let mut freed = device.log.take();
            freed.sort();
            log.extend(freed);
        }
        (log.join(", "), held.get(last).unwrap().data().to_vec())
    }

    const X: &str = "  chip:ld1: load x ← ext → x : {a:2, b:3} f64 ^\n";

    /// The device is asked nothing: neither to make a place nor to copy.
    #[test_case("select x[a, b] axis=b index=1", "{a:2}" => vec![2.0, 5.0]; "select")]
    #[test_case("cut x[a, b] b→c:2 from=1", "{a:2, c:2}" => vec![2.0, 3.0, 5.0, 6.0]; "cut")]
    #[test_case("cut x[a, b] a→c:1 from=1", "{c:1, b:3}" => vec![4.0, 5.0, 6.0]; "cut along the first axis")]
    #[test_case("rename x[a, b] a→c", "{c:2, b:3}" => vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; "rename")]
    #[test_case("unflatten x[a, b] b→c:3,d:1", "{a:2, c:3, d:1}" => vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; "unflatten")]
    #[test_case("flatten x[a, b] a,b→c", "{c:6}" => vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; "flatten")]
    fn a_result_that_is_a_part_of_the_operand_needs_no_place(op: &str, ty: &str) -> Vec<f64> {
        let (log, y) = run(&Diary::default(), &format!("{X}  chip:e1: {op} → y : {ty} f64 ^  after(chip:ld1)"));
        assert_eq!(log, "");
        y
    }

    const W: &str = "  chip:ld2: load w ← ext → w : {c:1, a:2} f64 ^\n";

    /// `x` has the cells 1 2 3 and 4 5 6, and `w` 1 2. A device need not know the instruction: every operand is one copy.
    #[test_case("join x[a, b], w[c, a] b,c→d", "{a:2, d:4}" => ("make #2, copy #0 → #2, copy #1 → #2, free #0, free #1".into(), vec![1.0, 2.0, 3.0, 1.0, 4.0, 5.0, 6.0, 2.0]); "axes in another order")]
    #[test_case("join w[c, a], x[a, b] c,b→d", "{d:4, a:2}" => ("make #2, copy #1 → #2, copy #0 → #2, free #0, free #1".into(), vec![1.0, 2.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0]); "the order of the line")]
    #[test_case("join x[a, b], x[a, b], x[a, b] b,b,b→d", "{a:2, d:9}" => ("make #2, copy #0 → #2, copy #0 → #2, copy #0 → #2, free #0, free #1".into(), [[1.0, 2.0, 3.0].repeat(3), [4.0, 5.0, 6.0].repeat(3)].concat()); "one value three times")]
    fn values_one_after_the_other(op: &str, ty: &str) -> (String, Vec<f64>) {
        run(&Diary::default(), &format!("{X}{W}  chip:e1: {op} → y : {ty} f64 ^  after(chip:ld1, chip:ld2)"))
    }

    /// The padding of `a` has other numbers in the operands here, and still becomes 0. Chip 1 has only one row that is no padding.
    #[test]
    fn values_with_padding_one_after_the_other() {
        let lines = "  chip:ld1: load x ← ext → x : {a:3▹4/chip, b:2} f64\n  chip:ld2: load w ← ext → w : {c:1, a:3▹4/chip} f64\n  chip:e1: join x[a/chip, b], w[c, a/chip] b,c→d → y : {a:3▹4/chip, d:3} f64  after(chip:ld1, chip:ld2)";
        assert_eq!(run(&Diary::default(), lines).1, [1.0, 2.0, 1.0, 0.0, 0.0, 0.0]);
    }

    /// Asked before a run starts. The verifier would refuse these too.
    #[test_case("{a:2, d:4}" => "ok"; "all cells")]
    #[test_case("{a:2, d:5}" => "d has 5 cells, but the operands have 4 together"; "a cell without a value")]
    #[test_case("{a:2, d:3}" => "d has 3 cells, but the operands have 4 together"; "a value without a cell")]
    #[test_case("{a:2, d:2}" => "d has 2 cells, but the operands have 4 together"; "not even the first operand has room")]
    fn cells_that_are_not_those_of_the_operands(ty: &str) -> String {
        let p = program(&format!("{X}{W}  chip:e1: join x[a, b], w[c, a] b,c→d → y : {ty} f64 ^  after(chip:ld1, chip:ld2)"));
        supports(&Diary::default(), &Compute::new(&p, &p.steps[2], 0).unwrap()).map_or_else(|e| e.to_string(), |()| "ok".to_string())
    }

    /// `b` is not next to `a` in `y`, so no steps of one size go through both.
    #[test]
    fn axes_that_are_put_together_in_another_order_are_copied() {
        let (log, z) = run(&Diary::default(), &format!("{X}  chip:e1: flatten x[a, b] b,a→c → y : {{c:6}} f64 ^  after(chip:ld1)"));
        assert_eq!((log.as_str(), z), ("make #1, copy #0 → #1, free #0", vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
    }

    #[test_case(false => "make #1, make #2, copy #0 → #2, run #2 → #1, free #2, free #0"; "are copied first")]
    #[test_case(true => "make #1, run #0 → #1, free #0"; "are read where they are, if the device can")]
    fn cells_that_are_no_neighbours(strided: bool) -> String {
        let lines = format!("{X}  chip:e1: select x[a, b] axis=b index=1 → y : {{a:2}} f64 ^  after(chip:ld1)\n  chip:e2: silu y[a] → z : {{a:2}} f64 ^  after(chip:e1)");
        let (log, z) = run(&Diary { strided, ..Diary::default() }, &lines);
        assert_eq!(z, [3.0, 6.0]);
        log
    }

    const PADDED: &str = "  chip:ld1: load x ← ext → x : {b:2, a:3} f64 ^\n  chip:pd1: pad x axis=a 3→4 → y : {b:2, a:3▹4} f64 ^  after(chip:ld1)";

    #[test_case(false, "make #1, copy #0 → #1, write #1, free #0"; "from the host")]
    #[test_case(true, "make #1, copy #0 → #1, clear #1, free #0"; "by the device, if it can")]
    fn padding_is_written_after_the_cells(clears: bool, want: &str) {
        let (log, y) = run(&Diary { clears, ..Diary::default() }, PADDED);
        assert_eq!((log.as_str(), y), (want, vec![1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]));
    }

    #[test_case(false => "make #2, make #3, copy #1 → #3, make #4, run #3 → #4, copy #4 → #2, free #3, free #4, write #2, free #1"; "through copies")]
    #[test_case(true => "make #2, run #1 → #2, write #2, free #1"; "directly")]
    fn a_result_with_padding_is_made(strided: bool) -> String {
        let (log, z) = run(&Diary { strided, ..Diary::default() }, &format!("{PADDED}\n  chip:e1: silu y[b, a] → z : {{b:2, a:3▹4}} f64 ^  after(chip:pd1)"));
        assert_eq!(z, [2.0, 3.0, 4.0, 0.0, 5.0, 6.0, 7.0, 0.0]);
        log.split_once("free #0, ").unwrap().1.to_string()
    }

    /// Chip 1 has only padding.
    #[test]
    fn a_device_is_not_asked_to_make_nothing() {
        let ty = "{a:1▹2/chip} f64";
        let (log, y) = run(&Diary::default(), &format!("  chip:ld1: load x ← ext → x : {ty}\n  chip:e1: silu x[a/chip] → y : {ty}  after(chip:ld1)"));
        assert_eq!((log.as_str(), y), ("make #1, write #1, free #0", vec![0.0]));
    }

    const V: &str = "  chip:ld1: load x ← ext → x : {a:2} f64 ^\n";

    #[test_case(0, "  chip:e1: silu x[a] → y : {a:2} f64 ^  after(chip:ld1)" => "run #0 → #0"; "that nobody reads again")]
    #[test_case(0, "  chip:e1: silu x[a] → y : {a:2} f64 ^  after(chip:ld1)\n  chip:e2: add x[a], y[a] → z : {a:2} f64 ^  after(chip:ld1, chip:e1)" => "make #1, run #0 → #1, run #0 #1 → #0, free #1"; "but not of one that is read later")]
    #[test_case(0, "  chip:e1: rename x[a] a→b → r : {b:2} f64 ^  after(chip:ld1)\n  chip:e2: silu x[a] → y : {a:2} f64 ^  after(chip:ld1)\n  chip:e3: silu r[b] → z : {b:2} f64 ^  after(chip:e1)" => "make #1, run #0 → #1, free #1, run #0 → #0"; "but not of one that has another name too")]
    #[test_case(0, "  chip:e1: add x[a], x[a] → y : {a:2} f64 ^  after(chip:ld1)" => "run #0 #0 → #0"; "that is read twice at once")]
    #[test_case(0, "  chip:e1: convert x[a] → y : {a:2} bf16 ^  after(chip:ld1)" => "make #1, run #0 → #1, free #0"; "but not of one of another element type")]
    #[test_case(0, "  chip:e1: sumsq x[a] over=a → y : {} f64 ^  after(chip:ld1)" => "make #1, run #0 → #1, free #0"; "but not of one of another shape")]
    #[test_case(1, "  chip:e1: silu x[a] → y : {a:2} f64 ^  after(chip:ld1)" => "make #1, run #0 → #1, free #0"; "but not of one that is not there")]
    fn a_result_takes_the_place_of_an_operand(over: usize, lines: &str) -> String {
        run(&Diary { over: vec![over], strided: true, ..Diary::default() }, &format!("{V}{lines}")).0
    }

    #[test]
    fn a_device_need_not_support_what_is_only_a_move() {
        let p = program(&format!("{V}  chip:e1: rename x[a] a→b → r : {{b:2}} f64 ^  after(chip:ld1)\n  chip:e2: silu x[a] → y : {{a:2}} f64 ^  after(chip:ld1)"));
        let asked = |k: usize| supports(&Diary::default(), &Compute::new(&p, &p.steps[k], 0).unwrap());
        assert!(asked(1).is_ok());
        assert_eq!(asked(2).unwrap_err().to_string(), "nothing is supported");
    }

    /// There is no operand whose cells could be moved, so the device computes it. Only padding is no work for it here either.
    #[test]
    fn an_instruction_that_reads_nothing() {
        let line = |size: &str| format!("  chip:e1: position axis=a → y : {{a:{size}/chip}} i32");
        let p = program(&line("3▹4"));
        assert!(supports(&Diary { able: true, ..Diary::default() }, &Compute::new(&p, &p.steps[0], 1).unwrap()).is_ok());
        assert_eq!(run(&Diary { strided: true, ..Diary::default() }, &line("3▹4")), ("make #0, run  → #0, write #0".to_string(), vec![1.0, 0.0]));
        assert_eq!(run(&Diary::default(), &line("1▹2")), ("make #0, write #0".to_string(), vec![0.0]));
    }

    #[test]
    fn one_instruction_alone() {
        let p = program(&format!("{V}  chip:e1: silu x[a] → y : {{a:2}} f64 ^  after(chip:ld1)"));
        let made = once(&Diary::default(), &Compute::new(&p, &p.steps[1], 0).unwrap(), vec![Tensor::new(vec![2], vec![5.0, 7.0])]).unwrap();
        assert_eq!(made, [Tensor::new(vec![2], vec![6.0, 8.0])]);
    }

    /// The value `s` is `x` in another memory.
    const IN: &str = "  chip:ld1: load x ← ext → x : {a:2, b:3} f64 ^\n  chip:cp1: copy x[a, b] → s : {a:2, b:3} f64 ^ in l1  after(chip:ld1)\n";

    #[test_case("  chip:cp2: copy s[a, b] → y : {a:2, b:3} f64 ^  after(chip:cp1)" => "make #2, copy #1 → #2, free #1"; "back to the default memory")]
    #[test_case("  chip:e1: silu s[a, b] → y : {a:2, b:3} f64 ^ in l1  after(chip:cp1)" => "run #1 → #1"; "a result in the place of an operand")]
    #[test_case("  chip:e1: silu s[a, b] → y : {a:2, b:3} f64 ^  after(chip:cp1)" => "make #2, run #1 → #2, free #1"; "but not if it belongs into another memory")]
    #[test_case("  chip:e1: rename s[a, b] a→c → y : {c:2, b:3} f64 ^ in l1  after(chip:cp1)" => ""; "another name for the same cells")]
    #[test_case("  chip:e1: select s[a, b] axis=a index=1 → y : {b:3} f64 ^ in l1  after(chip:cp1)" => "make #2 in l1, copy #1 → #2, free #1"; "a part is copied, so that the rest can go")]
    fn in_another_memory(line: &str) -> String {
        let device = Diary { over: vec![0], ..Diary::default() };
        let (log, _) = run(&device, &format!("{IN}{line}"));
        let rest = log.strip_prefix("make #1 in l1, copy #0 → #1, free #0").unwrap();
        rest.strip_prefix(", ").unwrap_or(rest).to_string()
    }

    /// `pad` and `trim` may read in one memory and write in another. Without padding, `trim` keeps all cells, and still has to bring them there.
    #[test_case("pad x axis=a 3→4 → y : {a:3▹4} f64 ^ in l1", "{a:3}" => ("make #1 in l1, copy #0 → #1, write #1, free #0".to_string(), vec![1.0, 2.0, 3.0, 0.0]); "pad")]
    #[test_case("trim x axis=a → y : {a:3} f64 ^ in l1", "{a:3▹4}" => ("make #1 in l1, copy #0 → #1, free #0".to_string(), vec![1.0, 2.0, 3.0]); "trim")]
    fn padding_on_the_way_into_another_memory(line: &str, ty: &str) -> (String, Vec<f64>) {
        run(&Diary::default(), &format!("  chip:ld1: load x ← ext → x : {ty} f64 ^\n  chip:e1: {line}  after(chip:ld1)"))
    }

    #[test]
    fn every_chip_copies_its_own_part() {
        let (log, y) = run(&Diary::default(), "  chip:ld1: load x ← ext → x : {a:2, b:3} f64 ^\n  chip:cp1: copy x[a/chip, b] → y : {a:2/chip, b:3} f64 in l1  after(chip:ld1)");
        assert_eq!((log.as_str(), y), ("make #1 in l1, copy #0 → #1, free #0", vec![4.0, 5.0, 6.0]));
    }

    /// Asked before a run starts.
    #[test_case(&["l1"] => None; "that the device has")]
    #[test_case(&[] => Some("s is in l1, and this device has only the default memory".to_string()); "without others")]
    #[test_case(&["l2", "l3"] => Some("s is in l1, and besides the default memory this device has only l2, l3".to_string()); "with other names")]
    fn a_program_with_a_memory(names: &[&str]) -> Option<String> {
        let p = program(&format!("{IN}  chip:e1: rename s[a, b] a→c → y : {{c:2, b:3}} f64 ^ in l1  after(chip:cp1)"));
        let device = Diary { memories: names.iter().map(|n| Name::new(n).unwrap()).collect(), ..Diary::default() };
        let refused = crate::unsupported(&p, 0, &device);
        // the line that makes it, and the one that reads it
        assert!(refused.is_empty() || refused.len() == 2);
        refused.first().map(|r| r.reason.to_string())
    }

    /// Runs a whole program with loops: what the device is asked after the values are loaded, and what is returned. `x` has the cells 1, 2, 3, …
    fn whole_run(device: &Diary, shape: &[usize], lines: &str) -> (String, Vec<f64>) {
        let dir = std::env::temp_dir().join(format!("moonlet-held-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let x = Tensor::new(shape.to_vec(), (1..=shape.iter().product()).map(|n: usize| n as f64).collect());
        crate::npy::write(&dir.join("x.npy"), &x, &Format::f64()).unwrap();
        let p = program(lines);
        let y = crate::prepare(&p, 1, device, &dir).unwrap().run(&mut Alone).unwrap().remove(0);
        std::fs::remove_dir_all(&dir).unwrap();
        let log = device.log.take().join(", ");
        // without loading, and reading what is returned
        let log = log.strip_prefix("make #0, write #0, ").unwrap();
        (log.rsplit_once(", read #").map_or(log, |l| l.0).to_string(), y.data().to_vec())
    }

    struct Alone;

    impl crate::Transport for Alone {
        fn send(&mut self, _: &crate::Call, _: &Tensor) -> Result<(), Reason> {
            unreachable!()
        }
        fn recv(&mut self, _: &crate::Call, _: &[usize]) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn stop(&mut self, _: &str) {}
    }

    const LOADED: &str = "  chip:ld1: load x ← ext → x : {a:4} f64 ^\n";

    /// Every instruction of the device adds 1. The place of the result is made once, and a piece is written there and not copied. What a round makes for
    /// itself is freed before the next one.
    #[test_case("loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/i] → p : {a:4/i} f64 ^chip
    yield p" => ("make #1, run #0 → #1, run #0 → #1, free #0".into(), vec![2.0, 3.0, 4.0, 5.0]); "pieces")]
    #[test_case("loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/i] → q : {a:4/i} f64 ^chip
    chip:e2: silu q[a/i] → p : {a:4/i} f64 ^chip  after(chip:e1)
    yield p" => ("make #1, make #2, run #0 → #2, run #2 → #1, free #2, make #3, run #0 → #3, run #3 → #1, free #3, free #0".into(), vec![3.0, 4.0, 5.0, 6.0]); "a value of the round")]
    #[test_case("loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: rename x[a/i] a→b → q : {b:4/i} f64 ^chip
    chip:e2: rename q[b/i] b→a → p : {a:4/i} f64 ^chip  after(chip:e1)
    yield p" => ("make #1, copy #0 → #1, copy #0 → #1, free #0".into(), vec![1.0, 2.0, 3.0, 4.0]); "a piece that is not computed is copied once")]
    #[test_case("loop i:2 → y.p : {} f64 ^  after(chip:ld1)
    chip:e1: sumsq x[a/i] over=a → p : {} f64 ^chip +i
    yield p
  chip:e2: silu y.p[] → y : {} f64 ^  after(chip:lp1)" => ("make #1, run #0 → #1, make #2, run #0 → #2, read #1, read #2, write #1, free #2, free #0, make #3, run #1 → #3, free #1".into(), vec![7.0]); "the first part of a sum is written in its place")]
    #[test_case("loop i:3 carry s=x → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: silu s[a] → n : {a:4} f64 ^
    yield n" => ("make #1, run #0 → #1, free #0, make #2, run #1 → #2, free #1, make #3, run #2 → #3, free #2".into(), vec![4.0, 5.0, 6.0, 7.0]); "what is carried is not copied")]
    #[test_case("loop i:2 carry s=x → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: add s[a], x[a] → n : {a:4} f64 ^
    yield n" => ("make #1, run #0 #0 → #1, make #2, run #1 #0 → #2, free #1, free #0".into(), vec![5.0, 8.0, 11.0, 14.0]); "a first value that every round reads stays")]
    #[test_case("loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:lp2: loop j:2 → p : {a:4/i} f64 ^chip
      chip:e1: silu x[a/(i·j)] → q : {a:4/(i·j)} f64 ^chip
      yield q
    yield p" => ("make #1, run #0 → #1, run #0 → #1, run #0 → #1, run #0 → #1, free #0".into(), vec![2.0, 3.0, 4.0, 5.0]); "a piece of a piece")]
    fn a_loop(lines: &str) -> (String, Vec<f64>) {
        whole_run(&Diary { able: true, strided: true, reads: true, ..Diary::default() }, &[4], &format!("{LOADED}  chip:lp1: {lines}\n  return y"))
    }

    /// A device that can write a result over its operand. It must not do that to a value that the next round reads, and a piece goes to its place.
    #[test_case(1, "loop i:2 carry s=x → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: add s[a], x[a] → n : {a:4} f64 ^
    yield n" => ("make #1, run #0 #0 → #1, make #2, run #1 #0 → #2, free #1, free #0, free #2".into(), vec![5.0, 8.0, 11.0, 14.0]); "a value from outside")]
    #[test_case(0, "loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/i] → q : {a:4/i} f64 ^chip
    chip:e2: silu q[a/i] → p : {a:4/i} f64 ^chip  after(chip:e1)
    yield p" => ("make #1, make #2, run #0 → #2, run #2 → #1, free #2, make #3, run #0 → #3, run #3 → #1, free #3, free #0, free #1".into(), vec![3.0, 4.0, 5.0, 6.0]); "a piece")]
    fn a_loop_and_places_of_operands(over: usize, lines: &str) -> (String, Vec<f64>) {
        whole_run(&Diary { able: true, strided: true, over: vec![over], ..Diary::default() }, &[4], &format!("{LOADED}  chip:lp1: {lines}\n  return y"))
    }

    /// `p` is in both loops. In the first one it is a part of `x`, so no line has written it to the place that it was to be written to. The second
    /// loop must not write its own `p` there.
    #[test]
    fn a_name_that_another_loop_has_used() {
        let lines = "  chip:lp1: loop i:2 → y : {a:4} f64 ^  after(chip:ld1)
    chip:e1: copy x[a/i] → p : {a:4/i} f64 ^chip
    yield p
  chip:lp2: loop i:2 → z : {a:4} f64 ^  after(chip:lp1)
    chip:e1: silu y[a/i] → p : {a:4/i} f64 ^chip
    chip:e2: silu p[a/i] → q : {a:4/i} f64 ^chip  after(chip:e1)
    yield q
  return z";
        assert_eq!(whole_run(&Diary { able: true, strided: true, ..Diary::default() }, &[4], &format!("{LOADED}{lines}")).1, [3.0, 4.0, 5.0, 6.0]);
    }

    /// The two values change places in every round, also when an instruction could write over its operand.
    #[test_case(vec![] => "make #1, run #0 → #1, make #2, run #1 → #2, free #1, make #3, run #0 →…"; "in new places")]
    #[test_case(vec![0] => "make #1, run #0 → #1, run #1 → #1, run #0 →…"; "in the places of the operands")]
    fn two_values_are_carried(over: Vec<usize>) -> String {
        let lines = "  chip:e0: silu x[a] → z : {a:4} f64 ^  after(chip:ld1)
  chip:lp1: loop i:1 carry s=x, t=z → u : {a:4} f64 ^, v : {a:4} f64 ^  after(chip:ld1, chip:e0)
    chip:e1: silu t[a] → m : {a:4} f64 ^
    chip:e2: silu s[a] → n : {a:4} f64 ^
    yield m, n";
        let device = Diary { able: true, strided: true, over, ..Diary::default() };
        let run = |loop_: &str, y: &str| whole_run(&device, &[4], &format!("{LOADED}{}\n  return {y}", lines.replace("i:1", loop_)));
        // x = 1, 2, … and z = x + 1: after three rounds, u comes from z and v from x
        assert_eq!(run("i:3", "u").1, [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(run("i:3", "v").1, [4.0, 5.0, 6.0, 7.0]);
        // what is freed at the end has no order
        run("i:1", "u").0.trim_end_matches(|c: char| c.is_ascii_digit() || ", fre#".contains(c)).to_string() + "…"
    }

    /// Has no memory of its own.
    struct Host(bool);

    impl Backend for Host {
        fn name(&self) -> &str {
            "host"
        }
        fn supports(&self, _: &Compute) -> Result<(), Reason> {
            Ok(())
        }
        fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn imitates_memories(&self) -> bool {
            self.0
        }
    }

    /// Also if only a reference to it is there.
    #[test_case(true => 0; "imitated")]
    #[test_case(false => 2; "refused")]
    fn a_backend_without_memory_of_its_own(imitates: bool) -> usize {
        crate::unsupported(&program(&format!("{IN}  chip:cp2: copy s[a, b] → y : {{a:2, b:3}} f64 ^  after(chip:cp1)")), 0, &&Host(imitates)).len()
    }
}
