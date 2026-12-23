//! The values that a device has during a run.

use crate::moves::{moves, operand, Move};
use crate::store::{Buffer, Device, Room, Store, View};
use crate::{fill_value, Backend, Compute, Error, Reason, Tensor};
use moonlet::{Name, Type, Value, ValueName};
use moonlet_split::Machine;
use std::collections::HashMap;

pub(crate) enum Held<'a> {
    /// In the memory of the host.
    Host(&'a dyn Backend, HashMap<&'a ValueName, Tensor>),
    Device(Stored<'a>),
}

impl<'a> Held<'a> {
    pub fn new(device: &'a dyn Device, machine: &'a Machine) -> Result<Held<'a>, Reason> {
        Ok(match device.backend() {
            Some(b) => Held::Host(b, HashMap::new()),
            None => Held::Device(Stored { store: device.open()?, machine, views: HashMap::new() }),
        })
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
    pub fn put(&mut self, v: &'a Value, x: Tensor) -> Result<(), Reason> {
        match self {
            Held::Host(_, all) => drop(all.insert(&v.name, x)),
            Held::Device(s) => {
                let y = s.make(&v.ty)?;
                s.store.write(&y, &x)?;
                s.views.insert(&v.name, y);
            }
        }
        Ok(())
    }

    /// Forgets all values but some.
    pub fn retain(&mut self, keep: impl Fn(&ValueName) -> bool) {
        match self {
            Held::Host(_, all) => all.retain(|v, _| keep(v)),
            Held::Device(Stored { store, views, .. }) => {
                let dead: Vec<_> = views.extract_if(|v, _| !keep(v)).map(|(_, x)| x.buffer).collect();
                for (k, b) in dead.iter().enumerate() {
                    // several values can look at one place
                    if !dead[..k].contains(b) && views.values().all(|x| x.buffer != *b) {
                        store.free(*b);
                    }
                }
            }
        }
    }
}

/// Values in the memory of the device. Several can look at the same place, because no cell of a value changes as long as somebody can read it.
pub(crate) struct Stored<'a> {
    store: Box<dyn Store + 'a>,
    machine: &'a Machine,
    views: HashMap<&'a ValueName, View>,
}

impl<'a> Stored<'a> {
    fn make(&mut self, ty: &Type) -> Result<View, Reason> {
        let y = whole(self.machine, ty)?;
        let buffer = self.store.make(&Room { cells: y.cells(), ty })?;
        Ok(View { buffer, ..y })
    }

    /// Executes one instruction. `outs` are its results, and `done` says whether nobody needs a value after it.
    pub fn run(&mut self, c: &Compute, outs: impl Iterator<Item = &'a Value>, done: impl Fn(&ValueName) -> bool) -> Result<(), Reason> {
        let held = c.inputs.iter().map(|v| Ok(self.views.get(&v.name).ok_or_else(|| Error::NotHere { value: v.name.clone() })?.clone())).collect::<Result<Vec<_>, Error>>()?;
        let mut outs = outs.peekable();
        let mut made = vec![];
        let first = outs.peek().ok_or(Error::Results { found: 0, expected: 1 })?;
        let y = whole(self.machine, &first.ty)?;
        match moves(c, &held[0], &y)? {
            // the result is nothing but cells of the operand
            Some(Move { from, to }) if to == y => {
                self.views.insert(&first.name, from);
                return Ok(());
            }
            Some(Move { from, to }) => {
                let y = self.make(&first.ty)?;
                self.store.copy(&from, &View { buffer: y.buffer, ..to })?;
                made.push((*first, y));
            }
            None => {
                let mut over = self.over(c, &held, &y, done)?;
                for v in outs {
                    made.push((v, match over.take() {
                        Some(y) => y,
                        None => self.make(&v.ty)?,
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
            let same = *x == y && v.ty.elem == c.out.elem && inputs[k] == y.part(&c.actual(c.out)?);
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
        let buffer = self.store.make(&Room { cells: x.cells(), ty })?;
        Ok(View::whole(buffer, x.axes.iter().map(|a| (a.name.clone(), a.size))))
    }

    /// Writes into the padded cells of a result what its type says.
    fn pad(&mut self, c: &Compute, ty: &Type, y: &View) -> Result<(), Reason> {
        let mut block: Vec<_> = y.axes.iter().map(|a| 0..a.size).collect();
        for (k, r) in c.actual(ty)?.into_iter().enumerate() {
            if r.end < y.axes[k].size {
                block[k] = r.end..y.axes[k].size;
                let padded = y.part(&block);
                self.store.write(&padded, &Tensor::full(padded.shape(), fill_value(ty)?))?;
            }
            // the padding of the axes before is done
            block[k] = r;
        }
        Ok(())
    }
}

/// All that a device has of a value, in a buffer that does not exist yet.
fn whole(machine: &Machine, ty: &Type) -> Result<View, Error> {
    Ok(View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(machine.local_shape(ty)?)))
}

/// Whether a device with memory of its own can execute an instruction; if not, why.
pub(crate) fn supports(device: &dyn Device, c: &Compute) -> Result<(), Reason> {
    let (x, y) = (whole(c.machine, &c.inputs.first().ok_or(Error::NothingRead)?.ty)?, whole(c.machine, c.out)?);
    match moves(c, &x, &y)? {
        Some(_) => Ok(()),
        None => {
            c.inputs.iter().enumerate().try_for_each(|(k, v)| operand(c, k, &whole(c.machine, &v.ty)?).map(drop))?;
            device.supports(c)
        }
    }
}

/// What one instruction makes from the local pieces of its inputs, in the memory of a device that has its own.
pub(crate) fn once(device: &dyn Device, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
    let types: Vec<&Type> = std::iter::once(c.out).chain(c.more.iter().copied()).collect();
    let outs: Vec<Value> = types.iter().enumerate().map(|(k, ty)| Value { name: ValueName { base: Name::new("result").expect("a name"), layer: Some(k.into()), suffix: vec![] }, ty: (*ty).clone() }).collect();
    let mut stored = Stored { store: device.open()?, machine: c.machine, views: HashMap::new() };
    for (v, x) in c.inputs.iter().zip(inputs) {
        let y = stored.make(&v.ty)?;
        stored.store.write(&y, &x)?;
        stored.views.insert(&v.name, y);
    }
    // nobody needs the inputs again, so this also tries what the device says in `Store::over`
    stored.run(c, outs.iter(), |_| true)?;
    outs.iter().map(|v| stored.store.read(&stored.views[&v.name])).collect()
}
