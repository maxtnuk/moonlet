//! Runs a program again and again, with values that stay on the device.

use super::ready::Ready;
use crate::store::Memories;
use crate::{CarryError, Device, Error, Inputs, Reason, Share, Tensor, Transport};
use moonlet::ops::Kind;
use moonlet::{Sizes, Type, Value, ValueName};
use moonlet_split::DeviceProgram;

/// A result that is an input of the next run, such as the cache `kc.new` and `kc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carry {
    /// The input, as [`DeviceProgram::loads`] names it.
    pub input: String,
    pub result: String,
}

impl Carry {
    /// The value that the result takes the place of, if this device has it: the input as it is loaded, or with its padding.
    pub fn place<'a>(&self, program: &'a DeviceProgram) -> Result<Option<&'a Type>, Box<CarryError>> {
        let kept = self.kept(program)?;
        Ok(kept.and_then(|k| program.values().get(k.value).map(|v| &v.ty)))
    }

    fn kept<'a>(&self, program: &'a DeviceProgram) -> Result<Option<Kept<'a>>, Box<CarryError>> {
        let (input, result) = (self.input.clone(), self.result.clone());
        let returned = program.returns.iter().find(|r| r.to_string() == result);
        let made = returned.and_then(|r| Some((r, program.values().get(r)?.ty.clone())));
        if program.loads().iter().any(|r| r.input == input && !r.entry.is_empty()) {
            return Err(CarryError::Entries { input, result }.into());
        }
        match (Carry::loaded(program, &input)?.pop(), made) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(CarryError::NotLoaded { input, result }.into()),
            (Some(_), None) => Err(CarryError::NotReturned { input, result }.into()),
            (Some((at, loaded)), Some((next, made))) => {
                // a result with padding is what `pad` makes of the input. Then nobody needs the input without it
                let padded = program.padded(at);
                let as_it_is = Carry::alike(&made, &loaded.ty);
                let v = if as_it_is { loaded } else { padded.last().copied().unwrap_or(loaded) };
                if !Carry::alike(&made, &v.ty) {
                    return Err(CarryError::Types { input, result, found: Box::new(made), expected: Box::new(v.ty.clone()) }.into());
                }
                let skip = std::iter::once(&loaded.name).chain(padded.iter().filter(|_| !as_it_is).map(|v| &v.name)).collect();
                Ok(Some(Kept { input, value: &v.name, next, skip }))
            }
        }
    }

    /// The step that loads an input, and the value that it makes. None if this device does not load it, and one for each entry if it reads
    /// single ones.
    fn loaded<'a>(program: &'a DeviceProgram, input: &str) -> Result<Vec<(usize, &'a Value)>, Box<CarryError>> {
        let found: Vec<_> = program.loads().into_iter().filter(|r| r.input == input).collect();
        let input = input.to_string();
        if let Some(r) = found.iter().find(|r| r.ty.axes.iter().any(|a| a.size.bound().is_some())) {
            return Err(CarryError::Bound { input, ty: Box::new(r.ty.clone()) }.into());
        }
        let once = |k: usize| matches!(program.steps[k].placed.instr.op.kind(), Kind::Load { .. });
        if found.len() > 1 && found.iter().any(|r| r.entry.is_empty()) || !found.iter().all(|r| once(r.step)) {
            return Err(CarryError::Lines { input, lines: found.len() }.into());
        }
        Ok(found.iter().map(|r| (r.step, &program.steps[r.step].placed.instr.out)).collect())
    }

    /// Whether every device has the same cells of both, in the same form. Neither is a partial sum: one is loaded, and the other is returned.
    fn alike(a: &Type, b: &Type) -> bool {
        (&a.axes, &a.elem, &a.owner, &a.memory) == (&b.axes, &b.elem, &b.owner, &b.memory)
    }
}

/// An input that stays on a device.
struct Kept<'a> {
    input: String,
    /// What stands for it in the memory, and what takes its place after a run: the same value for an input that stays as it is.
    value: &'a ValueName,
    next: &'a ValueName,
    /// The values whose lines are left out after the first run.
    skip: Vec<&'a ValueName>,
}

/// One device that runs its program many times. What [`Carry`] names stays in the memory of the device from run to run, and is not copied:
/// after a run, the name of the input means what the result was. Other inputs, such as weights, can stay as they are.
///
/// The first run loads all inputs. The later ones load only the others.
pub struct Steps<'a> {
    program: &'a DeviceProgram,
    device: usize,
    backend: &'a dyn Device,
    /// For each [`Kept`], its `value` and its `next`.
    carry: Vec<(&'a ValueName, &'a ValueName)>,
    skip: Vec<&'a ValueName>,
    inputs: Vec<String>,
    memory: Memories<'a>,
    /// A run failed, and nobody knows what is in the memory.
    lost: bool,
}

impl<'a> Steps<'a> {
    /// Finds what is carried and the inputs that `stay` as they are, and opens the memory of the device. A pair of which this device has neither
    /// value is left out, and so is an input that it does not have: other devices can have them.
    pub fn new(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, carry: &[Carry], stay: &[String]) -> Result<Steps<'a>, Error> {
        let kept = Steps::kept(program, carry, stay)?;
        let skip = kept.iter().flat_map(|k| k.skip.clone()).collect();
        let (inputs, carry) = kept.into_iter().map(|k| (k.input, (k.value, k.next))).unzip();
        let memory = Memories::open(backend, &Share::all(program)).map_err(Error::Store)?;
        Ok(Steps { program, device, backend, carry, skip, inputs, memory, lost: false })
    }

    /// Whether [`Steps::new`] can keep these values, without a device.
    pub fn check(program: &DeviceProgram, carry: &[Carry], stay: &[String]) -> Result<(), Error> {
        Steps::kept(program, carry, stay).map(drop)
    }

    fn kept(program: &'a DeviceProgram, carry: &[Carry], stay: &[String]) -> Result<Vec<Kept<'a>>, Error> {
        let names: Vec<&String> = carry.iter().map(|c| &c.input).chain(stay).collect();
        if let Some(k) = (0..names.len()).find(|k| names[..*k].contains(&names[*k])) {
            return Err(Box::new(CarryError::Twice { input: names[k].clone() }).into());
        }
        let mut found = vec![];
        for c in carry {
            found.extend(c.kept(program)?);
        }
        for input in stay {
            found.extend(Carry::loaded(program, input)?.into_iter().map(|(_, v)| Kept { input: input.clone(), value: &v.name, next: &v.name, skip: vec![&v.name] }));
        }
        Ok(found)
    }

    /// Runs the program once with these inputs, and returns this device's pieces of the values in [`Steps::returns`]. `sizes` are those
    /// of the axes with an upper bound, which can be others in every run.
    ///
    /// If it fails, it tells the others through the transport, and every later run is an error.
    pub fn run(&mut self, sizes: &Sizes, inputs: Inputs, transport: &mut dyn Transport) -> Result<Vec<Tensor>, Error> {
        if self.lost {
            return Err(Error::Lost);
        }
        // the first run loads everything
        let (there, skip): (Vec<&ValueName>, &[&ValueName]) = if self.memory.is_empty() { (vec![], &[]) } else { (self.carry.iter().map(|c| c.0).collect(), &self.skip) };
        self.lost = true;
        let sized = if sizes.is_empty() { Ok(None) } else { self.program.with_sizes(sizes).map(Some) };
        let done = sized.map_err(Error::from).and_then(|sized| {
            let ready = Ready::unchecked(sized.as_ref().unwrap_or(self.program), self.device, self.backend, inputs).checked(skip)?;
            ready.lines(&mut self.memory, (&there, skip), &self.carry, transport, &mut ())
        });
        let results = done.inspect_err(|why| transport.stop(&why.to_string()))?;
        self.lost = false;
        Ok(results)
    }

    /// The values that a run returns: all that the program returns, without those that are carried.
    pub fn returns(&self) -> impl Iterator<Item = &'a ValueName> {
        self.program.returns.iter().filter(|v| !carried(&self.carry, v))
    }

    /// This device's piece of what the next run gets for an input that stays. If the lines read single entries of it, the piece of each, in the order
    /// of [`DeviceProgram::loads`]. Empty if it is not an input of this device. Copies it to the host.
    pub fn read(&mut self, input: &str) -> Result<Vec<Tensor>, Reason> {
        let all: Vec<usize> = (0..self.inputs.len()).filter(|k| self.inputs[*k] == input).collect();
        if self.lost && !all.is_empty() {
            return Err(Error::Lost.into());
        }
        all.into_iter().map(|k| self.memory.read(self.carry[k].0)).collect()
    }
}

/// Whether a returned value is kept for the next run instead of being returned.
pub(super) fn carried(carry: &[(&ValueName, &ValueName)], returned: &ValueName) -> bool {
    carry.iter().any(|(input, result)| input != result && *result == returned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{npy, Buffer, Call, Compute, Format, Store, View};
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use test_case::test_case;

    /// A device whose instructions all add their operands. It counts its places, and what it is asked to copy from the host.
    #[derive(Default)]
    struct Adder(RefCell<Counts>);

    #[derive(Default, Clone, Copy, Debug, PartialEq)]
    struct Counts {
        places: usize,
        most: usize,
        written: usize,
    }

    struct Cells<'a>(&'a Adder, Vec<Option<Vec<f64>>>);

    impl Cells<'_> {
        fn get(&self, x: &View) -> Vec<f64> {
            let all = self.1[x.buffer.0 as usize].as_ref().expect("nobody has given it back");
            x.places().into_iter().map(|p| all[p]).collect()
        }
        fn set(&mut self, y: &View, cells: &[f64]) {
            let all = self.1[y.buffer.0 as usize].as_mut().expect("nobody has given it back");
            y.places().into_iter().zip(cells).for_each(|(p, x)| all[p] = *x);
        }
    }

    impl Store for Cells<'_> {
        fn allocate(&mut self, cells: usize, _: &Type) -> Result<Buffer, Reason> {
            let mut n = self.0.0.borrow_mut();
            n.places += 1;
            n.most = n.most.max(n.places);
            self.1.push(Some(vec![f64::NAN; cells]));
            Ok(Buffer(self.1.len() as u32 - 1))
        }
        fn free(&mut self, buffer: Buffer) {
            self.0.0.borrow_mut().places -= 1;
            self.1[buffer.0 as usize].take().expect("it is given back once");
        }
        fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
            self.0.0.borrow_mut().written += 1;
            self.set(to, x.data());
            Ok(())
        }
        fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
            Ok(Tensor::new(from.shape(), self.get(from)))
        }
        fn run(&mut self, _: &Compute, inputs: &[View], outputs: &[View]) -> Result<(), Reason> {
            let all: Vec<_> = inputs.iter().map(|x| self.get(x)).collect();
            let sums: Vec<f64> = (0..outputs[0].cells()).map(|k| all.iter().map(|x| x[k]).sum()).collect();
            if sums.contains(&13.0) {
                return Err("13".into());
            }
            self.set(&outputs[0], &sums);
            Ok(())
        }
        fn reusable_inputs(&self, _: &Compute) -> Vec<usize> {
            vec![0]
        }
    }

    impl Device for Adder {
        fn name(&self) -> &str {
            "adder"
        }
        fn supports(&self, _: &Compute) -> Result<(), Reason> {
            Ok(())
        }
        fn open<'a>(&'a self, _: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
            Ok(Box::new(Cells(self, vec![])))
        }
    }

    /// Adds like [`Adder`], but keeps its values in the memory of the host.
    struct Host;

    impl crate::Backend for Host {
        fn name(&self) -> &str {
            "host"
        }
        fn supports(&self, _: &Compute) -> Result<(), Reason> {
            Ok(())
        }
        fn run(&self, _: &Compute, x: &[&Tensor]) -> Result<Tensor, Reason> {
            Ok(Tensor::new(x[0].shape().to_vec(), (0..x[0].data().len()).map(|k| x.iter().map(|x| x.data()[k]).sum()).collect()))
        }
    }

    /// The transport of a device that is alone. It keeps what a device says when it stops.
    #[derive(Default)]
    struct Alone(Vec<String>);

    impl Transport for Alone {
        fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
            unreachable!()
        }
        fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn stop(&mut self, why: &str) {
            self.0.push(why.to_string());
        }
    }

    fn program(lines: &str) -> DeviceProgram {
        DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\n\nprogram\n{lines}\n")).unwrap()
    }

    const CACHE: &str = "  chip:ld1: load c ← ext → c : {a:2} f64 ^
  chip:ld2: load q ← ext → q : {a:2} f64 ^
  chip:e1: add c[a], q[a] → c.new : {a:2} f64 ^  after(chip:ld1, chip:ld2)
  chip:e2: add c.new[a], q[a] → y : {a:2} f64 ^  after(chip:e1)
  return y, c.new";

    const IN_A_LOOP: &str = "  chip:ld1: load x ← ext → x : {a:2} f64 ^
  chip:lp1: loop i:2 carry s=x → y : {a:2} f64 ^  after(chip:ld1)
    chip:ld2: load w@i ← ext → w : {a:2} f64 ^
    chip:e1: add s[a], w[a] → n : {a:2} f64 ^  after(chip:ld2)
    yield n
  return y";

    fn carry(input: &str, result: &str) -> Carry {
        Carry { input: input.to_string(), result: result.to_string() }
    }

    /// A new folder with these values.
    fn inputs(name: &str, all: &[(&str, &[f64])]) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("moonlet-steps-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        all.iter().for_each(|(v, x)| npy::write(&folder.join(format!("{v}.npy")), &Tensor::new(vec![x.len()], x.to_vec()), &Format::f64()).unwrap());
        folder
    }

    #[test_case(&Host, "host"; "in the memory of the host")]
    #[test_case(&Adder::default(), "own"; "in memory of its own")]
    fn a_value_goes_from_run_to_run(device: &dyn Device, name: &str) {
        let p = program(CACHE);
        let mut steps = Steps::new(&p, 0, device, &[carry("c", "c.new")], &[]).unwrap();
        assert_eq!(steps.returns().map(|v| v.to_string()).collect::<Vec<_>>(), ["y"]);
        // the second folder has no c
        let (first, later) = (inputs(&format!("{name}-1"), &[("c", &[100.0, 200.0]), ("q", &[1.0, 2.0])]), inputs(&format!("{name}-2"), &[("q", &[10.0, 20.0])]));
        let mut found = vec![];
        for folder in [&first, &later, &later] {
            let y = steps.run(&Sizes::default(), Inputs::Folder(folder), &mut Alone::default()).unwrap();
            assert_eq!(y.len(), 1, "what is carried is not copied to the host");
            found.push((y[0].data().to_vec(), steps.read("c").unwrap()[0].data().to_vec()));
        }
        [first, later].iter().for_each(|f| std::fs::remove_dir_all(f).unwrap());
        assert_eq!(found, [(vec![102.0, 204.0], vec![101.0, 202.0]), (vec![121.0, 242.0], vec![111.0, 222.0]), (vec![131.0, 262.0], vec![121.0, 242.0])]);
        assert!(steps.read("q").unwrap().is_empty());
    }

    #[test]
    fn a_run_leaves_no_places_but_the_kept_one() {
        let (p, device) = (program(CACHE), Adder::default());
        let mut steps = Steps::new(&p, 0, &device, &[carry("c", "c.new")], &[]).unwrap();
        let folder = inputs("places", &[("c", &[0.0, 0.0]), ("q", &[1.0, 2.0])]);
        let counts: Vec<Counts> = (0..4).map(|_| {
            steps.run(&Sizes::default(), Inputs::Folder(&folder), &mut Alone::default()).unwrap();
            *device.0.borrow()
        }).collect();
        std::fs::remove_dir_all(&folder).unwrap();
        // c is copied from the host once, and q in every run
        assert_eq!(counts, [2, 3, 4, 5].map(|written| Counts { places: 1, most: 3, written }));
    }

    /// The result has padding, so it takes the place of what `pad` makes. After the first run nothing is loaded or padded, and nothing but it is kept.
    #[test_case("two", "  chip:ld1: load c ← ext → c : {a:3} f64 ^\n  chip:pd1: pad c axis=a 3→4 → c.pd : {a:3▹4/chip} f64  after(chip:ld1)\n  chip:e1: add c.pd[a/chip], c.pd[a/chip] → c.new : {a:3▹4/chip} f64  after(chip:pd1)\n  return c.new"; "in a line of its own")]
    #[test_case("one", "  chip:ld1: load c ← ext → c : {a:3▹4/chip} f64\n  chip:e1: add c[a/chip], c[a/chip] → c.new : {a:3▹4/chip} f64  after(chip:ld1)\n  return c.new"; "in the load")]
    fn a_value_with_padding_goes_from_run_to_run(name: &str, padded: &str) {
        let p = DeviceProgram::parse("t", &format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n{padded}\n")).unwrap();
        let (device, pair) = (Adder::default(), carry("c", "c.new"));
        assert_eq!(pair.place(&p).unwrap().unwrap().to_string(), "{a:3▹4/chip} f64");
        let mut steps = Steps::new(&p, 0, &device, std::slice::from_ref(&pair), &[]).unwrap();
        let (first, later) = (inputs(&format!("padded-{name}-1"), &[("c", &[1.0, 2.0, 3.0])]), inputs(&format!("padded-{name}-2"), &[]));
        let found: Vec<Vec<f64>> = [&first, &later, &later].map(|folder| {
            assert!(steps.run(&Sizes::default(), Inputs::Folder(folder), &mut Alone::default()).unwrap().is_empty());
            steps.read("c").unwrap()[0].data().to_vec()
        }).into();
        [first, later].iter().for_each(|f| std::fs::remove_dir_all(f).unwrap());
        assert_eq!(found, [[2.0, 4.0], [4.0, 8.0], [8.0, 16.0]]);
        assert_eq!((device.0.borrow().places, device.0.borrow().written), (1, 1));
    }

    /// `c` is new in every run, and `q` stays. The device could write the sum over it.
    #[test_case(&Host, "host", "y, c.new"; "in the memory of the host")]
    #[test_case(&Adder::default(), "own", "y, c.new"; "in memory of its own")]
    #[test_case(&Host, "host-too", "y, c.new, q"; "and is returned")]
    fn an_input_that_stays(device: &dyn Device, name: &str, returns: &str) {
        let p = program(&CACHE.replace("add c[a], q[a]", "add q[a], c[a]").replace("add c.new[a], q[a]", "add q[a], c.new[a]").replace("return y, c.new", &format!("return {returns}")));
        let mut steps = Steps::new(&p, 0, device, &[], &["q".to_string()]).unwrap();
        let folders = [inputs(&format!("stay-{name}-1"), &[("c", &[1.0, 2.0]), ("q", &[10.0, 20.0])]), inputs(&format!("stay-{name}-2"), &[("c", &[5.0, 4.0])])];
        let found: Vec<Vec<Vec<f64>>> = [0, 1, 1].iter().map(|k| {
            steps.run(&Sizes::default(), Inputs::Folder(&folders[*k]), &mut Alone::default()).unwrap().iter().map(|x| x.data().to_vec()).collect()
        }).collect();
        folders.iter().for_each(|f| std::fs::remove_dir_all(f).unwrap());
        // if the program returns it, it is returned, because nothing takes its place
        let n = returns.split(", ").count();
        let want = |y: [f64; 2], c: [f64; 2]| [y, c, [10.0, 20.0]][..n].iter().map(|x| x.to_vec()).collect::<Vec<_>>();
        let second = want([25.0, 44.0], [15.0, 24.0]);
        assert_eq!(found, [want([21.0, 42.0], [11.0, 22.0]), second.clone(), second]);
    }

    #[test_case(CACHE, &["c", "c"] => "`c` is there twice"; "twice")]
    #[test_case(CACHE, &["w"] => ""; "an input of another device")]
    #[test_case(IN_A_LOOP, &["w@0"] => "`w@0` is loaded by 1 lines, or in a loop, and only one line outside of loops can be left out"; "loaded in a loop")]
    #[test_case(&CACHE.replace("{a:2}", "{a:..2}"), &["q"] => "`q` has an axis with an upper bound: `{a:..2} f64 ^`. What stays from run to run needs a size that does not change"; "a size that can change")]
    fn what_can_stay(lines: &str, stay: &[&str]) -> String {
        let (p, stay) = (program(lines), stay.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        Steps::new(&p, 0, &Host, &[], &stay).err().map_or(String::new(), |e| e.to_string())
    }

    /// The device can be in the middle of anything.
    #[test]
    fn after_a_failure_nothing_runs() {
        let (p, device) = (program(CACHE), Adder::default());
        let mut steps = Steps::new(&p, 0, &device, &[carry("c", "c.new")], &[]).unwrap();
        let (bad, good) = (inputs("bad", &[("c", &[3.0, 0.0]), ("q", &[10.0, 0.0])]), inputs("good", &[("c", &[0.0, 0.0]), ("q", &[1.0, 0.0])]));
        let mut net = Alone::default();
        let mut run = |folder: &Path, net: &mut Alone| steps.run(&Sizes::default(), Inputs::Folder(folder), net).unwrap_err().to_string();
        let said = [run(&bad, &mut net), run(&good, &mut net)];
        let read = steps.read("c").unwrap_err().to_string();
        [bad, good].iter().for_each(|f| std::fs::remove_dir_all(f).unwrap());
        let lost = "a run before this one failed, and the values that it should have kept are lost";
        assert_eq!((said, read), (["chip:e1: 13".to_string(), lost.to_string()], lost.to_string()));
        assert_eq!(net.0, ["chip:e1: 13"]);
    }

    #[test_case(CACHE, &[("c", "c.new")] => ""; "a cache")]
    #[test_case(CACHE, &[("d", "d.new")] => ""; "values of other devices")]
    #[test_case(CACHE, &[("c", "c.new"), ("c", "y")] => "`c` is there twice"; "twice")]
    #[test_case(CACHE, &[("c", "k")] => "`c` is an input of this device, but it does not return `k`, so the next run would have no `c`"; "not returned")]
    #[test_case(CACHE, &[("k", "c.new")] => "this device returns `c.new`, but `k` is not one of its inputs, so `c.new` would be lost"; "not loaded")]
    #[test_case(&CACHE.replace("f64 ^\n  chip:ld2", "f32 ^\n  chip:ld2"), &[("c", "c.new")] => "`c.new` cannot be the next `c`: it is `{a:2} f64 ^`, and `c` is `{a:2} f32 ^`"; "another element type")]
    #[test_case(&CACHE.replace("c.new : {a:2} f64 ^", "c.new : {a:2} f64 ^ in l1"), &[("c", "c.new")] => "`c.new` cannot be the next `c`: it is `{a:2} f64 ^ in l1`, and `c` is `{a:2} f64 ^`"; "another memory")]
    #[test_case(&CACHE.replace("c.new : {a:2} f64 ^", "c.new : {a:2} f64 @chip:0"), &[("c", "c.new")] => "`c.new` cannot be the next `c`: it is `{a:2} f64 @chip:0`, and `c` is `{a:2} f64 ^`"; "other devices")]
    #[test_case(IN_A_LOOP, &[("w@1", "y")] => "`w@1` is loaded by 1 lines, or in a loop, and only one line outside of loops can be left out"; "loaded in a loop")]
    #[test_case(&CACHE.replace("{a:2}", "{a:..2}"), &[("c", "c.new")] => "`c` has an axis with an upper bound: `{a:..2} f64 ^`. What stays from run to run needs a size that does not change"; "a size that can change")]
    fn what_can_be_carried(lines: &str, pairs: &[(&str, &str)]) -> String {
        let p = program(lines);
        let pairs: Vec<_> = pairs.iter().map(|(i, r)| carry(i, r)).collect();
        Steps::new(&p, 0, &Host, &pairs, &[]).err().map_or(String::new(), |e| e.to_string())
    }
}
