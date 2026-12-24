//! Executes a device program, one line after the other.

use super::line::{moved, Line};
use super::rounds::{joined, Around, Round};
use super::steps::carried as stays_here;
use super::uses::last_uses_inside;
use super::Watch;
use crate::store::{Held, Memories};
use crate::{block, whole_shape, Block, Call, Compute, Device, Error, Format, Inputs, Meeting, PlaceError, Reason, Share, Tensor, Transport};
use moonlet::ops::Kind;
use moonlet::{at_entry, without_entry, Instr, Type, Value, ValueName};
use moonlet_split::{DeviceProgram, Values};
use std::path::Path;

/// A device program that has passed all checks that are possible before it starts.
pub struct Ready<'a> {
    pub(super) program: &'a DeviceProgram,
    pub(super) device: usize,
    pub(super) backend: &'a dyn Device,
    pub(super) values: Values<'a>,
    inputs: Inputs<'a>,
}

impl<'a> Ready<'a> {
    /// Checks a program before anything starts: that every instruction is supported (see [`Unsupported::of`](crate::Unsupported::of)), and that `inputs` has a
    /// file of the right shape for every `load` (see [`DeviceProgram::input_name`]). The error lists everything that is wrong.
    pub fn new(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, inputs: &'a Path) -> Result<Ready<'a>, Error> {
        Ready::unchecked(program, device, backend, Inputs::Folder(inputs)).checked(&[])
    }

    /// What is not yet [`checked`](Ready::checked).
    pub(super) fn unchecked(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, inputs: Inputs<'a>) -> Ready<'a> {
        Ready { program, device, backend, values: program.values(), inputs }
    }

    /// The checks of [`Ready::new`]. The values `there` are on the device already when the program starts, so nothing loads them.
    pub(super) fn checked(self, there: &[&ValueName]) -> Result<Ready<'a>, Error> {
        let refused = self.refused(true);
        if !refused.is_empty() {
            return Err(Error::Unsupported { backend: self.backend.name().to_string(), lines: refused });
        }
        let program = self.program;
        let mut loads = program.loads();
        loads.retain(|r| !there.contains(&&program.steps[r.step].placed.instr.out.name));
        let mut files = vec![];
        for r in &loads {
            let file = (&r.input, whole_shape(&r.ty)?, self.padded(r.step)?);
            let format = Format::on(self.backend, &r.ty)?;
            // several lines read entries of one input
            if files.iter().all(|(f, _)| *f != file) {
                files.push((file, format));
            }
        }
        if let Inputs::Folder(folder) = self.inputs {
            Inputs::check(files.iter().map(|((v, shape, padded), format)| Inputs::shape(folder, v, shape, padded.as_deref(), format)))?;
        }
        Ok(self)
    }

    /// The shape that the input of the `load` in this step has with all its padding, if the program pads it.
    fn padded(&self, load: usize) -> Result<Option<Vec<usize>>, PlaceError> {
        self.program.padded_input(load).map(|ty| whole_shape(&ty)).transpose()
    }

    /// Runs the program and returns this device's pieces of the values that the program returns, in the order of
    /// [`DeviceProgram::returns`]. That is none if it returns nothing.
    /// If this device fails, it tells the others through the transport.
    pub fn run(&self, transport: &mut dyn Transport) -> Result<Vec<Tensor>, Error> {
        self.watched(transport, &mut ())
    }

    /// Like [`Ready::run`], and tells `watch` about every line.
    pub fn watched<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        let r = Memories::open(self.backend, &Share::all(self.program)).map_err(Error::Store).and_then(|mut m| self.lines(&mut m, (&[], &[]), &[], transport, watch));
        r.inspect_err(|why| transport.stop(&why.to_string()))
    }

    /// Runs the program in this memory, which has kept the values `there`. The lines that make the values `skip` are left out: these, and what only
    /// they are made of. Of every pair in `carry`, the second value stays there at the end, under the name of the first one. All values that the program returns are returned, but for
    /// those that take the place of another one.
    pub(crate) fn lines<'b, W: Watch>(
        &'b self,
        memory: &'b mut Memories,
        (there, skip): (&[&'b ValueName], &[&'b ValueName]),
        carry: &[(&'b ValueName, &'b ValueName)],
        transport: &mut dyn Transport,
        watch: &mut W,
    ) -> Result<Vec<Tensor>, Error> {
        let mut last = self.program.last_uses();
        // the next run needs an input that stays
        last.extend(carry.iter().filter(|(v, from)| v == from).map(|(v, _)| (*v, self.program.steps.len())));
        let mut held = memory.held(there)?;
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        for (k, s) in self.program.steps.iter().enumerate() {
            watch.before(k);
            let line = Line { id: s.id(), instr: &s.placed.instr, step: Some(s) };
            let failed = |reason| Error::Line { line: s.id(), reason };
            let made = if skip.contains(&&line.instr.out.name) { None } else { self.line(&line, around, &|v| last[v] == k, &mut held, transport).map_err(failed)? };
            match made {
                Some(made) => {
                    watch.after(k, &made).map_err(Error::Watch)?;
                    held.keep(line.instr, made, around.machine).map_err(failed)?;
                }
                None => {
                    // to copy them to the host takes time
                    let seen = s.placed.instr.outs().filter(|_| watch.wants(k)).map(|o| held.get(&o.name)).collect::<Result<Vec<_>, _>>().map_err(failed)?;
                    watch.after(k, &seen).map_err(Error::Watch)?;
                }
            }
            held.retain(|v| last[v] > k);
        }
        let results = self.program.returns.iter().filter(|v| !stays_here(carry, v)).map(|v| held.get(v)).collect::<Result<_, _>>().map_err(Error::Store)?;
        held.turn(carry, |_| false)?;
        let kept = held.end();
        memory.keep(kept);
        Ok(results)
    }

    /// The values that a line makes on this device: an empty list for the sending side of a `send`, and `None` if they are among the `held` ones
    /// already. `done` says whether nobody needs a value after this line.
    fn line(&self, line: &Line<'a>, around: Around, done: &dyn Fn(&ValueName) -> bool, held: &mut Held<'a>, transport: &mut dyn Transport) -> Result<Option<Vec<Tensor>>, Reason> {
        let i = line.instr;
        let (op, out, machine) = (&i.op, &i.out, around.machine);
        let form = |ty: &'a Type| -> Result<Format<'a>, Error> { Ok(Format::on(self.backend, ty)?) };
        let results = |made: Vec<Tensor>| -> Result<Option<Vec<Tensor>>, Reason> {
            if made.len() != op.results() {
                return Err(Error::Results { found: made.len(), expected: op.results() }.into());
            }
            // the only place where computed numbers are rounded, besides the sums of a loop
            i.outs().zip(made).map(|(o, x)| Ok(form(&o.ty)?.round(x)?)).collect::<Result<Vec<_>, Reason>>().map(Some)
        };
        let group = line.group(self, around.values)?.unwrap_or_default();
        let id = around.name(&line.id);
        let call = Call { id: &id, group: &group, device: self.device, format: form(&out.ty)? };
        match op.kind() {
            Kind::Load { source, .. } => {
                let read = i.loaded().expect("it is a load").in_rounds(|name| Round::number(around.rounds, name));
                let entry = read.numbers().ok_or(Error::NoRounds)?;
                let block = at_entry(block(machine, &read.ty, self.program.local(self.device)?)?, &entry);
                let source = Round::source(source, around.rounds);
                // in a loop there is no step
                let padded = self.program.steps.iter().position(|s| std::ptr::eq(&s.placed.instr, i)).map(|k| self.padded(k)).transpose()?.flatten();
                let x = self.inputs.read(&self.program.input_name(&source), (&whole_shape(&read.ty)?, padded.as_deref()), &block, &call.format)?;
                let shape = without_entry(x.shape(), &entry);
                Ok(x.reshaped(shape))
            }
            Kind::Compute => {
                let c = Compute::line(machine, line.id.clone(), i, self.program.local(self.device)?, |v| around.values.get(v))?;
                let (backend, all) = match held {
                    Held::Host(backend, all) => (backend, all),
                    Held::Device(stored) => return stored.run(&c, i.outs(), done).map(|()| None),
                };
                let value = |v: &ValueName| all.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() });
                let inputs = c.inputs.iter().map(|v| value(&v.name)).collect::<Result<Vec<_>, _>>()?;
                // the backend may write over the cells of a value that nobody has any more
                all.retain(|v, _| !(done(v) && c.inputs.iter().any(|x| x.name == **v)));
                return results(backend.run_over(&c, inputs)?);
            }
            Kind::Collective(_) => {
                let m = Meeting::new(self.program, machine, around.values, i, (&id, &group, self.device), self.backend)?;
                let inputs = op.inputs().into_iter().map(|v| held.get(v)).collect::<Result<Vec<_>, _>>()?;
                return results(self.backend.exchange(op)?.run(&m, &inputs.iter().collect::<Vec<_>>(), transport)?);
            }
            Kind::Loop { .. } => return self.rounds(i, around, done, held, transport).map(|()| None),
            Kind::Send { .. } if line.receives() => transport.recv(&call, &machine.local_shape(&out.ty)?),
            Kind::Send { x, .. } => return transport.send(&call, &held.get(x)?).map(|_| Some(vec![])),
            Kind::Move { .. } if line.receives() => {
                let call = Call { group: &[group[0], self.device], ..call };
                transport.recv(&call, &machine.local_shape(&out.ty)?)
            }
            Kind::Move { x, .. } => {
                let x = held.get(x)?;
                let step = line.step.ok_or(Error::NotCommunication)?;
                // neighbours that get the same block get the same message
                for same in moved(self.program, step, self.device)?.chunk_by(|a, b| a.1 == b.1) {
                    let to: Vec<_> = same.iter().map(|(d, _)| *d).collect();
                    transport.send_all(&call, &to, &x.part(&same[0].1))?;
                }
                return Ok(Some(vec![]));
            }
        }
        .map(|x| Some(vec![x]))
    }

    /// Does the lines of a loop once for every round.
    ///
    /// The place for a result that the rounds make together is found once, before the first round. The line that makes a piece writes it there. What
    /// a loop carries is not copied: after a round, the name of the carried value means what the round has yielded.
    fn rounds(&self, i: &'a Instr, around: Around, done: &dyn Fn(&ValueName) -> bool, held: &mut Held<'a>, transport: &mut dyn Transport) -> Result<(), Reason> {
        let (Kind::Loop { rounds, carry }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return Err(Error::NoRounds.into()) };
        let (carried, last) = (i.carried(), last_uses_inside(i));
        let read = |v: &ValueName| body.yields.contains(v) || body.lines.iter().any(|p| p.instr.reads().contains(&v));
        let values = around.values.inside(i, &carried);
        let outs: Vec<&'a Value> = i.outs().collect();
        let ((through, whole), (next, parts)) = (outs.split_at(carry.len()), body.yields.split_at(carry.len()));
        let first: Vec<_> = carry.iter().map(|c| (&c.name, &c.first)).collect();
        // the first value stays only if somebody else reads it
        held.turn(&first, |v| !(done(v) && carry.iter().any(|c| c.first == *v) && !read(v)))?;
        for r in whole {
            held.begin(r, around.machine)?;
        }
        for n in 0..rounds.count {
            let machine = around.machine.in_round(&rounds.name, rounds.count, n);
            let now = [around.rounds, &[Round { line: &i.id, name: &rounds.name, number: rounds.first + n }]].concat();
            let inside = Around { machine: &machine, values: &values, rounds: &now };
            let mut ways = vec![];
            for (r, v) in whole.iter().zip(parts) {
                let part = values.get(v).ok_or_else(|| Error::NotHere { value: v.clone() })?;
                let along = joined(&part.ty, &rounds.name);
                let cells: Block = along.iter().zip(machine.local_shape(&part.ty)?).map(|(cut, size)| if *cut { n * size..(n + 1) * size } else { 0..size }).collect();
                // the first part of a sum is written where the sum will be
                let adds = n > 0 && !along.contains(&true);
                if !adds && last.contains_key(v) && (&part.ty.memory, &part.ty.elem) == (&r.ty.memory, &r.ty.elem) {
                    held.aim(v, &r.name, &cells)?;
                }
                ways.push((r, v, cells, adds));
            }
            for (k, p) in body.lines.iter().enumerate() {
                let line = Line::inside(self.program, p);
                let failed = |reason| Error::Round { name: rounds.name.clone(), round: rounds.first + n, line: line.id.clone().into(), reason };
                if let Some(made) = self.line(&line, inside, &|v| last.get(v) == Some(&k), held, transport).map_err(failed)? {
                    held.keep(line.instr, made, &machine).map_err(failed)?;
                }
                held.retain(|v| last.get(v).is_none_or(|l| *l > k));
            }
            for (r, v, cells, adds) in ways {
                if adds { held.add(v, &r.name, &Format::on(self.backend, &r.ty)?)? } else { held.join(v, &r.name, &cells)? }
            }
            let names = carry.iter().map(|c| &c.name).zip(through.iter().map(|r| &r.name)).map(|(c, r)| if n + 1 < rounds.count { c } else { r });
            held.turn(&names.zip(next).collect::<Vec<_>>(), |v| !last.contains_key(v))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unsupported;
    use crate::Kernels;
    use moonlet::Name;
    use test_case::test_case;

    const MOVE: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  nic bw=50
  element cpu[0] device
  edge cpu[0] — chip[n, c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load x ← ext → x : {tok:4} f64 ^

program train on chip[0..1, 0..1]
  pcie:mv1: move x from=prep → x : {tok:4} f64 ^  after(prep/cpu:ld1)
  return x
";

    /// Can do everything, and says no word about what it gets.
    struct Own;

    impl Device for Own {
        fn name(&self) -> &str {
            "own"
        }
        fn supports(&self, _: &Compute) -> Result<(), Reason> {
            Ok(())
        }
        fn memories(&self) -> &[Name] {
            static ALL: std::sync::LazyLock<[Name; 1]> = std::sync::LazyLock::new(|| [Name::new("l1").unwrap()]);
            &*ALL
        }
        fn open<'a>(&'a self, shares: &[Share<'a>]) -> Result<Box<dyn crate::Store + 'a>, Reason> {
            Err(shares.iter().map(|s| format!("{} {}", s.memory.name, s.bytes())).collect::<Vec<_>>().join(", ").into())
        }
    }

    const SHARED: &str = "moonlet device program (provisional)
source fnv1a64:0000000000000000
levels core × 2
memory dram of chip  dram size=2KiB
memory l1 of core  scratchpad size=1KiB  from dram

program
  core:ld1: load x ← ext → x : {a:512/core} f32
  core:cp1: copy x[a/core] → s : {a:512/core} f32 in l1  after(core:ld1)
  core:lp1: loop i:2 → y : {a:512/core} f32 in l1  after(core:cp1)
    core:e1: silu s[a/(core·i)] → p : {a:512/(core·i)} f32 in l1
    yield p
";

    /// Each core has 1024 bytes of both memories, as many as its piece of `x` needs.
    #[test_case("", "" => ""; "all fit")]
    #[test_case("size=2KiB", "size=1KiB" => "core:ld1: dram has no room: a value needs 1024 bytes, and 0 of the 512 that each of 2 devices has are taken"; "the part of a shared memory is too small")]
    #[test_case("a:512/core} f32\n  core:cp1", "a:512/core} f64\n  core:cp1" => "core:ld1: dram has no room: a value needs 2048 bytes, and 0 of the 1024 that each of 2 devices has are taken"; "larger cells")]
    #[test_case("f32 in l1  after(core:ld1)", "f64 in l1  after(core:ld1)" => "core:cp1: l1 has no room: a value needs 2048 bytes, and 0 of 1024 are taken"; "a memory with a name")]
    #[test_case("a:512/(core·i)} f32", "a:512/(core·i), b:3} f32" => "core:e1: l1 has no room: a value needs 1536 bytes, and 0 of 1024 are taken"; "a line of a loop")]
    fn values_that_have_no_room(old: &str, new: &str) -> String {
        assert!(SHARED.contains(old));
        let p = DeviceProgram::parse("t", &SHARED.replacen(old, new, 1)).unwrap();
        // the memory of the host stands for all others, whatever their sizes are
        let mut host = Kernels::new("test");
        host.imitate_memories();
        assert!(Unsupported::of(&p, 0, &host).iter().all(|u| !u.to_string().contains("no room")));
        Unsupported::of(&p, 0, &Own).iter().map(|u| format!("{}: {}", u.line, u.reason.to_string().split(". The").next().unwrap())).collect::<Vec<_>>().join("; ")
    }

    #[test]
    fn a_device_is_told_its_shares() {
        let text = SHARED.lines().filter(|l| !l.contains("core:ld1: ")).take(7).map(|l| format!("{l}\n")).collect::<String>() + "  core:e1: position axis=a → y : {a:2} i32 ^\n  return y\n";
        let p = DeviceProgram::parse("t", &text).unwrap();
        let e = Ready::new(&p, 0, &Own, Path::new("")).unwrap().run(&mut Together::default()).unwrap_err();
        assert!(e.to_string().ends_with("dram 1024, l1 1024"), "{e}");
    }

    /// Keeps which devices get one message together.
    #[derive(Default)]
    struct Together(Vec<(Vec<usize>, Vec<f64>)>);

    impl Transport for Together {
        fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
            unreachable!()
        }
        fn send_all(&mut self, _: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
            self.0.push((to.to_vec(), x.data().to_vec()));
            Ok(())
        }
        fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn stop(&mut self, _: &str) {}
    }

    /// Four devices in two nodes get all of a value, or each node its half.
    #[test_case("{tok:4} f64 ^", &[(&[0, 1, 2, 3], &[0.0, 1.0, 2.0, 3.0])]; "all of it")]
    #[test_case("{tok:4/node} f64 ^chip", &[(&[0, 1], &[0.0, 1.0]), (&[2, 3], &[2.0, 3.0])]; "a half for each node")]
    #[test_case("{tok:4/chip} f64 ^node", &[(&[0], &[0.0, 1.0]), (&[1], &[2.0, 3.0]), (&[2], &[0.0, 1.0]), (&[3], &[2.0, 3.0])]; "neighbours get different halves")]
    fn neighbours_with_the_same_block_get_one_message(ty: &str, want: &[(&[usize], &[f64])]) {
        let text = MOVE.replace("{tok:4} f64 ^  after", &format!("{ty}  after"));
        let files = moonlet_split::split(&text).unwrap();
        // the only program with the value that it makes and the move
        let mut programs = files.iter().filter(|(name, _)| name.ends_with(moonlet_split::PROGRAM)).map(|(_, t)| DeviceProgram::parse("test", t).unwrap());
        let p = programs.find(|p| p.steps.len() == 2).unwrap();
        let backend = Kernels::new("test");
        let mut memory = Memories::open(&backend, &[]).unwrap();
        let mut held = memory.held(&[]).unwrap();
        held.put(&p.steps[0].placed.instr.out, Tensor::new(vec![4], vec![0.0, 1.0, 2.0, 3.0]), &p.machine).unwrap();
        let mut net = Together::default();
        let ready = Ready::unchecked(&p, 4, &backend, Inputs::Folder(Path::new("")));
        let around = Around { machine: &p.machine, values: &ready.values, rounds: &[] };
        let line = Line { id: p.steps[1].id(), instr: &p.steps[1].placed.instr, step: Some(&p.steps[1]) };
        ready.line(&line, around, &|_| false, &mut held, &mut net).unwrap();
        assert_eq!(net.0, want.iter().map(|(d, x)| (d.to_vec(), x.to_vec())).collect::<Vec<_>>());
    }
}
