//! Executes a device program, one line after the other.

use crate::backend::format;
use crate::held::{self, Held, Memories};
use crate::{block, npy, whole_shape, Inputs, Block, Call, Compute, Device, Error, Format, Meeting, PlaceError, Reason, Share, Tensor, Transport, Unsupported, Watch};
use moonlet::memory::Piece;
use moonlet::ops::Kind;
use crate::rounds::{self, source, Around, Round, Uses};
use crate::steps::carried as stays_here;
use moonlet::{Instr, InstrRef, Placed, Type, Value, ValueName};
use moonlet_split::{carried, DeviceProgram, Machine, Step, Values};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A device program that has passed all checks that are possible before it starts.
pub struct Ready<'a> {
    program: &'a DeviceProgram,
    values: Values<'a>,
    device: usize,
    backend: &'a dyn Device,
    inputs: Inputs<'a>,
}

/// Checks a program before anything starts: that every instruction is supported (see [`unsupported`]), and that `inputs` has a
/// file of the right shape for every `load` (see [`input_name`]). The error lists everything that is wrong.
pub fn prepare<'a>(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, inputs: &'a Path) -> Result<Ready<'a>, Error> {
    prepare_without(program, device, backend, Inputs::Folder(inputs), &[])
}

/// Like [`prepare`], but the values that these lines load are there already when the program starts.
pub(crate) fn prepare_without<'a>(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, inputs: Inputs<'a>, there: &[&ValueName]) -> Result<Ready<'a>, Error> {
    let values = program.values();
    let refused = refused(program, &values, device, backend);
    if !refused.is_empty() {
        return Err(Error::Unsupported { backend: backend.name().to_string(), lines: refused });
    }
    let loads: Vec<_> = loads(program).into_iter().filter(|(k, ..)| !there.contains(&&program.steps[*k].placed.instr.out.name)).map(|(_, v, ty)| Ok((v, whole_shape(ty)?))).collect::<Result<_, PlaceError>>()?;
    if let Inputs::Folder(folder) = inputs {
        check_inputs(folder, loads.iter().map(|(v, shape)| (v.as_str(), &shape[..])))?;
    }
    Ok(Ready { program, values, device, backend, inputs })
}

/// The inputs that a program reads: the place of the `load` in its steps, the name of the input (see [`input_name`]), and the type. A `load` in a
/// loop has the place of the loop, and is there once for every input that its rounds read.
pub fn loads(program: &DeviceProgram) -> Vec<(usize, String, &Type)> {
    fn add<'a>(i: &'a Instr, rounds: &[Round<'a>], found: &mut Vec<(ValueName, &'a Type)>) {
        match i.op.kind() {
            Kind::Load { source: v, .. } => {
                let v = source(v, rounds);
                if !found.iter().any(|f| f.0 == v) {
                    found.push((v, &i.out.ty));
                }
            }
            Kind::Loop { rounds: r, .. } => {
                for number in r.first..r.first + r.count {
                    let rounds = [rounds, &[Round { line: &i.id, name: &r.name, number }]].concat();
                    i.bodies.iter().flat_map(|b| &b.lines).for_each(|p| add(&p.instr, &rounds, found));
                }
            }
            _ => {}
        }
    }
    let mut all = vec![];
    for (k, s) in program.steps.iter().enumerate() {
        let mut found = vec![];
        if s.placed.every().iter().any(|p| matches!(p.instr.op.kind(), Kind::Load { .. })) {
            add(&s.placed.instr, &[], &mut found);
        }
        all.extend(found.into_iter().map(|(v, ty)| (k, input_name(program, &v), ty)));
    }
    all
}

/// The instructions that `device` cannot execute, each with the reason. The backend decides about those that are computed and
/// about collectives.
pub fn unsupported(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    refused(program, &program.values(), device, backend)
}

fn refused(program: &DeviceProgram, values: &Values, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    let around = Around { machine: &program.machine, values, rounds: &[] };
    program.steps.iter().flat_map(|s| refused_line(program, Line { id: s.id(), instr: &s.placed.instr, step: Some(s) }, around, device, backend)).collect()
}

/// The line itself, or those inside of it. Whether a line is supported is the same in every round.
fn refused_line(program: &DeviceProgram, line: Line, around: Around, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    let i = line.instr;
    let supported = || -> Result<(), Reason> {
        i.reads().into_iter().chain(i.outs().map(|o| &o.name)).filter_map(|v| around.values.get(v)).try_for_each(|v| reachable(v, backend))?;
        i.outs().try_for_each(|v| storable(v, backend))?;
        i.outs().try_for_each(|v| fits(v, program, around.machine, backend))?;
        match i.op.kind() {
            Kind::Load { .. } => {
                whole_shape(&i.out.ty)?;
                around.machine.local_shape(&i.out.ty)?;
            }
            Kind::Send { .. } | Kind::Move { .. } => drop(line.group(program, device, around.values)?),
            Kind::Loop { .. } => i.outs().try_for_each(|v| around.machine.local_shape(&v.ty).map(drop))?,
            Kind::Collective(_) => {
                backend.exchange(&i.op)?.supports(&i.op)?;
                line.group(program, device, around.values)?;
            }
            Kind::Compute => {
                let c = Compute::line(around.machine, line.id.clone(), i, program.local(device)?, |v| around.values.get(v))?;
                if backend.backend().is_some() { backend.supports(&c)? } else { held::supports(backend, &c)? }
            }
        }
        Ok(())
    };
    if let Err(reason) = supported() {
        return vec![Unsupported { line: line.id, instruction: i.op.mnemonic().to_string(), reason }];
    }
    let (Kind::Loop { rounds, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return vec![] };
    let (carried, machine) = (carried(i), around.machine.in_round(&rounds.name, rounds.count, 0));
    let values = around.values.inside(i, &carried);
    let around = Around { machine: &machine, values: &values, ..around };
    body.lines.iter().flat_map(|p| refused_line(program, Line::inside(program, p), around, device, backend)).collect()
}

/// Whether the device has the memory that a value is in, or imitates it.
fn reachable(v: &Value, backend: &dyn Device) -> Result<(), Error> {
    if backend.backend().is_some_and(|b| b.imitates_memories()) {
        return Ok(());
    }
    let known = backend.memories();
    let Some(memory) = v.ty.memory.as_ref().filter(|m| !known.contains(m)) else { return Ok(()) };
    let (value, memory) = (v.name.clone(), memory.clone());
    Err(if known.is_empty() { Error::Memory { value, memory } } else { Error::OtherMemory { value: value.into(), memory, known: known.into() } })
}

/// Whether a value alone has room in its memory. Whether all values together have is found when the program runs: only the device knows how many
/// places it needs. A memory that is only imitated has room for everything.
fn fits(v: &Value, program: &DeviceProgram, machine: &Machine, backend: &dyn Device) -> Result<(), Error> {
    let shares = if backend.backend().is_some() { vec![] } else { Share::all(program) };
    // a shape that is not known is the matter of others
    let (Some(share), Ok(shape)) = (Share::find(&shares, v.ty.memory.as_ref()), machine.local_shape(&v.ty)) else { return Ok(()) };
    let piece = Piece { axes: v.ty.axes.iter().zip(shape).map(|(a, n)| (&a.name, n as u64)).collect(), elem: &v.ty.elem };
    share.room(0, piece.bytes())
}

/// Whether the backend knows the element type of a value, and that has a 0 if there are padded cells.
fn storable(v: &Value, backend: &dyn Device) -> Result<(), Error> {
    let format = format(backend, &v.ty)?;
    if v.ty.axes.iter().any(|a| a.size.is_padded()) {
        // one group of cells that share a scale
        let block = v.ty.elem.dtype.block();
        let cells = v.ty.axes.iter().map(|a| if v.ty.elem.along.as_ref() == Some(&a.name) { block } else { 1 }).collect();
        format.check(&Tensor::full(cells, 0.0)).map_err(|_| Error::NoZero { value: v.name.clone(), dtype: v.ty.elem.to_string() })?;
    }
    Ok(())
}

/// Checks that a folder has a file `<value>.npy` of the given shape for every value. The error lists all that are wrong.
pub fn check_inputs<'a>(folder: &Path, loads: impl Iterator<Item = (&'a str, &'a [usize])>) -> Result<(), Error> {
    let wrong: Vec<_> = loads.filter_map(|(value, shape)| npy::check(&input(folder, value), shape).err()).collect();
    if wrong.is_empty() { Ok(()) } else { Err(Error::Inputs { wrong }) }
}

/// The name of an input as a file without its ending: `W`, or `train/W` in a program with the name `train`. So the inputs of a
/// named program are in a folder of their own.
pub fn input_name(program: &DeviceProgram, source: &ValueName) -> String {
    program.section.as_ref().map_or(source.to_string(), |name| format!("{name}/{source}"))
}

/// What `device` gives away in a `move` that it sends: the number of every receiver, and the block of the whole value for it.
/// The sender is the only device of its program, so it has the whole value.
pub fn moved(program: &DeviceProgram, s: &Step, device: usize) -> Result<Vec<(usize, Block)>, Error> {
    let group = program.members(s, device)?.ok_or(Error::NotCommunication)?;
    let to = program.crew(s.section.as_ref().ok_or(moonlet_split::Error::Unnamed)?)?;
    let receivers = to.devices.iter().enumerate().filter(|(_, d)| group[1..].contains(d));
    receivers.map(|(k, d)| Ok((*d, block(&to.machine, &s.placed.instr.out.ty, k)?))).collect()
}

/// The file of an input.
pub fn input(folder: &Path, value: &str) -> PathBuf {
    folder.join(format!("{value}.npy"))
}

impl<'a> Ready<'a> {
    /// Runs the program and returns this device's pieces of the values that the program returns, in the order of
    /// [`DeviceProgram::returns`]. That is none if it returns nothing.
    /// If this device fails, it tells the others through the transport.
    pub fn run(&self, transport: &mut dyn Transport) -> Result<Vec<Tensor>, Error> {
        self.watched(transport, &mut ())
    }

    /// Like [`Ready::run`], and tells `watch` about every line.
    pub fn watched<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Vec<Tensor>, Error> {
        let r = Memories::open(self.backend, &Share::all(self.program)).map_err(Error::Store).and_then(|mut m| self.lines(&mut m, &[], &[], transport, watch));
        r.inspect_err(|why| transport.stop(&why.to_string()))
    }

    /// Runs the program in this memory. The lines that make the values `there` are left out, because the memory has kept them. Of every pair in
    /// `carry`, the second value stays there at the end, under the name of the first one. All values that the program returns are returned, but for
    /// those that take the place of another one.
    pub(crate) fn lines<'b, W: Watch>(
        &'b self,
        memory: &'b mut Memories,
        there: &[&'b ValueName],
        carry: &[(&'b ValueName, &'b ValueName)],
        transport: &mut dyn Transport,
        watch: &mut W,
    ) -> Result<Vec<Tensor>, Error> {
        let mut last = last_uses(self.program);
        // the next run needs an input that stays
        last.extend(carry.iter().filter(|(v, from)| v == from).map(|(v, _)| (*v, self.program.steps.len())));
        let mut held = memory.held(there)?;
        let around = Around { machine: &self.program.machine, values: &self.values, rounds: &[] };
        for (k, s) in self.program.steps.iter().enumerate() {
            watch.before(k);
            let line = Line { id: s.id(), instr: &s.placed.instr, step: Some(s) };
            let failed = |reason| Error::Line { line: s.id(), reason };
            let made = if there.contains(&&line.instr.out.name) { None } else { self.line(&line, around, &|v| last[v] == k, &mut held, transport).map_err(failed)? };
            match made {
                Some(made) => {
                    watch.after(k, &made).map_err(Error::Watch)?;
                    keep(line.instr, made, around.machine, &mut held).map_err(failed)?;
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
        let form = |ty: &'a Type| -> Result<Format<'a>, Error> { Ok(format(self.backend, ty)?) };
        let results = |made: Vec<Tensor>| -> Result<Option<Vec<Tensor>>, Reason> {
            if made.len() != op.results() {
                return Err(Error::Results { found: made.len(), expected: op.results() }.into());
            }
            // the only place where computed numbers are rounded, besides the sums of a loop
            i.outs().zip(made).map(|(o, x)| Ok(form(&o.ty)?.round(x)?)).collect::<Result<Vec<_>, Reason>>().map(Some)
        };
        let group = line.group(self.program, self.device, around.values)?.unwrap_or_default();
        let id = rounds::name(&line.id, around.rounds);
        let call = Call { id: &id, group: &group, device: self.device, format: form(&out.ty)? };
        match op.kind() {
            Kind::Load { source, .. } => {
                let block = block(machine, &out.ty, self.program.local(self.device)?)?;
                let source = rounds::source(source, around.rounds);
                Ok(self.inputs.read(&input_name(self.program, &source), &whole_shape(&out.ty)?, &block, &call.format)?)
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
        let (carried, uses) = (carried(i), Uses::of(body, carry));
        let values = around.values.inside(i, &carried);
        let outs: Vec<&'a Value> = i.outs().collect();
        let ((through, whole), (next, parts)) = (outs.split_at(carry.len()), body.yields.split_at(carry.len()));
        let first: Vec<_> = carry.iter().map(|c| (&c.name, &c.first)).collect();
        // the first value stays only if somebody else reads it
        held.turn(&first, |v| !(done(v) && carry.iter().any(|c| c.first == *v) && !uses.outside.contains(v)))?;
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
                let along = rounds::joined(&part.ty, &rounds.name);
                let cells: Block = along.iter().zip(machine.local_shape(&part.ty)?).map(|(cut, size)| if *cut { n * size..(n + 1) * size } else { 0..size }).collect();
                // the first part of a sum is written where the sum will be
                let adds = n > 0 && !along.contains(&true);
                if !adds && uses.own.contains_key(v) && (&part.ty.memory, &part.ty.elem) == (&r.ty.memory, &r.ty.elem) {
                    held.aim(v, &r.name, &cells)?;
                }
                ways.push((r, v, cells, adds));
            }
            for (k, p) in body.lines.iter().enumerate() {
                let line = Line::inside(self.program, p);
                let failed = |reason| Error::Round { name: rounds.name.clone(), round: rounds.first + n, line: line.id.clone().into(), reason };
                if let Some(made) = self.line(&line, inside, &|v| uses.own.get(v) == Some(&k), held, transport).map_err(failed)? {
                    keep(line.instr, made, &machine, held).map_err(failed)?;
                }
                held.retain(|v| uses.own.get(v).is_none_or(|last| *last > k));
            }
            for (r, v, cells, adds) in ways {
                if adds { held.add(v, &r.name, &format(self.backend, &r.ty)?)? } else { held.join(v, &r.name, &cells)? }
            }
            let names = carry.iter().map(|c| &c.name).zip(through.iter().map(|r| &r.name)).map(|(c, r)| if n + 1 < rounds.count { c } else { r });
            held.turn(&names.zip(next).collect::<Vec<_>>(), |v| !uses.own.contains_key(v))?;
        }
        Ok(())
    }
}

/// A line of the program, or of a loop in it.
struct Line<'a> {
    id: InstrRef,
    instr: &'a Instr,
    /// Only outside of loops: in a loop there is no `send` and no `move` (LP5).
    step: Option<&'a Step>,
}

impl<'a> Line<'a> {
    fn inside(program: &DeviceProgram, p: &'a Placed) -> Line<'a> {
        Line { id: InstrRef { section: program.section.clone(), binary: p.binary.clone(), id: p.instr.id.clone() }, instr: &p.instr, step: None }
    }

    fn group(&self, program: &DeviceProgram, device: usize, values: &Values) -> Result<Option<Vec<usize>>, moonlet_split::Error> {
        match self.step {
            Some(s) => program.members_with(s, device, values),
            None => program.group_with(self.instr, device, values),
        }
    }

    fn receives(&self) -> bool {
        self.step.is_some_and(|s| s.receives)
    }
}

/// Stores what a line has made.
fn keep<'a>(i: &'a Instr, made: Vec<Tensor>, machine: &Machine, held: &mut Held<'a>) -> Result<(), Reason> {
    for (out, x) in i.outs().zip(made) {
        let want = machine.local_shape(&out.ty)?;
        if x.shape() != want {
            return Err(Error::Shape { found: x.shape().to_vec(), expected: want }.into());
        }
        held.put(out, x, machine)?;
    }
    Ok(())
}

/// For every value, the number of the last line that uses it on this device: the line that makes it if nothing reads it, and
/// a line after the end for the returned values.
pub fn last_uses(p: &DeviceProgram) -> HashMap<&ValueName, usize> {
    let mut last = HashMap::new();
    for (k, s) in p.steps.iter().enumerate() {
        // the output of a line of another program is not on this device, and its name can mean something else here
        let own = s.placed.instr.outs().map(|o| &o.name).filter(|_| s.section == p.section);
        last.extend(s.reads().into_iter().chain(own).map(|v| (v, k)));
    }
    last.extend(p.returns.iter().map(|v| (v, p.steps.len())));
    last
}

/// The same for the values that belong to one round of the loop `i`, which are those that its lines make and those that it carries: the number of the last
/// line inside of it that uses each. That is the number of lines for a yielded value.
pub fn last_uses_inside(i: &Instr) -> HashMap<&ValueName, usize> {
    let (Kind::Loop { carry, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return HashMap::new() };
    Uses::of(body, carry).own
}

/// The name of an instruction as a file name: `nvswitch.ar1` for `nvswitch:ar1`, `train.pcie.mv1` for `train/pcie:mv1`.
pub(crate) fn file_name(id: &InstrRef) -> String {
    id.to_string().replace(['/', ':'], ".")
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert!(unsupported(&p, 0, &host).iter().all(|u| !u.to_string().contains("no room")));
        unsupported(&p, 0, &Own).iter().map(|u| format!("{}: {}", u.line, u.reason.to_string().split(". The").next().unwrap())).collect::<Vec<_>>().join("; ")
    }

    #[test]
    fn a_device_is_told_its_shares() {
        let text = SHARED.lines().filter(|l| !l.contains("core:ld1: ")).take(7).map(|l| format!("{l}\n")).collect::<String>() + "  core:e1: position axis=a → y : {a:2} i32 ^\n  return y\n";
        let p = DeviceProgram::parse("t", &text).unwrap();
        let e = prepare(&p, 0, &Own, Path::new("")).unwrap().run(&mut Together::default()).unwrap_err();
        assert!(e.to_string().ends_with("dram 1024, l1 1024"), "{e}");
    }

    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = moonlet_split::split(include_str!("../../../../examples/matmul-2-chips.system.moonlet")).unwrap();
        let p = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        let mut last: Vec<_> = last_uses(&p).into_iter().map(|(v, k)| (v.to_string(), k)).collect();
        last.sort();
        let want = [("W", 2), ("x", 2), ("y", 4), ("y.p", 3)];
        assert_eq!(last, want.map(|(v, k)| (v.to_string(), k)));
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
        // the only file with the value that it makes and the move
        let p = files.values().map(|t| DeviceProgram::parse("test", t).unwrap()).find(|p| p.steps.len() == 2).unwrap();
        let backend = Kernels::new("test");
        let mut memory = Memories::open(&backend, &[]).unwrap();
        let mut held = memory.held(&[]).unwrap();
        held.put(&p.steps[0].placed.instr.out, Tensor::new(vec![4], vec![0.0, 1.0, 2.0, 3.0]), &p.machine).unwrap();
        let mut net = Together::default();
        let ready = Ready { program: &p, values: p.values(), device: 4, backend: &backend, inputs: Inputs::Folder(Path::new("")) };
        let around = Around { machine: &p.machine, values: &ready.values, rounds: &[] };
        let line = Line { id: p.steps[1].id(), instr: &p.steps[1].placed.instr, step: Some(&p.steps[1]) };
        ready.line(&line, around, &|_| false, &mut held, &mut net).unwrap();
        assert_eq!(net.0, want.iter().map(|(d, x)| (d.to_vec(), x.to_vec())).collect::<Vec<_>>());
    }
}
