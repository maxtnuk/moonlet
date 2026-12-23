//! Executes a device program, one line after the other.

use crate::backend::format;
use crate::held::{self, Held};
use crate::{block, fill_value, npy, whole_shape, Block, Call, Compute, Device, Error, Format, Meeting, PlaceError, Reason, Tensor, Transport, Unsupported, Watch};
use moonlet::ops::Kind;
use moonlet::{InstrRef, Type, Value, ValueName};
use moonlet_split::{DeviceProgram, Step, Values};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A device program that has passed all checks that are possible before it starts.
pub struct Ready<'a> {
    program: &'a DeviceProgram,
    values: Values<'a>,
    device: usize,
    backend: &'a dyn Device,
    inputs: &'a Path,
}

/// Checks a program before anything starts: that every instruction is supported (see [`unsupported`]), and that `inputs` has a
/// file of the right shape for every `load` (see [`input_name`]). The error lists everything that is wrong.
pub fn prepare<'a>(program: &'a DeviceProgram, device: usize, backend: &'a dyn Device, inputs: &'a Path) -> Result<Ready<'a>, Error> {
    let values = program.values();
    let refused = refused(program, &values, device, backend);
    if !refused.is_empty() {
        return Err(Error::Unsupported { backend: backend.name().to_string(), lines: refused });
    }
    let loads: Vec<_> = loads(program).into_iter().map(|(_, v, ty)| Ok((v, whole_shape(ty)?))).collect::<Result<_, PlaceError>>()?;
    check_inputs(inputs, loads.iter().map(|(v, shape)| (v.as_str(), &shape[..])))?;
    Ok(Ready { program, values, device, backend, inputs })
}

/// The inputs that a program reads: the place of the `load` in its steps, the name of the input (see [`input_name`]), and the type.
pub fn loads(program: &DeviceProgram) -> Vec<(usize, String, &Type)> {
    let load = |(k, s): (usize, &'_ Step)| match s.placed.instr.op.kind() {
        Kind::Load { source, .. } => Some((k, input_name(program, source))),
        _ => None,
    };
    program.steps.iter().enumerate().filter_map(load).map(|(k, name)| (k, name, &program.steps[k].placed.instr.out.ty)).collect()
}

/// The instructions that `device` cannot execute, each with the reason. The backend decides about those that are computed and
/// about collectives.
pub fn unsupported(program: &DeviceProgram, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    refused(program, &program.values(), device, backend)
}

fn refused(program: &DeviceProgram, values: &Values, device: usize, backend: &dyn Device) -> Vec<Unsupported> {
    let refused = |s: &Step| {
        let i = &s.placed.instr;
        let supported = || -> Result<(), Reason> {
            i.op.inputs().into_iter().chain(i.outs().map(|o| &o.name)).filter_map(|v| values.get(v)).try_for_each(|v| reachable(v, backend))?;
            i.outs().try_for_each(|v| storable(v, backend))?;
            match i.op.kind() {
                Kind::Load { .. } => {
                    whole_shape(&i.out.ty)?;
                    program.machine.local_shape(&i.out.ty)?;
                }
                // a loop has no group, so this refuses it
                Kind::Send { .. } | Kind::Move { .. } | Kind::Loop { .. } => drop(program.members_with(s, device, values)?),
                Kind::Collective(_) => {
                    backend.exchange(&i.op)?;
                    program.members_with(s, device, values)?;
                }
                Kind::Compute(_) => {
                    let c = Compute::with(program, s, device, values)?;
                    if backend.backend().is_some() { backend.supports(&c)? } else { held::supports(backend, &c)? }
                }
            }
            Ok(())
        };
        supported().err().map(|reason| Unsupported { line: s.id(), instruction: i.op.mnemonic().to_string(), reason })
    };
    program.steps.iter().filter_map(refused).collect()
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

/// Whether the backend knows the element type of a value, and that has the number in the padded cells.
fn storable(v: &Value, backend: &dyn Device) -> Result<(), Error> {
    let format = format(backend, &v.ty)?;
    if let Some(fill) = fill_value(&v.ty).ok().filter(|f| *f != 0.0) {
        format.check(&Tensor::full(vec![1; v.ty.axes.len()], fill)).map_err(|_| Error::Fill { value: v.name.clone(), fill, dtype: v.ty.elem.to_string() })?;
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
    /// Runs the program and returns this device's piece of the result, or `None` if the program returns nothing.
    /// If this device fails, it tells the others through the transport.
    pub fn run(&self, transport: &mut dyn Transport) -> Result<Option<Tensor>, Error> {
        self.watched(transport, &mut ())
    }

    /// Like [`Ready::run`], and tells `watch` about every line.
    pub fn watched<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Option<Tensor>, Error> {
        let r = self.lines(transport, watch);
        r.inspect_err(|why| transport.stop(&why.to_string()))
    }

    fn lines<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Option<Tensor>, Error> {
        let last = last_uses(self.program);
        let mut values = Held::new(self.backend, &self.program.machine).map_err(Error::Store)?;
        for (k, s) in self.program.steps.iter().enumerate() {
            watch.before(k);
            let failed = |reason| Error::Line { line: s.id(), reason };
            match self.step((k, s), &last, &mut values, transport).map_err(failed)? {
                Some(made) => {
                    watch.after(k, &made).map_err(Error::Watch)?;
                    for (out, x) in s.placed.instr.outs().zip(made) {
                        let want = self.program.machine.local_shape(&out.ty)?;
                        if x.shape() != want {
                            return Err(failed(Error::Shape { found: x.shape().to_vec(), expected: want }.into()));
                        }
                        values.put(out, x).map_err(failed)?;
                    }
                }
                None => {
                    // to copy them to the host takes time
                    let seen = s.placed.instr.outs().filter(|_| watch.wants(k)).map(|o| values.get(&o.name)).collect::<Result<Vec<_>, _>>().map_err(failed)?;
                    watch.after(k, &seen).map_err(Error::Watch)?;
                }
            }
            values.retain(|v| last[v] > k);
        }
        self.program.returns.as_ref().map(|v| values.get(v)).transpose().map_err(Error::Store)
    }

    /// The values that a line makes on this device: an empty list for the sending side of a `send`, and `None` if they are in the memory of the
    /// device already.
    fn step(&self, (k, s): (usize, &'a Step), last: &HashMap<&ValueName, usize>, values: &mut Held<'a>, transport: &mut dyn Transport) -> Result<Option<Vec<Tensor>>, Reason> {
        let (op, out) = (&s.placed.instr.op, &s.placed.instr.out);
        let machine = &self.program.machine;
        let form = |ty: &'a Type| -> Result<Format<'a>, Error> { Ok(format(self.backend, ty)?) };
        let results = |made: Vec<Tensor>| -> Result<Option<Vec<Tensor>>, Reason> {
            if made.len() != op.results() {
                return Err(Error::Results { found: made.len(), expected: op.results() }.into());
            }
            // the only place where computed numbers are rounded
            s.placed.instr.outs().zip(made).map(|(o, x)| Ok(form(&o.ty)?.round(x)?)).collect::<Result<Vec<_>, Reason>>().map(Some)
        };
        let group = self.program.members_with(s, self.device, &self.values)?.unwrap_or_default();
        let id = s.id();
        let call = Call { id: &id, group: &group, device: self.device, format: form(&out.ty)? };
        match op.kind() {
            Kind::Load { source, .. } => {
                let block = block(machine, &out.ty, self.program.local(self.device)?)?;
                Ok(npy::read_block(&input(self.inputs, &input_name(self.program, source)), &whole_shape(&out.ty)?, &block, &call.format)?)
            }
            Kind::Compute(_) => {
                let c = Compute::with(self.program, s, self.device, &self.values)?;
                let (backend, all) = match values {
                    Held::Host(backend, all) => (backend, all),
                    Held::Device(stored) => return stored.run(&c, s.placed.instr.outs(), |v| last[v] == k).map(|()| None),
                };
                let value = |v: &ValueName| all.get(v).ok_or_else(|| Error::NotHere { value: v.clone() });
                let inputs = c.inputs.iter().map(|v| value(&v.name)).collect::<Result<Vec<_>, _>>()?;
                return results(backend.run_all(&c, &inputs)?);
            }
            Kind::Collective(_) => {
                let m = Meeting::new(self.program, &self.values, &s.placed.instr, &id, &group, self.device, self.backend)?;
                let inputs = op.inputs().into_iter().map(|v| values.get(v)).collect::<Result<Vec<_>, _>>()?;
                return results(self.backend.exchange(op)?.run(&m, &inputs.iter().collect::<Vec<_>>(), transport)?);
            }
            Kind::Loop { .. } => return Err(moonlet_split::Error::Unsupported { what: "not supported yet".to_string(), line: op.to_string() }.into()),
            Kind::Send { .. } if s.receives => transport.recv(&call, &machine.local_shape(&out.ty)?),
            Kind::Send { x, .. } => return transport.send(&call, &values.get(x)?).map(|_| Some(vec![])),
            Kind::Move { .. } if s.receives => {
                let call = Call { group: &[group[0], self.device], ..call };
                transport.recv(&call, &machine.local_shape(&out.ty)?)
            }
            Kind::Move { x, .. } => {
                let x = values.get(x)?;
                // neighbours that get the same block get the same message
                for same in moved(self.program, s, self.device)?.chunk_by(|a, b| a.1 == b.1) {
                    let to: Vec<_> = same.iter().map(|(d, _)| *d).collect();
                    transport.send_all(&call, &to, &x.part(&same[0].1))?;
                }
                return Ok(Some(vec![]));
            }
        }
        .map(|x| Some(vec![x]))
    }
}

/// For every value, the number of the last line that uses it on this device: the line that makes it if nothing reads it, and
/// a line after the end for the returned value.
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

/// The name of an instruction as a file name: `nvswitch.ar1` for `nvswitch:ar1`, `train.pcie.mv1` for `train/pcie:mv1`.
pub(crate) fn file_name(id: &InstrRef) -> String {
    id.to_string().replace(['/', ':'], ".")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kernels;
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
        let mut held = Held::new(&backend, &p.machine).unwrap();
        held.put(&p.steps[0].placed.instr.out, Tensor::new(vec![4], vec![0.0, 1.0, 2.0, 3.0])).unwrap();
        let mut net = Together::default();
        let ready = Ready { program: &p, values: p.values(), device: 4, backend: &backend, inputs: Path::new("") };
        ready.step((1, &p.steps[1]), &last_uses(&p), &mut held, &mut net).unwrap();
        assert_eq!(net.0, want.iter().map(|(d, x)| (d.to_vec(), x.to_vec())).collect::<Vec<_>>());
    }
}
