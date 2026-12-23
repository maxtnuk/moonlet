//! Executes a device program, one line after the other.

use crate::backend::format;
use crate::{block, fill_value, npy, whole_shape, Backend, Block, Call, Compute, Format, Meeting, Tensor, Transport, Watch};
use moonlet::ops::Kind;
use moonlet::{InstrRef, Type, Value, ValueName};
use moonlet_split::{DeviceProgram, Step};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// A device program that has passed all checks that are possible before it starts.
pub struct Ready<'a> {
    program: &'a DeviceProgram,
    device: usize,
    backend: &'a dyn Backend,
    inputs: &'a Path,
}

/// Checks a program before anything starts: that every instruction is supported (see [`unsupported`]), and that `inputs` has a
/// file of the right shape for every `load` (see [`input_name`]). The error lists everything that is wrong.
pub fn prepare<'a>(program: &'a DeviceProgram, device: usize, backend: &'a dyn Backend, inputs: &'a Path) -> Result<Ready<'a>, String> {
    let refused = unsupported(program, device, backend);
    if !refused.is_empty() {
        return Err(format!("{} instructions cannot run on the backend '{}':\n  {}", refused.len(), backend.name(), refused.join("\n  ")));
    }
    let loads: Vec<_> = loads(program).into_iter().map(|(_, v, ty)| Ok((v, whole_shape(ty)?))).collect::<Result<_, String>>()?;
    check_inputs(inputs, loads.iter().map(|(v, shape)| (v.as_str(), &shape[..])))?;
    Ok(Ready { program, device, backend, inputs })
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
pub fn unsupported(program: &DeviceProgram, device: usize, backend: &dyn Backend) -> Vec<String> {
    let refused = |s: &Step| {
        let i = &s.placed.instr;
        let why = match i.op.kind() {
            Kind::Load { .. } => whole_shape(&i.out.ty).and_then(|_| program.machine.local_shape(&i.out.ty).map_err(|e| e.to_string())).map(|_| ()),
            Kind::Send { .. } | Kind::Move { .. } => program.members(s, device).map_err(|e| e.to_string()).map(|_| ()),
            Kind::Collective(_) => backend.exchange(&i.op).and_then(|_| program.members(s, device).map_err(|e| e.to_string())).map(|_| ()),
            Kind::Compute(_) => Compute::new(program, s, device).and_then(|c| backend.supports(&c)),
        };
        i.outs().try_for_each(|v| storable(v, backend)).and(why).err().map(|e| format!("{}: {}: {e}", s.id(), i.op.mnemonic()))
    };
    program.steps.iter().filter_map(refused).collect()
}

/// Whether the backend knows the element type of a value, and that has the number in the padded cells.
fn storable(v: &Value, backend: &dyn Backend) -> Result<(), String> {
    let format = format(backend, &v.ty)?;
    if let Some(fill) = fill_value(&v.ty).ok().filter(|f| *f != 0.0) {
        format.check(&Tensor::full(vec![1; v.ty.axes.len()], fill)).map_err(|_| format!("{} is padded with {fill}, which {} cannot hold", v.name, v.ty.elem))?;
    }
    Ok(())
}

/// Checks that a folder has a file `<value>.npy` of the given shape for every value. The error lists all that are wrong.
pub fn check_inputs<'a>(folder: &Path, loads: impl Iterator<Item = (&'a str, &'a [usize])>) -> Result<(), String> {
    let wrong: Vec<_> = loads.filter_map(|(value, shape)| npy::check(&input(folder, value), shape).err()).collect();
    if wrong.is_empty() { Ok(()) } else { Err(format!("{} inputs cannot be used:\n  {}", wrong.len(), wrong.join("\n  "))) }
}

/// The name of an input as a file without its ending: `W`, or `train/W` in a program with the name `train`. So the inputs of a
/// named program are in a folder of their own.
pub fn input_name(program: &DeviceProgram, source: &ValueName) -> String {
    program.section.as_ref().map_or(source.to_string(), |name| format!("{name}/{source}"))
}

/// What `device` gives away in a `move` that it sends: the number of every receiver, and the block of the whole value for it.
/// The sender is the only device of its program, so it has the whole value.
pub fn moved(program: &DeviceProgram, s: &Step, device: usize) -> Result<Vec<(usize, Block)>, String> {
    let group = program.members(s, device).map_err(|e| e.to_string())?.ok_or("not communication")?;
    let to = program.crew(s.section.as_ref().ok_or("a move needs named programs")?).map_err(|e| e.to_string())?;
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
    pub fn run(&self, transport: &mut dyn Transport) -> Result<Option<Tensor>, String> {
        self.watched(transport, &mut ())
    }

    /// Like [`Ready::run`], and tells `watch` about every line.
    pub fn watched<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Option<Tensor>, String> {
        let r = self.lines(transport, watch);
        r.inspect_err(|why| transport.stop(why))
    }

    fn lines<W: Watch>(&self, transport: &mut dyn Transport, watch: &mut W) -> Result<Option<Tensor>, String> {
        let last = last_uses(self.program);
        let mut values: HashMap<&ValueName, Tensor> = HashMap::new();
        for (k, s) in self.program.steps.iter().enumerate() {
            watch.before(k);
            let made = self.step(s, &values, transport).map_err(|e| format!("{}: {e}", s.id()))?;
            watch.after(k, &made)?;
            for (out, x) in s.placed.instr.outs().zip(made) {
                let want = self.program.machine.local_shape(&out.ty).map_err(|e| e.to_string())?;
                if x.shape() != want {
                    return Err(format!("{}: the result has the shape {:?} instead of {want:?}", s.id(), x.shape()));
                }
                values.insert(&out.name, x);
            }
            values.retain(|v, _| last[v] > k);
        }
        Ok(self.program.returns.as_ref().and_then(|v| values.remove(v)))
    }

    /// The values that a line makes on this device. None for the sending side of a `send`.
    fn step(&self, s: &'a Step, values: &HashMap<&ValueName, Tensor>, transport: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        let (op, out) = (&s.placed.instr.op, &s.placed.instr.out);
        let value = |v: &ValueName| values.get(v).ok_or_else(|| format!("{v} is not on this device"));
        let machine = &self.program.machine;
        let form = |ty: &'a Type| -> Result<Format<'a>, String> { Ok(format(self.backend, ty)?) };
        let results = |made: Vec<Tensor>| -> Result<Vec<Tensor>, String> {
            let want = op.results();
            if made.len() != want {
                return Err(format!("the backend made {} results instead of {want}", made.len()));
            }
            // the only place where computed numbers are rounded
            s.placed.instr.outs().zip(made).map(|(o, x)| Ok(form(&o.ty)?.round(x)?)).collect()
        };
        let group = self.program.members(s, self.device).map_err(|e| e.to_string())?.unwrap_or_default();
        let id = s.id();
        let call = Call { id: &id, group: &group, device: self.device, format: form(&out.ty)? };
        match op.kind() {
            Kind::Load { source, .. } => {
                let block = block(machine, &out.ty, self.program.local(self.device).map_err(|e| e.to_string())?)?;
                npy::read_block(&input(self.inputs, &input_name(self.program, source)), &whole_shape(&out.ty)?, &block, &call.format)
            }
            Kind::Compute(_) => {
                let c = Compute::new(self.program, s, self.device)?;
                let inputs = c.inputs.iter().map(|v| value(&v.name)).collect::<Result<Vec<_>, _>>()?;
                return results(self.backend.run_all(&c, &inputs)?);
            }
            Kind::Collective(_) => {
                let m = Meeting::new(self.program, &s.placed.instr, &id, &group, self.device, self.backend)?;
                let inputs = op.inputs().into_iter().map(value).collect::<Result<Vec<_>, _>>()?;
                return results(self.backend.exchange(op)?.run(&m, &inputs, transport)?);
            }
            Kind::Send { .. } if s.receives => transport.recv(&call, &machine.local_shape(&out.ty).map_err(|e| e.to_string())?),
            Kind::Send { x, .. } => return transport.send(&call, value(x)?).map(|_| vec![]),
            Kind::Move { .. } if s.receives => {
                let call = Call { group: &[group[0], self.device], ..call };
                transport.recv(&call, &machine.local_shape(&out.ty).map_err(|e| e.to_string())?)
            }
            Kind::Move { x, .. } => {
                let x = value(x)?;
                for (to, block) in moved(self.program, s, self.device)? {
                    transport.send(&Call { group: &[self.device, to], ..call }, &x.block(&block))?;
                }
                return Ok(vec![]);
            }
        }
        .map(|x| vec![x])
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

    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = moonlet_split::split(include_str!("../../../../examples/matmul-2-chips.system.moonlet")).unwrap();
        let p = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        let mut last: Vec<_> = last_uses(&p).into_iter().map(|(v, k)| (v.to_string(), k)).collect();
        last.sort();
        let want = [("W", 2), ("x", 2), ("y", 4), ("y.p", 3)];
        assert_eq!(last, want.map(|(v, k)| (v.to_string(), k)));
    }
}
