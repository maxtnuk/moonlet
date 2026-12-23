//! What the devices of a group send to each other for one line.

use crate::backend::format;
use crate::{block, Backend, Block, Call, OpTable, Tensor, Transport};
use moonlet::{ops, Instr, InstrRef, Op, Type, ValueName};
use moonlet_split::DeviceProgram;
use std::sync::LazyLock;

/// How a collective instruction is executed: what every device sends and receives.
///
/// All devices of the group call it for the same line, and each one returns its own piece of the result. Two devices must not
/// both wait: when one sends, the other has to receive. The methods of [`Transport`] keep to that, and calling them one after the
/// other does too, if all devices do it in the same order.
pub trait Exchange: Send + Sync {
    /// The local pieces of all results. `inputs` are the local pieces of the values read. A sum must be rounded before it is sent
    /// on, with `m.call.format.round(sum)`.
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String>;
}

/// One line of a collective instruction as one device sees it.
pub struct Meeting<'a> {
    pub op: &'a Op,
    /// The devices that take part and the format of the first value read, for the methods of [`Transport`].
    pub call: Call<'a>,
    /// The types of the values read.
    pub inputs: Vec<&'a Type>,
    /// The type of the result, or of the first one.
    pub out: &'a Type,
    program: &'a DeviceProgram,
}

impl<'a> Meeting<'a> {
    pub(crate) fn new(program: &'a DeviceProgram, i: &'a Instr, id: &'a InstrRef, group: &'a [usize], device: usize, backend: &'a dyn Backend) -> Result<Meeting<'a>, String> {
        let made = |v: &ValueName| program.type_of(v).ok_or_else(|| format!("no instruction of this program makes {v}"));
        let inputs = i.op.inputs().into_iter().map(made).collect::<Result<Vec<_>, _>>()?;
        let format = format(backend, inputs.first().ok_or("nothing is read")?)?;
        Ok(Meeting { op: &i.op, call: Call { id, group, device, format }, inputs, out: &i.out.ty, program })
    }

    /// The block of a whole value that member `k` of the group holds, padding included.
    pub fn block(&self, ty: &Type, k: usize) -> Result<Block, String> {
        block(&self.program.machine, ty, self.program.local(self.call.group[k]).map_err(|e| e.to_string())?)
    }

    /// The position of an axis in the result.
    pub fn axis(&self, name: &moonlet::Name) -> Result<usize, String> {
        self.out.axes.iter().position(|a| a.name == *name).ok_or_else(|| format!("no axis {name}"))
    }
}

struct AllReduce;
struct AllGather;

impl Exchange for AllReduce {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        Ok(vec![match m.call.group {
            [_] => inputs[0].clone(), // a device that a stage does not list keeps its value
            _ => net.all_reduce(&m.call, m.op.reduce_op().map_err(|e| e.to_string())?, inputs[0])?,
        }])
    }
}

impl Exchange for AllGather {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        let (axis, order) = (m.axis(m.op.axis("axis").map_err(|e| e.to_string())?)?, m.op.order().ok_or("no order=")?);
        Ok(vec![match m.call.group {
            [_] => inputs[0].clone(),
            _ => net.all_gather(&m.call, axis, order, inputs[0])?,
        }])
    }
}

type Exchanges = OpTable<Box<dyn Exchange>>;

static STANDARD: LazyLock<Exchanges> = LazyLock::new(|| {
    let mut all = OpTable::default();
    let mut add = |name, e| all.add(ops::find(name).expect("a standard instruction"), e).expect("different names");
    add("all_reduce", Box::new(AllReduce) as Box<dyn Exchange>);
    add("all_gather", Box::new(AllGather));
    all
});

/// The exchange of `all_reduce` and `all_gather`, which every backend has.
pub fn standard_exchange(op: &Op) -> Result<&'static dyn Exchange, String> {
    match STANDARD.get(op) {
        Ok(e) => Ok(&**e),
        Err(_) => Err("the runtime has no such communication; a device program can add it (moonlet_runtime::Kernels::add_exchange)".to_string()),
    }
}
