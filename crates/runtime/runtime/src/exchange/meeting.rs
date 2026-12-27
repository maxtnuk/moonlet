//! What the devices of a group send to each other for one line.

use crate::{block, Block, Call, Error, OpTable, Reason, Tensor, Transport};
use moonlet::{ops, Instr, Op, Type, ValueName};
use moonlet_split::{DeviceProgram, Machine, Values};
use std::sync::LazyLock;

/// How a collective instruction is executed: what every device sends and receives.
///
/// All devices of the group call it for the same line, and each one returns its own piece of the result. Two devices must not
/// both wait: when one sends, the other has to receive. The methods of [`Transport`] keep to that, and calling them one after the
/// other does too, if all devices do it in the same order.
pub trait Exchange: Send + Sync {
    /// The local pieces of all results. `inputs` are the local pieces of the values read. A sum must be rounded before it is sent
    /// on, with `m.call.format.round(sum)`.
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason>;

    /// Whether [`run`](Exchange::run) does what the line says; if not, why. Asked before a run starts. Without an implementation: no for a
    /// sum in a certain order (`order=[0 1 2]`), which has to be made in `f64` and rounded once, and yes for everything else. An
    /// exchange that adds with [`Transport::all_reduce_ordered`] can say yes.
    fn supports(&self, op: &Op) -> Result<(), Reason> {
        match op.reduce_order().filter(|o| o.list().is_some()) {
            Some(order) => Err(Error::Order { order: order.clone() }.into()),
            None => Ok(()),
        }
    }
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
    /// The machine of the program, or inside of a loop that of the round.
    machine: &'a Machine,
}

impl<'a> Meeting<'a> {
    /// `call` has the format of the first value read.
    pub(crate) fn new(program: &'a DeviceProgram, machine: &'a Machine, values: &Values<'a>, i: &'a Instr, call: Call<'a>) -> Result<Meeting<'a>, Error> {
        Ok(Meeting { op: &i.op, call, inputs: Meeting::inputs(values, i)?, out: &i.out.ty, program, machine })
    }

    pub(crate) fn inputs(values: &Values<'a>, i: &Instr) -> Result<Vec<&'a Type>, Error> {
        let made = |v: &ValueName| values.get(v).map(|v| &v.ty).ok_or_else(|| moonlet_split::Error::NotMade { value: v.clone() });
        Ok(i.op.inputs().into_iter().map(made).collect::<Result<_, _>>()?)
    }

    /// The block of a whole value that member `k` of the group holds, padding included.
    pub fn block(&self, ty: &Type, k: usize) -> Result<Block, Error> {
        Ok(block(self.machine, ty, self.program.local(self.call.group[k])?)?)
    }

    /// The position of an axis in the result.
    pub fn axis(&self, name: &moonlet::Name) -> Result<usize, Error> {
        self.out.axes.iter().position(|a| a.name == *name).ok_or_else(|| Error::NoAxis { axis: name.clone() })
    }
}

struct AllReduce;
struct AllGather;
struct AllToAll;

impl Exchange for AllReduce {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        Ok(vec![match m.call.group {
            [_] => inputs[0].clone(), // a device that a stage does not list keeps its value
            _ => net.all_reduce_ordered(&m.call, m.op.reduce_order().ok_or(Error::NoOrder)?, m.op.reduce_op()?, inputs[0])?,
        }])
    }

    fn supports(&self, _: &Op) -> Result<(), Reason> {
        Ok(())
    }
}

impl Exchange for AllGather {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let (axis, order) = (m.axis(m.op.axis("axis")?)?, m.op.order().ok_or(Error::NoOrder)?);
        Ok(vec![match m.call.group {
            [_] => inputs[0].clone(),
            _ => net.all_gather(&m.call, axis, order, inputs[0])?,
        }])
    }
}

impl Exchange for AllToAll {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let axes = [m.axis(m.op.axis("from")?)?, m.axis(m.op.axis("to")?)?];
        Ok(vec![net.all_to_all(&m.call, axes, m.op.order().ok_or(Error::NoOrder)?, inputs[0])?])
    }
}

static STANDARD: LazyLock<OpTable<Box<dyn Exchange>>> = LazyLock::new(|| {
    let mut all = OpTable::default();
    let mut add = |name, e| all.add(ops::find(name).expect("a standard instruction"), e).expect("different names");
    add("all_reduce", Box::new(AllReduce) as Box<dyn Exchange>);
    add("all_gather", Box::new(AllGather));
    add("all_to_all", Box::new(AllToAll));
    all
});

/// The exchange of `all_reduce`, `all_gather` and `all_to_all`, which every backend has.
pub fn standard_exchange(op: &Op) -> Result<&'static dyn Exchange, Error> {
    match STANDARD.get(op) {
        Ok(e) => Ok(&**e),
        Err(_) => Err(Error::NoExchange),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Format, Kernels};
    use moonlet::Name;
    use test_case::test_case;

    /// Stands for a library that adds in an order of its own.
    struct Own;

    impl Exchange for Own {
        fn run(&self, _: &Meeting, _: &[&Tensor], _: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
            unreachable!()
        }
    }

    /// A program with an exchange that promises no order is refused before it starts, unless the line promises none either.
    #[test_case(false, "[1 2 0]" => ""; "the standard one keeps every order")]
    #[test_case(true, "any" => ""; "nothing is promised")]
    #[test_case(true, "[0 1 2]" => "nvswitch:ar1: all_reduce: the exchange that this backend has for it does not promise to add in the order `[0 1 2]`; write `order=any` if the last digits do not matter, or say in Exchange::supports that it does"; "from left to right")]
    fn an_exchange_of_its_own(own: bool, order: &str) -> String {
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 3\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:6/chip, k:2}} f64 +chip\n  nvswitch:ar1: all_reduce x group=chip op=sum order={order} → y : {{t:6/chip, k:2}} f64 ^  after(chip:ld1)\n  return y\n");
        let p = DeviceProgram::parse("test", &text).unwrap();
        let mut backend = Kernels::new("test");
        if own {
            backend.add_exchange(ops::find("all_reduce").unwrap(), Own).unwrap();
        }
        crate::Unsupported::of(&p, 0, &backend).iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n")
    }

    /// In round 1 of 2, chip 1 has the last quarter of an axis that the chips have halves of.
    #[test_case("{t:8/(chip·i)} f64" => vec![2..4, 6..8]; "pieces of what each one has")]
    #[test_case("{t:8/i} f64 ^chip" => vec![4..8, 4..8]; "the same piece")]
    fn blocks_in_a_round(ty: &str) -> Vec<std::ops::Range<usize>> {
        let text = "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {t:8/chip} f64\n  nvswitch:ar1: all_reduce x group=chip op=sum order=[0 1] → y : {t:8/chip} f64\n";
        let p = DeviceProgram::parse("test", text).unwrap();
        let (machine, values) = (p.machine.in_round(&Name::new("i").unwrap(), 2, 1), p.values());
        let id = p.steps[1].id();
        let m = Meeting::new(&p, &machine, &values, &p.steps[1].placed.instr, Call { id: &id, group: &[0, 1], device: 0, format: Format::f64() }).unwrap();
        (0..2).map(|k| m.block(&ty.parse().unwrap(), k).unwrap()[0].clone()).collect()
    }
}
