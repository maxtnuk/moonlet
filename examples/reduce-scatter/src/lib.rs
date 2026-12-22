//! `reduce_scatter`, a communication instruction that Moonlet does not have. No crate of Moonlet is changed for it.
//!
//! ```text
//! nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:8/chip, ffn:16} f64
//! ```
//!
//! Every device of the group has a partial sum, and gets only its own piece of the whole sum. That is `all_reduce` and then
//! cutting, but each device receives only what it keeps.
//!
//! - **What it means** is [`Instruction`] and [`Collective`]: how a line is written, what the result is, and who takes part.
//!   With the table of [`instructions`], the parser, the verifier, `moonlet_split` and `moonlet-cost` know it.
//! - **What the devices send** is [`Exchange`], for [`backend`]. [`emitters`] has the same as Rust source, for executables.

use moonlet::ops::{AttrKind, Collective, Instruction, Instructions, Kind, Party, Syntax};
use moonlet::verify::{Expected, Line, Rule, State, Transfer};
use moonlet::{Digit, Op, Type};
use moonlet_codegen::{Emitters, Site};
use moonlet_runtime::{Exchange, Kernels, Meeting, Tensor, Transport};

struct ReduceScatter(Syntax);

impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let digits = partial(inputs[0], op);
        let mut s = t.reduced(State::of(inputs[0]), level)?;
        let Some(a) = s.axes.iter_mut().find(|a| a.name == *axis) else {
            t.bad(Rule::OP2, format!("the input has no axis {axis}"));
            return None;
        };
        a.split.extend(digits);
        Some(Expected::Exact(s))
    }
}

impl Collective for ReduceScatter {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        Party::Pieces(partial(inputs[0], op))
    }

    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

/// The digits of `group=` over which the input is a partial sum.
fn partial(x: &Type, op: &Op) -> Vec<Digit> {
    State::of(x).partial.into_iter().filter(|d| Some(&d.level) == op.level()).collect()
}

/// The first device adds up all values, in the order of the group, and gives every device its piece.
impl Exchange for ReduceScatter {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        let (x, axis) = (inputs[0], m.axis(m.op.axis("axis").map_err(|e| e.to_string())?)?);
        let mut shape = x.shape().to_vec();
        shape[axis] /= m.call.group.len();
        let mut pieces = vec![];
        if let Some((sum, others)) = net.gather(&m.call, x)?.split_first_mut() {
            for y in others {
                sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
            }
            let sum = m.call.format.round(sum.clone())?;
            for k in 0..m.call.group.len() {
                let mut cells: Vec<_> = shape.iter().map(|n| 0..*n).collect();
                cells[axis] = k * shape[axis]..(k + 1) * shape[axis];
                pieces.push(sum.block(&cells));
            }
        }
        Ok(vec![net.scatter(&m.call, &pieces, &shape)?])
    }
}

fn definition() -> ReduceScatter {
    ReduceScatter(Syntax::names("reduce_scatter", 1).attr("group", AttrKind::Level).attr("axis", AttrKind::Axis).attr("op", AttrKind::ReduceOp))
}

/// The standard instructions and `reduce_scatter`, for everything that reads a system.
pub fn instructions() -> Instructions {
    let mut all = Instructions::standard();
    all.add(definition()).expect("the name is free");
    all
}

/// The CPU backend, with `reduce_scatter` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_exchange(instructions().find("reduce_scatter").expect("just added"), definition()).expect("a new name");
    all
}

/// What can be built into executables, with `reduce_scatter` added.
pub fn emitters() -> Emitters {
    let mut all = Emitters::standard();
    all.add_exchange(instructions().find("reduce_scatter").expect("just added"), write).expect("a new name");
    all
}

/// The same as [`Exchange::run`], with the sizes written out.
fn write(s: &Site) -> Result<String, String> {
    let axis = s.op.axis("axis").map_err(|e| e.to_string())?;
    let k = s.out.axes.iter().position(|a| a.name == *axis).ok_or_else(|| format!("no axis {axis}"))?;
    let (shape, n) = (&s.outputs[0], s.outputs[0][k]);
    let cells: Vec<_> = shape.iter().enumerate().map(|(i, m)| if i == k { format!("k * {n}..(k + 1) * {n}") } else { format!("0..{m}") }).collect();
    Ok(format!(
        "let mut pieces = vec![];
if let Some((sum, others)) = net.gather(call, in0)?.split_first_mut() {{
    for y in others {{
        sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
    }}
    let sum = call.format.round(sum.clone())?;
    for k in 0..{} {{
        pieces.push(sum.block(&[{}]));
    }}
}}
net.scatter(call, &pieces, &{shape:?})?",
        s.inputs[0][k] / n,
        cells.join(", "),
    ))
}
