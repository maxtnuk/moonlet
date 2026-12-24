//! What a system computes, to compare something else than a model with it, such as what a run did.

use super::lines::Lines;
use super::moved::Longer;
use super::{Expr, Exprs, Id};
use crate::Unclear;
use moonlet::ops::{Instructions, Kind};
use moonlet::{System, ValueName};

/// Every value of a system as an expression over its inputs, in which nothing is divided. Two values that are computed in the same
/// way are one expression, by the same rules as in [`same`](crate::same()). So are two of which one has the cells of the other with its axes
/// in another order.
pub struct Whole {
    exprs: Exprs,
    lines: Lines,
}

impl Whole {
    /// The system must have no violations and no loops. `known` are the instructions with parts. An input is the expression `input` with
    /// the name that the line loads, such as `W@2`.
    pub fn of(system: &System, known: &Instructions) -> Result<Whole, Unclear> {
        let (mut exprs, mut lines, mut longer) = (Exprs::default(), Lines::new(known), Longer::default());
        for p in &system.program.instrs {
            if let (Kind::Load { source, at: [], .. }, Some(read)) = (p.instr.op.kind(), p.instr.loaded()) {
                let elem = p.instr.out.ty.elem.to_string();
                let mut id = exprs.add(Expr::input(&source.to_string(), elem.clone()));
                for (axis, n) in read.numbers().into_iter().flatten() {
                    id = exprs.add(Expr::select(id, read.ty.axes[axis].name.as_str(), n, elem.clone()));
                }
                lines.values.insert(p.instr.out.name.clone(), id);
            } else {
                let i = &p.instr;
                let reads = i.op.operands().iter().map(|o| lines.read(p.at(), &o.value)).collect::<Result<Vec<_>, _>>()?;
                if let Some(id) = longer.moved(&exprs, i, &reads) {
                    lines.values.insert(i.out.name.clone(), id);
                    continue;
                }
                lines.step(&mut exprs, p)?;
                longer.note(&exprs, i, &reads, lines.values[&i.out.name]);
            }
        }
        Ok(Whole { exprs, lines })
    }

    /// The expression of a value.
    pub fn value(&self, name: &ValueName) -> Option<Id> {
        self.lines.values.get(name).copied()
    }

    /// The number of an expression, if the system computes it.
    pub fn find(&self, e: Expr) -> Option<Id> {
        self.exprs.find(e)
    }

    /// All expressions, the one with number `k` at `k`. Each reads only those before it.
    pub fn all(&self) -> &[Expr] {
        self.exprs.all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::text;

    #[test]
    fn pieces_do_not_matter_and_computations_do() {
        let system = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x@1 ← ext → x : {t:4, h:4/chip} f32
  chip:ld2: load w ← ext → w : {h:4/chip, f:2} f32
  chip:m1: matmul x[t, h/chip], w[h/chip, f] contract=h → y.p : {t:4, f:2} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:4, f:2} f32 ^  after(chip:m1)
  chip:e1: silu y[t, f] → z : {t:4, f:2} f32 ^  after(nvswitch:ar1)
  return z
";
        let system = System::parse("s", system).unwrap();
        let whole = Whole::of(&system, &Instructions::standard()).unwrap();
        let id = |name: &str| system.program.instrs.iter().map(|p| &p.instr.out.name).find(|v| v.to_string() == name).and_then(|v| whole.value(v)).unwrap();
        assert_eq!(id("y.p"), id("y"));
        assert_ne!(id("y"), id("z"));
        assert_eq!(whole.all()[id("x")].attrs, ["x@1"]);
        let product = |over: &str| Expr { op: "matmul".into(), attrs: text(&[over]), reads: vec![id("w"), id("x")], result: 0, elem: "f32".into() };
        assert_eq!((whole.find(product("h")), whole.find(product("t"))), (Some(id("y")), None));
    }
}
