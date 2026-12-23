//! What devices give each other: `send`, `move`, `all_reduce` and `all_gather`.

use super::{fits, lens, line, strings, Cases, Emit};
use crate::numbers::spans;
use crate::Error;
use moonlet::ops::Kind;
use moonlet::{Addend, ReduceOp, Type, ValueName};
use moonlet_runtime::moved;
use moonlet_split::Step;

impl<'a> Emit<'a> {
    /// The type of what a line sends.
    fn sent(&self, s: &'a Step) -> &'a Type {
        let i = &s.placed.instr;
        // a line of another program sends what it makes
        i.op.inputs().first().filter(|_| matches!(i.op.kind(), Kind::Collective(_))).and_then(|v| self.values.get(v)).map_or(&i.out.ty, |v| &v.ty)
    }

    /// The sending side of a `move`: every receiver gets its block of the whole value.
    pub(super) fn give(&mut self, s: &Step, x: &ValueName) -> Result<(), Error> {
        let (id, held) = (s.id(), self.shape_of(x)?);
        let [device] = self.runs else { return Err(line(id, Error::SeveralSenders)) };
        let versions = self.versions(|p, s| Ok(moved(p.program, s, *device)?))?;
        for (k, (to, _)) in versions[0].iter().enumerate() {
            for (v, all) in versions.iter().enumerate() {
                let (block, held) = (&all[k].1, held.iter().map(|n| n.0[v]).collect::<Vec<_>>());
                if block.iter().zip(&held).any(|(b, n)| b.end > *n) || block.len() != held.len() {
                    return Err(line(id, Error::Outside { block: block.clone(), value: x.clone(), shape: held }));
                }
            }
            let cells = spans(&versions.iter().map(|all| all[k].1.clone()).collect::<Vec<_>>());
            self.numbered = true;
            let call = format!("&Call {{ id: &id(\"{id}\"), group: &[device, {to}], device, format: {} }}", form(&s.placed.instr.out.ty));
            let part = if lens(&cells) == held { String::new() } else { format!(".block(&{})", self.formulas.block(&cells)?) };
            self.line(1, &format!("d.net.send({call}, &v.{}{part}).map_err(at(\"{id}\"))?;", self.names[x]));
        }
        Ok(())
    }

    /// The devices that communicate in a line; for a `move` that is received, the two ends of the message.
    pub(super) fn groups(&self, s: &Step) -> Result<Cases<Vec<usize>>, Error> {
        self.cases(|d| {
            let all = self.program.members_with(s, d, &self.values)?.ok_or_else(|| line(s.id(), Error::NoGroup))?;
            Ok(if matches!(s.placed.instr.op.kind(), Kind::Move { .. }) { vec![all[0], d] } else { all })
        })
    }

    pub(super) fn call(&mut self, s: &Step) -> String {
        self.numbered = true;
        format!("&Call {{ id: &id(\"{}\"), group: &group, device, format: {} }}", s.id(), form(self.sent(s)))
    }

    pub(crate) fn all_reduce(&mut self, s: &Step) -> Result<(), Error> {
        let (op, (id, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, ReduceOp::Sum) = (&op.operands()[0].value, op.reduce_op()?);
        let order = op.reduce_order().ok_or(moonlet_runtime::Error::NoOrder)?;
        fits(&id, &self.shape_of(x)?, &shape)?;
        self.collective(s, x, |call, x| match order.list() {
            Some(all) => format!("d.net.all_reduce_in({call}, &{}, ReduceOp::Sum, &{x})", if order.is_up() { format!("ReduceOrder::up({})", all.len()) } else { format!("ReduceOrder::of({}).expect(\"not empty\")", summands(all)) }),
            None => format!("d.net.all_reduce({call}, ReduceOp::Sum, &{x})"),
        })
    }

    pub(crate) fn all_gather(&mut self, s: &Step) -> Result<(), Error> {
        let (op, (id, shape)) = (&s.placed.instr.op, self.site(s)?);
        let (x, axis, order) = (&op.operands()[0].value, op.axis("axis")?, op.order().ok_or(moonlet_runtime::Error::NoOrder)?);
        let k = s.placed.instr.out.ty.axes.iter().position(|a| a.name == *axis).ok_or_else(|| moonlet_runtime::Error::NoAxis { axis: axis.clone() })?;
        let mut made = self.shape_of(x)?;
        made[k] = made[k].times(order.len());
        fits(&id, &made, &shape)?;
        self.collective(s, x, |call, x| format!("d.net.all_gather({call}, {k}, &{order:?}, &{x})"))
    }

    /// A standard collective. A device that a stage does not list is alone and keeps its value.
    fn collective(&mut self, s: &Step, x: &ValueName, call: impl Fn(&str, &str) -> String) -> Result<(), Error> {
        let (id, x, y, groups) = (s.id(), format!("v.{}", self.names[x]), &s.placed.instr.out.name, self.groups(s)?);
        let (alone, together) = (groups.iter().any(|g| g.1.len() == 1), groups.iter().any(|g| g.1.len() > 1));
        if !together {
            self.keep(y, &format!("{x}.clone()"));
            return Ok(());
        }
        // arrays of different lengths have different types
        let same = groups.iter().all(|g| g.1.len() == groups[0].1.len());
        self.choose(1, "group", &strings(groups, |g| if same { format!("{g:?}") } else { format!("vec!{g:?}") }));
        let call = format!("{}.map_err(at(\"{id}\"))?", call(&self.call(s), &x));
        self.keep(y, &if alone { format!("if group.len() == 1 {{ {x}.clone() }} else {{ {call} }}") } else { call });
        Ok(())
    }
}

/// The format of a type in the source.
fn form(ty: &Type) -> String {
    format!("Format::standard(\"{}\")", ty.elem)
}

/// The source of a list in `order=`.
fn summands(all: &[Addend]) -> String {
    let one = |a: &Addend| match a {
        Addend::Place(k) => format!("Addend::Place({k})"),
        Addend::Sum(all) => format!("Addend::Sum({})", summands(all)),
    };
    format!("vec![{}]", all.iter().map(one).collect::<Vec<_>>().join(", "))
}
