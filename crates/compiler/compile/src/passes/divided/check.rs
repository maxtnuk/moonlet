//! Whether the parts of a divided program fit together.

use super::{Argument, Divided, Step};
use crate::error::IrError;
use crate::table::Id;
use moonlet::verify::Expected;
use moonlet::Type;

impl Divided {
    /// Whether every number points to an entry, and all steps follow the rules.
    pub(crate) fn check(&self) -> Result<(), IrError> {
        self.plan.check()?;
        let good = |ok: bool, what: &str| if ok { Ok(()) } else { Err(IrError::Unfit(what.to_string())) };
        good(self.bodies.ids().eq(self.plan.functions.ids()), "the functions differ from those of the plan")?;
        for f in self.bodies.ids() {
            let (b, name) = (&self.bodies[f], &self.plan.functions[f].name);
            for v in b.values.iter() {
                let axes = v.shape.axes.iter().all(|x| self.plan.axes.has(x.axis) && x.digits.iter().all(|d| self.plan.digits.has(*d)));
                good(axes, &format!("{name}: an axis or digit of {}", v.name))?;
                good(v.shape.partial.is_empty(), &format!("{name}: {} stays a partial sum", v.name))?;
                good(v.place.group.is_none_or(|g| self.plan.layers.as_ref().is_some_and(|l| g < l.blocks.len())), &format!("{name}: the devices of {}", v.name))?;
            }
            good(b.values.has(b.returned) && b.gathered.iter().map(|(_, a)| a).chain(&b.trimmed).all(|a| b.values[b.returned].shape.axis(*a).is_some()), &format!("{name}: the returned value"))?;
            let groups = self.plan.layers.as_ref().map_or(0, |l| l.blocks.len());
            for s in &b.sends {
                good(f.index() == 0 && b.values.has(s.value) && s.from != s.to && s.from < groups && s.to < groups, &format!("{name}: what is sent"))?;
            }
            for s in &b.steps {
                match s {
                    Step::Pad { from, makes } => {
                        good(b.values.has(*from) && b.values.has(*makes), &format!("{name}: a value that is padded"))?;
                        let (x, y) = (&b.values[*from].shape, &b.values[*makes].shape);
                        let whole = x.axes.iter().zip(&y.axes).all(|(x, y)| x == y || x.axis == y.axis && x.digits.is_empty() && x.padded.is_none() && y.padded.is_some());
                        good(x.axes.len() == y.axes.len() && whole, &format!("{name}: the padding of {}", b.values[*from].name))?;
                    }
                    Step::Compute { op, reads, makes, .. } => {
                        let all = reads.iter().chain(makes.iter().map(|(v, _)| v)).all(|v| b.values.has(*v));
                        good(all && makes.iter().flat_map(|(_, p)| p).all(|d| self.plan.digits.has(*d)), &format!("{name}: a value or digit of {op}"))?;
                        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&b.values[*v].shape)).collect();
                        let done = moonlet::verify::transfer(op, &types.iter().collect::<Vec<_>>());
                        if let Some(r) = done.broken.first() {
                            return Err(IrError::Unfit(format!("{name}: {op}: {}", r.detail)));
                        }
                        if let Some(Expected::Regrouped { state, read, made }) = done.expected {
                            state.regrouped(&read, &made, &|d| self.plan.count(d)).map_err(|e| IrError::Unfit(format!("{name}: {op}: {e}")))?;
                        }
                    }
                    Step::Repeat { function, axis, first, others, uses, makes, .. } => {
                        good(uses.iter().all(|k| *k <= others.len()), &format!("{name}: what a layer reads"))?;
                        let args = others.iter().map(|a| match a {
                            Argument::Shared(v) | Argument::Entry(v) => *v,
                        });
                        good([*first, *makes].into_iter().chain(args).all(|v| b.values.has(v)), &format!("{name}: a value of a repeat"))?;
                        good(self.bodies.has(*function) && self.plan.axes.has(*axis), &format!("{name}: what a repeat calls"))?;
                    }
                }
            }
        }
        Ok(())
    }
}
