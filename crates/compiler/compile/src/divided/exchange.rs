//! From `all_gather` to `all_to_all`, for the pass `exchange` and for what [`super::Gathered`] proposes.

use super::{Again, Body, Divided, Gathering, Step};
use crate::plan::Plan;
use crate::plan::table::{DigitId, FunctionId, ValueId};
use moonlet::Name;

/// `None`, and nothing changes, if it has to be gathered. Otherwise the value that the devices exchange, and the one that they have then.
pub(crate) fn exchange(plan: &Plan, body: &mut Body, k: usize) -> Option<(ValueId, ValueId)> {
    let Step::Gather { from, makes, how, asked } = body.steps[k].clone() else { return None };
    // the only reader can be the step that adds padding and takes the piece
    let pad = body.steps.iter().enumerate().find_map(|(n, s)| if let Step::Pad { from, makes: padded } = s { (*from == makes).then_some((n, *padded)) } else { None });
    let read = pad.map_or(makes, |(_, padded)| padded);
    let pieces = body.pieces(plan, read).filter(|_| pad.is_none() || body.readers(makes) == 1)?;
    let had = &body.values[from].shape;
    let (mut now, mut again) = (had.clone(), vec![]);
    for (level, axis) in &how.levels {
        let digits: Vec<DigitId> = had.axis(*axis).iter().flat_map(|x| &x.digits).copied().filter(|d| plan.digits[*d].level == *level).collect();
        let to = now.axes.iter_mut().zip(&pieces).find(|(x, piece)| x.axis != *axis && !how.levels.iter().any(|(_, a)| *a == x.axis) && piece.strip_prefix(&x.digits[..]).is_some_and(|more| more == digits));
        let Some((x, _)) = to else { continue };
        x.digits.extend(&digits);
        again.push(Again { level: *level, from: *axis, to: x.axis });
    }
    if again.is_empty() {
        return None;
    }
    // an axis that is divided cannot be cut further
    if !now.axes.iter().zip(&pieces).all(|(x, piece)| x.digits == *piece || x.digits.is_empty() || how.levels.iter().any(|(_, a)| *a == x.axis)) {
        return None;
    }
    let suffix = |body: &Body| body.values[makes].suffix.as_ref().and_then(|s| Name::new(&s.as_str().replace("whole", "again")));
    let how = Gathering { again: again.clone(), ..how };
    if let Some((n, padded)) = pad {
        let new = body.values[padded].shape.clone();
        let [only] = &again[..] else { return None };
        let others = new.axes.iter().zip(&body.values[makes].shape.axes).any(|(x, y)| x != y && x.axis != only.to);
        if others || n <= k {
            return None;
        }
        // before: gather → makes, pad → padded. After: pad → makes, all_to_all → padded
        let mut whole = body.values[from].shape.clone();
        whole.axes.iter_mut().filter(|x| x.axis == only.to).for_each(|x| x.padded = new.axis(x.axis).and_then(|x| x.padded));
        let name = suffix(body);
        let old = std::mem::replace(&mut body.values[padded].suffix, name);
        body.values[makes].suffix = old;
        body.values[makes].shape = whole;
        body.steps[k] = Step::Pad { from, makes };
        body.steps[n] = Step::Gather { from: makes, makes: padded, how, asked };
        return Some((makes, padded));
    }
    for a in &again {
        let digits = now.axis(a.to).map_or(vec![], |x| x.digits.clone());
        body.values[makes].shape.axes.iter_mut().filter(|x| x.axis == a.to).for_each(|x| x.digits.clone_from(&digits));
    }
    let name = suffix(body);
    body.values[makes].suffix = name;
    body.steps[k] = Step::Gather { from, makes, how, asked };
    Some((from, makes))
}

impl Divided {
    /// Why [`exchange`] leaves the step `k` as it is.
    pub(crate) fn why_gathered(&self, f: FunctionId, k: usize) -> String {
        let (b, plan) = (&self.bodies[f], &self.plan);
        let Step::Gather { makes, how, .. } = &b.steps[k] else { return String::new() };
        if how.levels.len() > 1 {
            return "its pieces come together over several levels".into();
        }
        let copies: Vec<ValueId> = b.steps.iter().filter_map(|s| if let Step::Pad { from, makes: padded } = s { (from == makes).then_some(*padded) } else { None }).chain([*makes]).collect();
        if b.returned.iter().any(|r| copies.contains(&r.value)) {
            return "it is returned".into();
        }
        // the steps that add padding read it, but nothing else does
        if copies.iter().map(|v| b.readers(*v)).sum::<usize>() == copies.len() - 1 {
            return "nothing reads it".into();
        }
        for (n, s) in b.steps.iter().enumerate() {
            // the message is about a line of the placement, so nothing else shows the step
            let step = || {
                let s = self.origin(f, n);
                let named = s.written.iter().find_map(|w| w.0.last()).map(|l| l.name.clone());
                named.or(s.to_string().split_once(" = ").map(|(_, what)| what.to_string())).unwrap_or(s.to_string())
            };
            match s {
                Step::Gather { from, how, .. } if copies.contains(from) => {
                    let axes: Vec<_> = how.levels.iter().map(|(l, a)| format!("`{}` over `{}`", plan.axes[*a].name, plan.levels[*l].name)).collect();
                    return format!("`{}` also needs all of {}", step(), axes.join(" and "));
                }
                Step::Compute { op, reads, .. } => {
                    // the axes that the line divided, and this step reads whole
                    let whole = |a: &moonlet::OperandAxis| a.split.is_empty() && self.divides(k, f, &a.name);
                    let read = reads.iter().zip(op.operands()).filter(|(r, _)| copies.contains(r)).find_map(|(_, o)| o.axes.iter().find(|a| whole(a)));
                    if let Some(a) = read {
                        return format!("`{}` reads all of `{}`", step(), a.name);
                    }
                }
                _ => {}
            }
        }
        "the pieces before and after do not fit together".into()
    }

    /// Whether the line behind the step `k` divides this axis.
    fn divides(&self, k: usize, f: FunctionId, axis: &Name) -> bool {
        let Step::Gather { asked: Some(c), .. } = self.bodies[f].steps[k] else { return false };
        self.plan.changes[c].to.as_ref().is_some_and(|(a, _)| self.plan.axes[*a].name == *axis)
    }
}

impl Body {
    /// Steps, layers and results, each counted as often as it reads the value.
    fn readers(&self, v: ValueId) -> usize {
        let of = |s: &Step| match s {
            Step::Pad { from, .. } | Step::Gather { from, .. } => (*from == v) as usize,
            Step::Compute { reads, .. } => reads.iter().filter(|r| **r == v).count(),
            Step::Repeat(r) => r.first.iter().copied().chain(r.others.iter().map(|a| a.value())).filter(|r| *r == v).count(),
        };
        self.steps.iter().map(of).sum::<usize>() + self.returned.iter().filter(|r| r.value == v).count() + self.sends.iter().filter(|s| s.value == v).count()
    }

    /// What divides each axis where the value is read. `None` if not all read the same, or if not only instructions do.
    fn pieces(&self, plan: &Plan, v: ValueId) -> Option<Vec<Vec<DigitId>>> {
        let digit = |d: &moonlet::Digit| plan.digits.ids().find(|i| plan.names(&[*i])[0] == *d);
        let computes = self.steps.iter().filter_map(|s| if let Step::Compute { op, reads, .. } = s { Some((op, reads)) } else { None });
        let operands = computes.flat_map(|(op, reads)| reads.iter().zip(op.operands()).filter(|(r, _)| **r == v).map(|(_, o)| o));
        let mut all = operands.map(|o| o.axes.iter().map(|a| a.split.iter().map(digit).collect::<Option<Vec<_>>>()).collect::<Option<Vec<_>>>());
        let first = all.next()??;
        let mut count = 1;
        for other in all {
            count += 1;
            if other? != first {
                return None;
            }
        }
        (count == self.readers(v) && first.len() == self.values[v].shape.axes.len()).then_some(first)
    }
}
