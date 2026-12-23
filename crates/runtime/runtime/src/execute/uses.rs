//! When values are used for the last time.

use moonlet::ops::Kind;
use moonlet::{Body, Carry, Instr, ValueName};
use moonlet_split::DeviceProgram;
use std::collections::{HashMap, HashSet};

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

/// When the values of a round are read for the last time.
pub(crate) struct Uses<'a> {
    /// The values that belong to the round, which are those that the lines make and those that the loop carries: the number of the last line that uses
    /// each, or the number of lines if it is yielded.
    pub own: HashMap<&'a ValueName, usize>,
    /// The values from outside that the lines read. Every round needs them.
    pub outside: HashSet<&'a ValueName>,
}

impl<'a> Uses<'a> {
    pub fn of(body: &'a Body, carry: &'a [Carry]) -> Uses<'a> {
        let mut own: HashMap<_, _> = carry.iter().map(|c| (&c.name, 0)).collect();
        own.extend(body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (&o.name, k))));
        let mut outside = HashSet::new();
        let reads = body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.reads().into_iter().map(move |v| (v, k)));
        for (v, k) in reads.chain(body.yields.iter().map(|v| (v, body.lines.len()))) {
            match own.get_mut(v) {
                Some(last) => *last = k.max(*last),
                None => drop(outside.insert(v)),
            }
        }
        Uses { own, outside }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = moonlet_split::split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet")).unwrap();
        let p = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        let mut last: Vec<_> = last_uses(&p).into_iter().map(|(v, k)| (v.to_string(), k)).collect();
        last.sort();
        let want = [("W", 2), ("x", 2), ("y", 4), ("y.p", 3)];
        assert_eq!(last, want.map(|(v, k)| (v.to_string(), k)));
    }
}
