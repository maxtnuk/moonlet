//! When the values of a loop are used for the last time.

use moonlet::ops::Kind;
use moonlet::{Instr, ValueName};
use std::collections::HashMap;

/// Like [`DeviceProgram::last_uses`](moonlet_split::DeviceProgram::last_uses), for the values that belong to one round of the loop `i`: those that
/// its lines make and those that it carries. For each, the number of the last line inside of it that uses it, and the number of lines for a yielded
/// value.
pub fn last_uses_inside(i: &Instr) -> HashMap<&ValueName, usize> {
    let (Kind::Loop { carry, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return HashMap::new() };
    let mut own: HashMap<_, _> = carry.iter().map(|c| (&c.name, 0)).collect();
    own.extend(body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.outs().map(move |o| (&o.name, k))));
    let reads = body.lines.iter().enumerate().flat_map(|(k, p)| p.instr.reads().into_iter().map(move |v| (v, k)));
    for (v, k) in reads.chain(body.yields.iter().map(|v| (v, body.lines.len()))) {
        if let Some(last) = own.get_mut(v) {
            *last = k.max(*last);
        }
    }
    own
}
