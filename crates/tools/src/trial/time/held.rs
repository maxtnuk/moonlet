//! How many bytes the values of a program need at once.

use crate::error::Error;
use moonlet::{Instr, Value};
use moonlet::ops::Kind;
use moonlet_runtime::{last_uses, last_uses_inside};
use moonlet_split::{carried, DeviceProgram, Machine};
use std::collections::HashMap;

/// The most bytes of values that a device holds at once, and the line at which it does. Counted from the shapes: buffers for
/// messages and copies inside an instruction are not in it.
pub fn held(p: &DeviceProgram, device: usize) -> Result<(usize, String), Error> {
    let last = last_uses(p);
    let mut now = HashMap::new();
    let mut most = (0, String::new());
    for (k, s) in p.steps.iter().enumerate() {
        for out in s.placed.instr.outs() {
            if s.section != p.section || !p.machine.holds(&out.ty.owner, p.local(device)?)? {
                continue;
            }
            now.insert(&out.name, p.machine.local_shape(&out.ty)?.iter().product::<usize>() * 8);
        }
        let bytes = now.values().sum();
        if bytes > most.0 {
            most = (bytes, s.id().to_string());
        }
        let inside = held_inside(&s.placed.instr, &p.machine)?;
        if bytes + inside.0 > most.0 {
            most = (bytes + inside.0, inside.1);
        }
        now.retain(|v, _| last[v] > k);
    }
    Ok(most)
}

/// The most bytes that the values of one round of a loop have at once, and the line inside of it at which they do. They are the same in every round.
fn held_inside(i: &Instr, machine: &Machine) -> Result<(usize, String), Error> {
    let mut most = (0, String::new());
    let (Kind::Loop { rounds, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return Ok(most) };
    let (last, machine, carried) = (last_uses_inside(i), machine.in_round(&rounds.name, rounds.count, 0), carried(i));
    let bytes = |v: &Value| Ok::<_, Error>(machine.local_shape(&v.ty)?.iter().product::<usize>() * 8);
    let mut now = carried.iter().map(|v| Ok((&v.name, bytes(v)?))).collect::<Result<HashMap<_, _>, Error>>()?;
    for (k, p) in body.lines.iter().enumerate() {
        for out in p.instr.outs() {
            now.insert(&out.name, bytes(out)?);
        }
        let inner = held_inside(&p.instr, &machine)?;
        let sum = now.values().sum::<usize>() + inner.0;
        if sum > most.0 {
            most = (sum, if inner.0 > 0 { inner.1 } else { format!("{}:{}", p.binary, p.instr.id) });
        }
        now.retain(|v, _| last[v] > k);
    }
    Ok(most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_results_of_a_line_take_memory() {
        let files = moonlet_split::split(include_str!("../../../../../examples/sort-top-k/systems/top-k-split-tok.system.moonlet")).unwrap();
        let program = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        // the gathered values and the numbers, 8 × 2 each, and this device's 2 × 2 numbers
        assert_eq!(held(&program, 0).unwrap(), ((16 + 16 + 4) * 8, "nvswitch:ag2".to_string()));
    }
}
