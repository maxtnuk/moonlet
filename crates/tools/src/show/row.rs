//! What one line of a device program is on one device: its real shapes, bytes and partners.

use crate::error::Error;
use std::collections::BTreeSet;
use moonlet::memory::Piece;
use moonlet::{Axis, Body, Digit, Name, Placed, Rounds, Size, Type, Value, ValueName};
use moonlet::ops::Kind;
use moonlet_split::{carried, DeviceProgram, Machine, PlanLine, Step, Values};

/// The rounds and the lines of a loop, or `None` for another line.
pub fn rounds(p: &Placed) -> Option<(&Rounds, &Body)> {
    if let Kind::Loop { rounds, .. } = p.instr.op.kind() { Some((rounds, p.instr.bodies.first()?)) } else { None }
}

/// A device of the run and its program.
pub struct Device<'a> {
    pub plan: &'a PlanLine,
    pub program: &'a DeviceProgram,
    /// Its number within a program with a name.
    pub local: usize,
    values: Values<'a>,
}

/// The lines of one round of a loop, on a device.
pub struct Inside<'r, 'a> {
    /// In the first round.
    pub machine: &'r Machine,
    pub values: &'r Values<'a>,
}

/// A line on one device.
pub struct Row<'a> {
    pub placed: &'a Placed,
    /// The instruction, or `recv` for the receiving side of a `send`.
    pub op: &'a str,
    /// What the device has of each result. The sender of a message has none, so for that it is what it sends.
    pub values: Vec<Part<'a>>,
    /// Whether this device makes them.
    pub makes: bool,
    /// The bytes that this device puts into a communication, and those that it has afterwards.
    pub gives: u64,
    pub gets: u64,
    /// All devices that take part in a communication. For a message, first the one that sends.
    pub group: Option<Vec<usize>>,
    /// Pieces of a value that are read instead of all that the device has: `h:16(64) of x`, or `tok:64(256) of x, another piece in every
    /// round of i`.
    pub cuts: Vec<String>,
}

/// What a device has of a value.
pub struct Part<'a> {
    pub value: &'a Value,
    /// `tok:8 hidden:4(16)`
    pub shape: String,
    pub bytes: u64,
}

impl Row<'_> {
    /// Whether one of the devices sends to the others, and nobody else.
    pub fn message(&self) -> bool {
        matches!(self.placed.instr.op.kind(), Kind::Send { .. } | Kind::Move { .. })
    }

    /// The `order=` of a sum, if it is not the usual one from left to right and there are enough devices for another one.
    pub fn order(&self) -> Option<String> {
        let order = self.placed.instr.op.reduce_order()?;
        (self.group.as_ref()?.len() > 2 && !order.is_up()).then(|| format!("order={order}"))
    }
}

impl<'a> Device<'a> {
    pub fn new(plan: &'a PlanLine, program: &'a DeviceProgram) -> Result<Device<'a>, Error> {
        Ok(Device { local: program.local(plan.device)?, plan, program, values: program.values() })
    }

    pub fn row(&self, step: &'a Step) -> Result<Row<'a>, Error> {
        let (i, m) = (&step.placed.instr, &self.program.machine);
        // the sender of a `move` has a line of another program, whose owners are devices of that one
        let makes = step.section == self.program.section && m.holds(&i.out.ty.owner, self.local)?;
        let group = self.program.members_with(step, self.plan.device, &self.values)?;
        let row = row(&step.placed, &step.reads(), makes, group, &Inside { machine: m, values: &self.values })?;
        Ok(Row { op: if step.receives && !matches!(i.op.kind(), Kind::Move { .. }) { "recv" } else { row.op }, ..row })
    }

    /// Does something with the lines of one round of the loop `p`, if it is one. `around` is what is around it: `None` for the program.
    pub fn round<T>(&self, p: &Placed, around: Option<&Inside>, then: impl FnOnce(&Inside) -> T) -> Option<T> {
        let (rounds, _) = rounds(p)?;
        let (machine, values) = around.map_or((&self.program.machine, &self.values), |a| (a.machine, a.values));
        let (machine, carried) = (machine.in_round(&rounds.name, rounds.count, 0), carried(&p.instr));
        Some(then(&Inside { machine: &machine, values: &values.inside(&p.instr, &carried) }))
    }

    /// A line of a round. All devices of the loop do it (LP5).
    pub fn inner<'b>(&self, p: &'b Placed, round: &Inside<'_, 'b>) -> Result<Row<'b>, Error> {
        let group = self.program.group_with(&p.instr, self.plan.device, round.values)?;
        row(p, &p.instr.reads(), true, group, round)
    }

    /// Every line that the device does, also those of rounds, and how often.
    pub fn every(&self, mut then: impl FnMut(&Row, usize)) -> Result<(), Error> {
        for s in &self.program.steps {
            then(&self.row(s)?, 1);
            self.within(&s.placed, None, 1, &mut then)?;
        }
        Ok(())
    }

    fn within(&self, p: &Placed, around: Option<&Inside>, times: usize, then: &mut dyn FnMut(&Row, usize)) -> Result<(), Error> {
        let Some((rounds, body)) = rounds(p) else { return Ok(()) };
        let times = times.saturating_mul(rounds.count);
        self.round(p, around, |inside| {
            body.lines.iter().try_for_each(|l| {
                then(&self.inner(l, inside)?, times);
                self.within(l, Some(inside), times, then)
            })
        }).unwrap_or(Ok(()))
    }

    /// Which cells the device has along the axes that are split: `ffn 4..7 of 16`. Not those of a round, which are other ones in the next.
    pub fn cells(&self) -> Result<Vec<String>, Error> {
        let m = &self.program.machine;
        let mut all: Vec<Axis> = vec![];
        self.every(|row, _| {
            let axes = row.values.iter().filter(|_| row.makes).flat_map(|v| &v.value.ty.axes);
            for a in axes.filter(|a| !a.split.is_empty() && a.split.iter().all(|d| m.pieces(std::slice::from_ref(d)).is_ok())) {
                if !all.contains(a) {
                    all.push(a.clone());
                }
            }
        })?;
        let text = |a: Axis| {
            let k = m.piece(&a.split, self.local)? as u64;
            let Some(most) = a.size.most().filter(|_| a.size.bound().is_none()) else { return Ok(format!("{} piece {k} of {}", a.name, m.pieces(&a.split)?)) };
            let n = most.div_ceil(m.pieces(&a.split)?) as u64;
            Ok(format!("{} {}..{} of {}", a.name, k * n, k * n + n - 1, whole(a.size)))
        };
        let mut texts = all.into_iter().map(text).collect::<Result<Vec<String>, Error>>()?;
        let mut seen = BTreeSet::new();
        texts.retain(|t| seen.insert(t.clone()));
        Ok(texts)
    }
}

/// `makes` says whether the device makes the results, and `group` with whom it communicates.
fn row<'b>(p: &'b Placed, reads: &[&ValueName], makes: bool, group: Option<Vec<usize>>, here: &Inside<'_, 'b>) -> Result<Row<'b>, Error> {
    let (i, m) = (&p.instr, here.machine);
    let reads: Vec<&'b Value> = reads.iter().filter_map(|v| here.values.get(v)).collect();
    let values = if makes { i.outs().collect() } else { reads.clone() };
    let values = values.into_iter().map(|v| Ok(Part { value: v, shape: shape(m, &v.ty)?, bytes: bytes(m, &v.ty)? })).collect::<Result<Vec<_>, Error>>()?;
    let gives = if group.is_some() { reads.iter().map(|v| bytes(m, &v.ty)).sum::<Result<_, _>>()? } else { 0 };
    let gets = if group.is_some() && makes { values.iter().map(|v| v.bytes).sum() } else { 0 };
    let mut cuts = vec![];
    for (x, v) in i.op.written_axes().iter().filter_map(|x| Some((x, here.values.get(&x.value)?))) {
        let each: Vec<(&Axis, &[Digit])> = x.axes.iter().filter_map(|r| Some((v.ty.axes.iter().find(|a| a.name == r.name && a.split != r.split)?, &r.split[..]))).collect();
        let text = each.iter().map(|(a, split)| Ok(axis(a, cells(m, &v.ty, a, split)?))).collect::<Result<Vec<_>, Error>>()?;
        // a piece of a round is not one of a device
        let new: BTreeSet<&Name> = each.iter().flat_map(|(a, split)| split.iter().filter(|d| !a.split.contains(d) && m.round(d).is_some())).map(|d| &d.level).collect();
        let rounds = if new.is_empty() { String::new() } else { format!(", another piece in every round of {}", new.into_iter().map(Name::to_string).collect::<Vec<_>>().join(" and ")) };
        if !text.is_empty() {
            cuts.push(format!("{} of {}{rounds}", text.join(" "), v.name));
        }
    }
    Ok(Row { placed: p, op: i.op.mnemonic(), values, makes, gives, gets, group, cuts })
}

/// The cells of one device along an axis that is split like this. Of an upper bound, the most that there can be.
fn cells(m: &Machine, ty: &Type, a: &Axis, split: &[Digit]) -> Result<u64, Error> {
    let most = a.size.most().ok_or_else(|| Error::NoSize { ty: ty.clone().into() })?;
    Ok(most.div_ceil(m.pieces(split)?) as u64)
}

fn all_cells<'a>(m: &Machine, ty: &'a Type) -> Result<Vec<(&'a Axis, u64)>, Error> {
    ty.axes.iter().map(|a| Ok((a, cells(m, ty, a, &a.split)?))).collect()
}

fn shape(m: &Machine, ty: &Type) -> Result<String, Error> {
    Ok(all_cells(m, ty)?.into_iter().map(|(a, n)| axis(a, n)).collect::<Vec<_>>().join(" "))
}

fn bytes(m: &Machine, ty: &Type) -> Result<u64, Error> {
    let axes: Vec<(&Name, u64)> = all_cells(m, ty)?.into_iter().map(|(a, n)| (&a.name, n)).collect();
    Ok(Piece { axes, elem: &ty.elem }.bytes())
}

/// `ffn:4(16)`, or `tok:8` if the device has all of it.
fn axis(a: &Axis, here: u64) -> String {
    let (dots, whole) = (if a.size.bound().is_some() { ".." } else { "" }, whole(a.size));
    let here = format!("{dots}{here}");
    if here == whole { format!("{}:{here}", a.name) } else { format!("{}:{here}({whole})", a.name) }
}

/// The size as the IR writes it.
fn whole(s: Size) -> String {
    match s {
        Size::Unknown => "?".to_string(),
        Size::Exact(n) => n.to_string(),
        Size::Padded { actual, to, .. } => format!("{actual}▹{to}"),
        Size::UpTo(n) => format!("..{n}"),
        Size::PaddedUpTo { max, parts, .. } => format!("..{max}▹×{parts}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet_split::{split, RunPlan};
    use test_case::test_case;

    /// What the last line makes on device 1 of 4, and which cells it has.
    fn last(lines: &str) -> (String, u64, Vec<String>) {
        let files = split(&format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n\nprogram\n{lines}  return x\n")).unwrap();
        let (plan, program) = (RunPlan::parse("plan", &files["run.plan"]).unwrap(), DeviceProgram::parse("p", &files["p0.prog"]).unwrap());
        let d = Device::new(&plan.devices[1], &program).unwrap();
        let row = d.row(program.steps.last().unwrap()).unwrap();
        (row.values[0].shape.clone(), row.values[0].bytes, d.cells().unwrap())
    }

    #[test_case("{a:8, b:2} f32 ^" => ("a:8 b:2".to_string(), 64, vec![]); "whole")]
    #[test_case("{a:8/chip, b:2} bf16" => ("a:2(8) b:2".to_string(), 8, vec!["a 2..3 of 8".to_string()]); "split")]
    #[test_case("{a:..10} f32 ^" => ("a:..10".to_string(), 40, vec![]); "an upper bound")]
    fn what_a_device_loads(ty: &str) -> (String, u64, Vec<String>) {
        last(&format!("  chip:ld1: load x ← ext → x : {ty}\n"))
    }

    #[test_case("6", "6→8", "6▹8/chip" => ("a:2(6▹8)".to_string(), 8, vec!["a 2..3 of 6▹8".to_string()]); "a known size")]
    #[test_case("..10", "..10→×4", "..10▹×4/chip" => ("a:..3(..10▹×4)".to_string(), 12, vec!["a piece 1 of 4".to_string()]); "an upper bound")]
    fn a_piece_with_padding(from: &str, how: &str, to: &str) -> (String, u64, Vec<String>) {
        last(&format!("  chip:ld1: load r ← ext → r : {{a:{from}}} f32 ^\n  chip:pd1: pad r axis=a {how} → x : {{a:{to}}} f32  after(chip:ld1)\n"))
    }
}
