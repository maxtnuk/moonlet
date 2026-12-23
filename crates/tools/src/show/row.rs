//! What one line of a device program is on one device: its real shapes, bytes and partners.

use crate::error::Error;
use moonlet::memory::Piece;
use moonlet::{Axis, Digit, Name, Size, Type, Value};
use moonlet::ops::Kind;
use moonlet_split::{DeviceProgram, Machine, PlanLine, Step, Values};

/// A device of the run and its program.
pub struct Device<'a> {
    pub plan: &'a PlanLine,
    pub program: &'a DeviceProgram,
    /// Its number within a program with a name.
    pub local: usize,
    values: Values<'a>,
}

/// A line on one device.
pub struct Row<'a> {
    pub step: &'a Step,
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
    /// Pieces of a value that are read instead of all that the device has: `h:16(64) of x`.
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
        matches!(self.step.placed.instr.op.kind(), Kind::Send { .. } | Kind::Move { .. })
    }
}

impl<'a> Device<'a> {
    pub fn new(plan: &'a PlanLine, program: &'a DeviceProgram) -> Result<Device<'a>, Error> {
        Ok(Device { local: program.local(plan.device)?, plan, program, values: program.values() })
    }

    pub fn row(&self, step: &'a Step) -> Result<Row<'a>, Error> {
        let (i, m) = (&step.placed.instr, &self.program.machine);
        let reads: Vec<&Value> = step.reads().into_iter().filter_map(|v| self.values.get(v)).collect();
        // the sender of a `move` has a line of another program, whose owners are devices of that one
        let makes = step.section == self.program.section && m.holds(&i.out.ty.owner, self.local)?;
        let values = if makes { i.outs().collect() } else { reads.clone() };
        let values = values.into_iter().map(|v| Ok(Part { value: v, shape: shape(m, &v.ty)?, bytes: bytes(m, &v.ty)? })).collect::<Result<Vec<_>, Error>>()?;
        let group = self.program.members_with(step, self.plan.device, &self.values)?;
        let gives = if group.is_some() { reads.iter().map(|v| bytes(m, &v.ty)).sum::<Result<_, _>>()? } else { 0 };
        let gets = if group.is_some() && makes { values.iter().map(|v| v.bytes).sum() } else { 0 };
        let mut cuts = vec![];
        for (x, v) in i.op.written_axes().iter().filter_map(|x| Some((x, self.values.get(&x.value)?))) {
            let each = x.axes.iter().filter_map(|r| Some((v.ty.axes.iter().find(|a| a.name == r.name && a.split != r.split)?, &r.split)));
            let each = each.map(|(a, split)| Ok(axis(a, cells(m, &v.ty, a, split)?))).collect::<Result<Vec<_>, Error>>()?;
            if !each.is_empty() {
                cuts.push(format!("{} of {}", each.join(" "), v.name));
            }
        }
        Ok(Row { step, op: if step.receives && !matches!(i.op.kind(), Kind::Move { .. }) { "recv" } else { i.op.mnemonic() }, values, makes, gives, gets, group, cuts })
    }

    /// Which cells the device has along the axes that are split: `ffn 4..7 of 16`.
    pub fn cells(&self) -> Result<Vec<String>, Error> {
        let m = &self.program.machine;
        let mut all: Vec<String> = vec![];
        for s in &self.program.steps {
            let row = self.row(s)?;
            for v in row.values.iter().filter(|_| row.makes) {
                for a in v.value.ty.axes.iter().filter(|a| !a.split.is_empty()) {
                    let (n, k) = (cells(m, &v.value.ty, a, &a.split)?, m.piece(&a.split, self.local)? as u64);
                    let text = match a.size.bound() {
                        None => format!("{} {}..{} of {}", a.name, k * n, k * n + n - 1, whole(a.size)),
                        Some(_) => format!("{} piece {k} of {}", a.name, m.pieces(&a.split)?),
                    };
                    if !all.contains(&text) {
                        all.push(text);
                    }
                }
            }
        }
        Ok(all)
    }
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

/// The size as the IR writes it, without the value of the padding.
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

    #[test_case("6", "6→8", "6▹8{0}/chip" => ("a:2(6▹8)".to_string(), 8, vec!["a 2..3 of 6▹8".to_string()]); "a known size")]
    #[test_case("..10", "..10→×4", "..10▹×4{0}/chip" => ("a:..3(..10▹×4)".to_string(), 12, vec!["a piece 1 of 4".to_string()]); "an upper bound")]
    fn a_piece_with_padding(from: &str, how: &str, to: &str) -> (String, u64, Vec<String>) {
        last(&format!("  chip:ld1: load r ← ext → r : {{a:{from}}} f32 ^\n  chip:pd1: pad r axis=a {how} value=0 → x : {{a:{to}}} f32  after(chip:ld1)\n"))
    }
}
