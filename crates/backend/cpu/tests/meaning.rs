//! What the verifier accepts has a meaning: if every device computes its piece of a line, the pieces together are what the line
//! makes of the undivided values. Random lines, one instruction each, with the splits, partial sums, owners and padding of every
//! operand drawn by itself. `check_rules` splits an axis in all operands at once, so it does not see lines whose operands disagree.
//!
//! Not drawn: loops and digits of rounds, stages of `all_reduce`, sizes that are not known, several results.

use moonlet::dtype::Precision;
use moonlet::ops::Kind;
use moonlet::verify::{Expected, State, Stored};
use moonlet::{Axis, Coord, Digit, Instr, Op, Placement, System, Type};
use moonlet_cpu::Cpu;
use moonlet_runtime::{block, whole_shape, Backend, Compute, Tensor};
use moonlet_split::{DeviceProgram, Machine};
use std::collections::BTreeMap;
use test_case::test_case;

/// How many lines are drawn for every instruction. Most are refused.
const LINES: usize = 1500;

const VALUES: [&str; 3] = ["x", "y", "w"];

/// What comes out of a line that the verifier accepts.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Found {
    Right,
    /// The backend does not compute it, for this reason.
    Refused(String),
    Wrong(String),
}

struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as usize % n
    }

    /// True in one of `n` cases.
    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn of<'a, T: ?Sized>(&mut self, all: &[&'a T]) -> &'a T {
        all[self.below(all.len())]
    }
}

struct Place {
    topology: &'static str,
    /// The levels as a device program names them.
    levels: &'static str,
    split: &'static str,
    digits: &'static [&'static str],
}

const PLACES: [Place; 2] = [
    Place {
        topology: "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n  memory dram of chip  dram size=1GiB\n  memory l1 of chip  scratchpad size=1MiB  from dram bw=64\n",
        levels: "levels node × 2, chip × 2\n",
        split: "",
        digits: &["chip", "node"],
    },
    Place {
        topology: "topology\n  level chip device\n  level node = chip × 6  nvswitch bw=900\n  memory dram of chip  dram size=1GiB\n  memory l1 of chip  scratchpad size=1MiB  from dram bw=64\n",
        levels: "levels chip × 6\n",
        split: "  split chip = chip.a:3 × chip.b:2\n",
        digits: &["chip.b", "chip.a", "chip"],
    },
];

/// An axis of an operand.
#[derive(Debug, Clone)]
struct Drawn {
    name: &'static str,
    size: usize,
    split: Vec<&'static str>,
    padded: Option<usize>,
}

fn overlap(a: &str, b: &str) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

fn count(digit: &str, place: &Place) -> usize {
    match digit {
        "chip.a" => 3,
        "chip" if !place.split.is_empty() => 6,
        _ => 2,
    }
}

/// `chip` or `(node·chip)`, after a slash, or nothing.
fn cut(split: &[&str]) -> String {
    match split {
        [] => String::new(),
        [one] => format!("/{one}"),
        all => format!("/({})", all.join("·")),
    }
}

impl Drawn {
    fn new(d: &mut Draw, place: &Place, name: &'static str, free: &mut Vec<&'static str>) -> Drawn {
        let mut a = Drawn { name, size: [2, 3, 4, 6][d.below(4)], split: vec![], padded: None };
        a.divide(d, place, free);
        a
    }

    /// Divides the axis over digits that are free, with the padding that this needs, or not at all.
    fn divide(&mut self, d: &mut Draw, place: &Place, free: &mut Vec<&'static str>) {
        self.split.clear();
        while !free.is_empty() && self.split.len() < 2 && d.one_in(2) {
            let digit = free[d.below(free.len())];
            free.retain(|f| !overlap(f, digit));
            self.split.push(digit);
        }
        let pieces: usize = self.split.iter().map(|s| count(s, place)).product();
        // an axis that is whole can have the padding for a line that cuts it
        let pieces = if pieces == 1 && d.one_in(6) { 2 } else { pieces };
        self.padded = (!self.size.is_multiple_of(pieces)).then(|| self.size.next_multiple_of(pieces));
    }

    fn text(&self) -> String {
        let padded = self.padded.map(|to| format!("▹{to}")).unwrap_or_default();
        format!("{}:{}{padded}{}", self.name, self.size, cut(&self.split))
    }
}

/// An instruction without its result. `inputs` are the types of what it reads.
struct Line {
    op: String,
    inputs: Vec<String>,
}

fn line(d: &mut Draw, place: &Place, name: &str) -> Line {
    let mut free = place.digits.to_vec();
    let mut usual: BTreeMap<&str, Drawn> = BTreeMap::new();
    let mut names = ["a", "b", "k"];
    names.swap(0, d.below(3));
    for n in names.into_iter().chain(["v"]) {
        usual.insert(n, Drawn::new(d, place, n, &mut free));
    }
    // each operand has some of the axes, mostly as the others have them
    let operand = |d: &mut Draw, of: &[&'static str]| -> Vec<Drawn> {
        let mut all: Vec<Drawn> = vec![];
        for n in of {
            let mut a = usual[n].clone();
            if d.one_in(8) {
                a.size = [2, 3, 4, 6][d.below(4)];
            }
            if d.one_in(3) || a.size != usual[n].size {
                let mut free = place.digits.to_vec();
                free.retain(|f| !all.iter().flat_map(|a| &a.split).any(|s| overlap(f, s)));
                a.divide(d, place, &mut free);
            }
            all.push(a);
        }
        if d.one_in(3) {
            all.reverse();
        }
        all
    };
    let some = |d: &mut Draw, of: &[&'static str], least: usize| -> Vec<&'static str> {
        let mut left = of.to_vec();
        while left.len() > least && d.one_in(2) {
            left.remove(d.below(left.len()));
        }
        left
    };
    let all = ["a", "b", "k"];
    let x = match name {
        "lookup" | "update" => {
            let mut of = some(d, &["a", "b"], 0);
            of.insert(0, "v");
            operand(d, &of)
        }
        _ => {
            let of = some(d, &all, 1);
            operand(d, &of)
        }
    };
    let mut inputs = vec![x];
    match name {
        "matmul" | "mul" | "add" | "sub" | "maximum" | "minimum" => {
            let of = some(d, &all, 0);
            inputs.push(operand(d, &of));
        }
        "lookup" | "update" => {
            let mut of = some(d, &all, 0);
            if d.one_in(8) {
                of.push("v");
            }
            inputs.push(operand(d, &of));
            if name == "update" {
                let rest = inputs[0].iter().map(|a| a.name).filter(|n| *n != "v" && !of.contains(n)).collect::<Vec<_>>();
                of.extend(rest);
                inputs.push(operand(d, &of));
            }
        }
        _ => {}
    }
    let axis = inputs[0][d.below(inputs[0].len())].clone();
    if name == "rmsnorm_apply" {
        let mut s: Vec<Drawn> = inputs[0].iter().filter(|a| a.name != axis.name).cloned().collect();
        if !s.is_empty() && d.one_in(3) {
            let k = d.below(s.len());
            s[k].divide(d, place, &mut place.digits.to_vec());
        }
        inputs.push(s);
    }
    if name == "join" {
        for _ in 0..1 + d.below(2) {
            // the other axes are mostly the same
            let mut y = if d.one_in(6) { operand(d, &all) } else { inputs[0].clone() };
            for a in y.iter_mut().filter(|a| a.name == axis.name) {
                *a = Drawn { name: d.of(&["v", axis.name]), size: 1 + d.below(3), split: vec![], padded: if d.one_in(8) { Some(4) } else { None } };
            }
            if d.one_in(3) {
                y.reverse();
            }
            inputs.push(y);
        }
    }
    let one = axis.name;
    let rest = match name {
        "matmul" => {
            let both: Vec<&str> = inputs[0].iter().map(|a| a.name).filter(|n| inputs[1].iter().any(|b| b.name == *n)).collect();
            let n = 1 + d.below(both.len().max(1));
            format!(" contract={}", if both.is_empty() { one.to_string() } else { both[..n].join(",") })
        }
        "scale" | "offset" | "clamp_min" | "clamp_max" => " by=-0.25".to_string(),
        "softmax" | "amax" | "sum" | "sumsq" => format!(" over={one}"),
        "rmsnorm" | "rmsnorm_apply" => format!(" over={one} eps=0.25"),
        "rotate_half" | "trim" => format!(" axis={one}"),
        "lookup" | "update" => " axis=v".to_string(),
        "select" => format!(" axis={one} index={}", d.below(axis.size)),
        "cut" => format!(" {one}→{}:{} from={}", d.of(&["z", "z", "z", "a"]), 1 + d.below(axis.size), d.below(3)),
        "join" => {
            let of = inputs.iter().map(|x| x.iter().map(|a| a.name).find(|n| [one, "v"].contains(n)).unwrap_or(one)).collect::<Vec<_>>();
            format!(" {}→{}", of.join(","), d.of(&["z", "z", "z", "a"]))
        }
        "rename" => format!(" {one}→{}", d.of(&["z", "z", "z", "a"])),
        "unflatten" => {
            let first = [1, 2, 3][d.below(3)];
            format!(" {one}→p:{first},q:{}", axis.size.div_ceil(first))
        }
        "flatten" => format!(" {}→{}", inputs[0].iter().map(|a| a.name).collect::<Vec<_>>().join(","), d.of(&["z", "z", "z", "a"])),
        "pad" => format!(" axis={one} {}→{}", axis.size, axis.size.next_multiple_of([2, 4, 3, 6][d.below(4)])),
        "all_reduce" | "switch_reduce" => format!(" group={} op=sum order=any", d.of(&["chip", "chip", "node"])),
        "all_gather" => {
            let level = d.of(&["chip", "chip", "node"]);
            let gathered: Vec<&str> = axis.split.iter().filter(|s| s.starts_with(level)).copied().collect();
            let mut numbers: Vec<String> = (0..gathered.iter().map(|s| count(s, place)).product()).map(|k: usize| k.to_string()).collect();
            if d.one_in(4) {
                numbers.reverse(); // which the verifier should find
            }
            // by the place in the type, and the devices are numbered by the split line
            let order = if gathered == ["chip.b", "chip.a"] { "0 2 4 1 3 5".to_string() } else { numbers.join(" ") };
            format!(" group={level} axis={one} order=[{order}]")
        }
        "send" => {
            let from = d.below(2);
            format!(" group={} from={from} to={}", d.of(&place.digits[..2]), 1 - from)
        }
        _ => String::new(),
    };
    let bare = matches!(name, "pad" | "trim" | "all_reduce" | "switch_reduce" | "all_gather" | "send");
    let mut reads = vec![];
    for (k, axes) in inputs.iter().enumerate() {
        let value = VALUES[k];
        let mut free = place.digits.to_vec();
        free.retain(|f| !axes.iter().flat_map(|a| &a.split).any(|s| overlap(f, s)));
        let axes = axes.iter().map(|a| {
            // a device can cut its share out of an axis that is whole
            let mut a = a.clone();
            if a.split.is_empty() && !free.is_empty() && d.one_in(4) {
                let digit = free[d.below(free.len())];
                free.retain(|f| !overlap(f, digit));
                a.split.push(digit);
            }
            format!("{}{}", a.name, cut(&a.split))
        });
        let axes = axes.collect::<Vec<_>>().join(", ");
        reads.push(if bare { value.to_string() } else { format!("{value}[{axes}]") });
    }
    let types = inputs.iter().enumerate().map(|(k, axes)| {
        let mut ty = format!("{{{}}} {}", axes.iter().map(Drawn::text).collect::<Vec<_>>().join(", "), if ["lookup", "update"].contains(&name) && k == 1 { "i32" } else { "f64" });
        let mut owned = String::new();
        let mut taken: Vec<&str> = axes.iter().flat_map(|a| a.split.iter().copied()).collect();
        for digit in place.digits {
            if taken.iter().any(|t| overlap(t, digit)) {
                continue;
            }
            let more = if matches!(name, "all_reduce" | "switch_reduce" | "add" | "sub" | "scale" | "mul" | "matmul" | "sum" | "copy") { 3 } else { 10 };
            if d.one_in(more) {
                ty += &format!(" +{digit}");
                taken.push(digit);
            } else if d.one_in(if name == "send" { 2 } else { 10 }) {
                owned += &format!(" @{digit}:{}", d.below(2));
                taken.push(digit);
            }
        }
        ty + &owned
    });
    Line { op: format!("{name} {}{rest}", reads.join(", ")), inputs: types.collect() }
}

/// `None` if the rules do not allow the line.
fn result(d: &mut Draw, place: &Place, op: &Op, inputs: &[&Type], machine: &Machine) -> Option<Type> {
    let t = op.infer_result(inputs);
    if !t.broken.is_empty() {
        return None;
    }
    let mut s: State = match (op.kind(), t.expected) {
        (Kind::Send { hops, .. }, _) => {
            let mut s = State::of(inputs[0]);
            s.owner = hops.iter().map(|h| Coord { digit: h.digit.clone(), index: h.to }).collect();
            s.owner.extend(inputs[0].owner.iter().filter(|c| hops.iter().all(|h| h.digit != c.digit)).cloned());
            s
        }
        (_, Some(Expected::Exact(s) | Expected::Stage { last: s, .. })) => s,
        (_, Some(Expected::Pad { mut state, may_split })) => {
            for a in state.axes.iter_mut().filter(|a| may_split.contains(&a.name)) {
                if d.one_in(2) {
                    a.split = vec![digit(d.of(place.digits))];
                }
            }
            state
        }
        (_, Some(Expected::Regrouped { state, read, made })) => state.regrouped(&read, &made, &|d| machine.pieces(std::slice::from_ref(d)).ok()).ok()?,
        _ => return None,
    };
    if !matches!(s.elem, Stored::As(_)) {
        s.elem = Stored::As(moonlet::dtype::f64());
    }
    // sometimes the line says something else, which the verifier should find
    if d.one_in(4) && !s.axes.is_empty() {
        let k = d.below(s.axes.len());
        let other = digit(d.of(place.digits));
        match d.below(5) {
            0 => s.owner.push(Coord { digit: other, index: d.below(2) }),
            1 => s.axes[k].split = vec![other],
            2 => s.axes[k].split.clear(),
            3 => drop(s.partial.pop()),
            _ => drop(s.owner.pop()),
        }
    }
    // only another memory is a reason to copy
    format!("{s}{}", if op.mnemonic() == "copy" { " in l1" } else { "" }).parse().ok()
}

fn digit(text: &str) -> Digit {
    let ty: Type = format!("{{}} f64 +{text}").parse().unwrap();
    State::of(&ty).partial.remove(0)
}

fn undivided(op: &Op, types: &[&Type]) -> (Op, Vec<Type>) {
    let mut op = op.clone();
    op.operands_mut().iter_mut().flat_map(|o| &mut o.axes).for_each(|a| a.split.clear());
    let whole = |t: &&Type| {
        let axes: Vec<Axis> = t.axes.iter().map(|a| Axis { split: vec![], ..a.clone() }).collect();
        format!("{}", State { axes, elem: Stored::As(t.elem.clone()), partial: vec![], owner: vec![] }).parse().unwrap()
    };
    (op, types.iter().map(whole).collect())
}

/// The type `ty` with the marks that N1 asks for.
fn marked(place: &Place, ty: &str) -> String {
    let ty: Type = ty.parse().unwrap();
    let levels: Vec<Digit> = if place.split.is_empty() { ["node", "chip"] } else { ["chip.a", "chip.b"] }.map(digit).to_vec();
    let elsewhere: Vec<Digit> = ty.axes.iter().flat_map(|a| a.split.clone()).chain(ty.owner.iter().map(|c| c.digit.clone())).collect();
    let partial: Vec<Digit> = ty.placement.partial().cloned().collect();
    Type { placement: Placement::of(&levels, &elsewhere, &partial), ..ty }.to_string()
}

fn program(place: &Place, op: &str, binary: &str, inputs: &[String], out: &str) -> String {
    let loads: String = VALUES.iter().zip(inputs).enumerate().map(|(k, (v, ty))| format!("  chip:ld{}: load {v} ← ext → {v} : {}\n", k + 1, marked(place, ty))).collect();
    let after = (1..=inputs.len()).map(|k| format!("chip:ld{k}")).collect::<Vec<_>>().join(", ");
    format!("\nprogram\n{}{loads}  {binary}:e1: {op} → r : {}  after({after})\n", place.split, marked(place, out))
}

/// The program as every device gets it, also if a rule does not allow its loads.
fn device_program(place: &Place, text: &str) -> DeviceProgram {
    let rest = &text["\nprogram\n".len() + place.split.len()..];
    let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\n{}{}\nprogram\n{rest}", place.levels, place.split.trim_start());
    DeviceProgram::parse("p0.prog", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// What the last line makes on one device. The error is why the backend does not compute it.
fn computed(p: &DeviceProgram, device: usize, inputs: &[Tensor]) -> Result<Tensor, String> {
    let c = Compute::new(p, p.steps.last().unwrap(), device).map_err(|e| e.to_string())?;
    Cpu.supports(&c).map_err(|e| e.to_string())?;
    let made = Cpu.run(&c, &inputs.iter().collect::<Vec<_>>()).map_err(|e| e.to_string())?;
    if made.shape() != p.machine.local_shape(c.out).map_err(|e| e.to_string())? {
        return Err(format!("made the shape {:?} for {}", made.shape(), c.out));
    }
    Ok(made)
}

/// The cells that are not padding, if `x` is `block` of a value of the type `ty`.
fn actual(x: &Tensor, ty: &Type, block: &[std::ops::Range<usize>]) -> Tensor {
    let cells: Vec<_> = ty.axes.iter().zip(block).map(|(a, r)| 0..a.size.actual().unwrap().clamp(r.start, r.end) - r.start).collect();
    x.block(&cells)
}

fn sum<'a>(mut all: impl Iterator<Item = &'a Tensor>) -> Tensor {
    let mut y = all.next().unwrap().clone();
    all.for_each(|x| y.data_mut().iter_mut().zip(x.data()).for_each(|(a, b)| *a += b));
    y
}

/// Random cells for a whole value, with 0 in the padding. Whole numbers are below `rows`.
fn value(ty: &Type, seed: u64, rows: usize) -> Tensor {
    let actual: Vec<usize> = ty.axes.iter().map(|a| a.size.actual().unwrap()).collect();
    let mut x = Tensor::random(&actual, seed);
    if ty.elem.dtype.precision() == Precision::Integer {
        x.data_mut().iter_mut().for_each(|v| *v = ((*v + 1.0) / 2.0 * rows as f64).floor().min(rows as f64 - 1.0));
    }
    padded(ty, &x)
}

/// Numbers of rows of `table` along `v`. None is there twice for one place along the axes that both have. `None` if there are not enough of them.
fn distinct(ids: &Type, table: &Type) -> Option<Tensor> {
    let sizes = |own: bool| ids.axes.iter().map(move |a| if table.axes.iter().any(|b| b.name == a.name) == own { 1 } else { a.size.actual().unwrap() });
    let rows = table.axes.iter().find(|a| a.name.as_str() == "v")?.size.actual()?;
    if sizes(true).product::<usize>() > rows {
        return None;
    }
    let (actual, each): (Vec<usize>, Vec<usize>) = (ids.axes.iter().map(|a| a.size.actual().unwrap()).collect(), sizes(true).collect());
    let cell = |mut at: usize| {
        let (mut number, mut step, mut beside) = (0, 1, 0);
        for (n, own) in actual.iter().zip(&each).rev() {
            if own == n { number += at % n * step } else { beside += at % n }
            step *= own;
            at /= n;
        }
        ((number + beside) % rows) as f64
    };
    Some(padded(ids, &Tensor::new(actual.clone(), (0..actual.iter().product()).map(cell).collect())))
}

/// `x` with the padding of `ty`, which is 0.
fn padded(ty: &Type, x: &Tensor) -> Tensor {
    let mut y = Tensor::full(whole_shape(ty).unwrap(), 0.0);
    y.put(&vec![0; x.shape().len()], x);
    y
}

/// What each device has of `whole`: its block, or a part of the sum of it. `None` for a device that is not an owner.
fn pieces(m: &Machine, ty: &Type, whole: &Tensor, seed: u64) -> Vec<Option<Tensor>> {
    let partial = State::of(ty).partial;
    let parts = m.pieces(&partial).unwrap();
    let mut shares: Vec<Tensor> = (1..parts).map(|k| value(ty, seed + k as u64, 1)).collect();
    let mut last = whole.clone();
    shares.iter().for_each(|s| last.data_mut().iter_mut().zip(s.data()).for_each(|(a, b)| *a -= b));
    // the padded cells of every part are 0 too
    let cells: Vec<_> = ty.axes.iter().map(|a| 0..a.size.actual().unwrap()).collect();
    let mut padded = Tensor::full(whole.shape().to_vec(), 0.0);
    padded.put(&vec![0; cells.len()], &last.block(&cells));
    shares.push(padded);
    let of = |d| Some(shares[m.piece(&partial, d).unwrap()].block(&block(m, ty, d).unwrap()));
    (0..m.devices()).map(|d| if m.holds(&ty.owner, d).unwrap() { of(d) } else { None }).collect()
}

/// What the devices have after the line. Collectives are done here, as SPEC 3.4 describes them.
fn after(p: &DeviceProgram, i: &Instr, inputs: &[Vec<Option<Tensor>>]) -> Result<Vec<Option<Tensor>>, Found> {
    let (m, out) = (&p.machine, &i.out.ty);
    let missing = |d: usize| Found::Wrong(format!("device {d} should have the result, but not all that it is made of"));
    let group = |d| p.group(i, d).map_err(|e| Found::Refused(e.to_string()));
    let mut all = vec![];
    for d in 0..m.devices() {
        if !m.holds(&out.owner, d).unwrap() {
            all.push(None);
            continue;
        }
        let from = |d: usize| inputs[0][d].as_ref().ok_or_else(|| missing(d));
        let made = match i.op.mnemonic() {
            "all_reduce" | "switch_reduce" => {
                let x = group(d)?.unwrap().into_iter().map(from).collect::<Result<Vec<_>, _>>()?;
                sum(x.into_iter())
            }
            "all_gather" => {
                let (group, order) = (group(d)?.unwrap(), i.op.order().unwrap());
                let axis = out.axes.iter().position(|a| a.name == *i.op.axis("axis").unwrap()).unwrap();
                let mut y = Tensor::full(m.local_shape(out).unwrap(), f64::NAN);
                for (k, from_device) in order.iter().enumerate() {
                    let x = from(group[*from_device])?;
                    let mut at = vec![0; x.shape().len()];
                    at[axis] = k * x.shape()[axis];
                    y.put(&at, x);
                }
                y
            }
            "send" => from(group(d)?.unwrap()[0])?.clone(),
            _ => {
                let own = inputs.iter().map(|x| x[d].clone().ok_or_else(|| missing(d))).collect::<Result<Vec<_>, _>>()?;
                computed(p, d, &own).map_err(Found::Refused)?
            }
        };
        all.push(Some(made));
    }
    Ok(all)
}

/// Draws a line with the instruction `name`, and what comes out of it. `None` if the verifier refuses the line.
fn judge(d: &mut Draw, place: &Place, name: &str) -> Option<(String, Found)> {
    let line = line(d, place, name);
    let op: Op = line.op.parse().unwrap_or_else(|e| panic!("{e}: {}", line.op));
    let types: Vec<Type> = line.inputs.iter().map(|t| t.parse().unwrap_or_else(|e| panic!("{e}: {t}"))).collect();
    let types: Vec<&Type> = types.iter().collect();
    let empty = system(&format!("{}\nprogram\n{}  chip:ld1: load x ← ext → x : {{}} f64 ^\n  return x\n", place.topology, place.split));
    let machine = Machine::of(&empty).unwrap();
    let out = result(d, place, &op, &types, &machine)?;
    let binary = match (name, &op.to_string()) {
        ("switch_reduce", t) => if t.contains("group=node") { "sw.pod" } else { "sw.node" },
        ("all_reduce" | "all_gather" | "send", t) => if t.contains("group=node") { "ib" } else { "nvswitch" },
        _ => "chip",
    };
    let text = program(place, &op.to_string(), binary, &line.inputs, &out.to_string());
        // the inputs are made here and not loaded, and nobody reads the result
    let allowed = |v: &moonlet::verify::SystemFinding| ["L3", "LD2", "ME5", "RT4"].contains(&v.rule.to_string().as_str());
    if system(&format!("{}{text}  return r\n", place.topology)).verify().unwrap().violations.iter().any(|v| !allowed(v)) {
        return None;
    }
    let shown = format!("{} ({}) → {out}", op, line.inputs.join(", "));
    let written = if name == "update" { Some(distinct(types[1], types[0])?) } else { None };
    let p = device_program(place, &text);
    let whole: Vec<Tensor> = types.iter().enumerate().map(|(k, t)| {
        let rows = types[0].axes.iter().find(|a| a.name.as_str() == "v").and_then(|a| a.size.actual()).unwrap_or(4);
        let mut x = value(t, 10 * k as u64 + 1, rows);
        if let (1, Some(numbers)) = (k, &written) {
            x.clone_from(numbers);
        }
        if ["rmsnorm_apply", "sqrt", "log"].contains(&name) {
            x.data_mut().iter_mut().for_each(|v| *v = v.abs()); // no sum of squares is below 0, and a root or a logarithm of what is would be NaN
        }
        x
    }).collect();
    let want = match op.kind() {
        Kind::Compute => {
            let (op, all) = undivided(&op, &[&types[..], &[&out]].concat());
            let (out, inputs) = all.split_last().unwrap();
            let inputs: Vec<String> = inputs.iter().map(|t| t.to_string()).collect();
            let one = device_program(place, &program(place, &op.to_string(), "chip", &inputs, &out.to_string()));
            match computed(&one, 0, &whole) {
                Ok(x) => x,
                Err(e) => return Some((shown, Found::Refused(format!("undivided: {e}")))),
            }
        }
        _ => whole[0].clone(),
    };
    let have: Vec<_> = types.iter().zip(&whole).map(|(t, x)| pieces(&p.machine, t, x, 100)).collect();
    let made = match after(&p, &p.steps.last().unwrap().placed.instr, &have) {
        Ok(made) => made,
        Err(found) => return Some((shown, found)),
    };
    let partial = State::of(&out).partial;
    for (device, piece) in made.iter().enumerate().filter_map(|(d, x)| Some((d, x.as_ref()?))) {
        let cells = block(&p.machine, &out, device).unwrap();
        let mut rest = piece.clone();
        let own = actual(piece, &out, &cells);
        rest.put(&vec![0; cells.len()], &Tensor::full(own.shape().to_vec(), 0.0));
        if rest.data().iter().any(|v| *v != 0.0) {
            return Some((shown, Found::Wrong(format!("the padded cells on device {device} are not 0"))));
        }
        let parts: Vec<Tensor> = p.machine.group(&partial, device).unwrap().iter().map(|d| actual(made[*d].as_ref().unwrap(), &out, &cells)).collect();
        let (got, want) = (sum(parts.iter()), actual(&want.block(&cells), &out, &cells));
        if got.data().iter().zip(want.data()).any(|(a, b)| (a - b).abs() > 1e-9 || a.is_nan()) {
            return Some((shown, Found::Wrong(format!("device {device} has other numbers"))));
        }
    }
    Some((shown, Found::Right))
}

fn system(text: &str) -> System {
    System::parse("test", text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// No line is accepted that has no meaning.
#[test_case("matmul")]
#[test_case("mul")]
#[test_case("add")]
#[test_case("sub")]
#[test_case("scale")]
#[test_case("offset")]
#[test_case("maximum")]
#[test_case("minimum")]
#[test_case("clamp_min")]
#[test_case("clamp_max")]
#[test_case("sqrt")]
#[test_case("silu")]
#[test_case("exp")]
#[test_case("log")]
#[test_case("erf")]
#[test_case("reciprocal")]
#[test_case("cos")]
#[test_case("sin")]
#[test_case("softmax")]
#[test_case("rmsnorm")]
#[test_case("rotate_half")]
#[test_case("convert")]
#[test_case("select")]
#[test_case("copy")]
#[test_case("rename")]
#[test_case("unflatten")]
#[test_case("flatten")]
#[test_case("cut")]
#[test_case("join")]
#[test_case("lookup")]
#[test_case("update")]
#[test_case("amax")]
#[test_case("sum")]
#[test_case("sumsq")]
#[test_case("rmsnorm_apply")]
#[test_case("pad")]
#[test_case("trim")]
#[test_case("all_reduce")]
#[test_case("switch_reduce")]
#[test_case("all_gather")]
#[test_case("send")]
fn what_is_accepted_has_a_meaning(name: &str) {
    let (mut d, mut right) = (Draw(1), 0);
    for k in 0..LINES {
        match judge(&mut d, &PLACES[k % 2], name) {
            Some((_, Found::Right)) => right += 1,
            Some((line, found)) => panic!("{line}: {found:?}"),
            None => {}
        }
    }
    assert!(right > LINES / 100, "only {right} lines were accepted and computed");
}
