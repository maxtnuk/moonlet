//! One device: a line for every step.

use super::fold::{Fold, Part};
use super::row::{rounds, Device, Inside, Row};
use super::text::{at, listed, ranges, size, sizes, some, value, wrap, Between, Column, Table};
use super::{fullest, name, Moments, Plan, NAMED};
use crate::error::Error;
use moonlet::ops::Kind;
use moonlet::verify::Use;
use moonlet::{Instr, InstrRef, Placed, ValueName};
use std::cmp::Ordering;
use std::collections::HashMap;

/// A row of the table, which is one result of a line.
struct Cells {
    id: String,
    op: String,
    from: String,
    makes: String,
    shape: String,
    bytes: u64,
    /// `None` for a loop, which has the bytes of its lines.
    held: Option<Vec<u64>>,
}

/// The rows of the lines inside of loops.
struct Loops<'a> {
    device: &'a Device<'a>,
    uses: &'a [Use<'a>],
    heads: &'a [String],
    moments: &'a Moments,
    rows: Vec<Cells>,
    between: Vec<(usize, Between)>,
}

impl Loops<'_> {
    fn between(&mut self, b: Between) {
        self.between.push((self.rows.len(), b));
    }

    /// The lines of the loop `p`, if it is one. `path` leads to it, `around` is what is around it (`None` for the program), and `makers`
    /// are the names of the lines that make the values there.
    fn body(&mut self, p: &Placed, around: Option<&Inside>, path: &[InstrRef], makers: &HashMap<&ValueName, String>) -> Result<(), Error> {
        let Some((rounds, body)) = rounds(p) else { return Ok(()) };
        let device = self.device;
        device.round(p, around, |inside| {
            for text in passes(&p.instr, inside) {
                self.between(Between::Under(text));
            }
            let (first, steps) = self.moments.of(path);
            let held = |m: usize, k: usize| &self.uses[m].bytes[first + k * steps..first + (k + 1) * steps];
            let alike = (0..self.uses.len()).all(|m| (1..rounds.count).all(|k| held(m, k) == held(m, 0)));
            let bytes = if alike { "the same bytes each time" } else { "with the bytes of round 0" };
            for (m, head) in self.heads.iter().enumerate() {
                let mut all: Vec<(u64, Vec<usize>)> = vec![];
                for k in 0..rounds.count {
                    let most = held(m, k).iter().copied().max().unwrap_or(0);
                    match all.iter_mut().find(|a| a.0 == most) {
                        Some((_, rounds)) => rounds.push(k),
                        None => all.push((most, vec![k])),
                    }
                }
                if all.len() > 1 {
                    let each = all.iter().map(|(bytes, k)| format!("{} in round{} {}", size(*bytes), if k.len() > 1 { "s" } else { "" }, ranges(k)));
                    let head = if self.uses[m].memory.is_some() { format!("in {}", head) } else { "held".to_string() };
                    self.between(Between::Under(format!("most {head}: {}", listed(some(each, NAMED)).join(" "))));
                }
            }
            let title = format!("{} = 0..{}", rounds.name, rounds.count - 1);
            self.between(Between::Rule(format!("{title}: {} {} times, {bytes}", if steps == 1 { "this step".to_string() } else { format!("these {steps} steps") }, rounds.count)));

            let mut makers = makers.clone();
            if let Kind::Loop { carry, .. } = p.instr.op.kind() {
                makers.extend(carry.iter().map(|c| (&c.name, p.instr.id.to_string())));
            }
            makers.extend(body.lines.iter().flat_map(|l| l.instr.outs().map(|o| (&o.name, l.instr.id.to_string()))));
            for (n, l) in body.lines.iter().enumerate() {
                let path = [path, &[InstrRef { section: path[0].section.clone(), binary: l.binary.clone(), id: l.instr.id.clone() }]].concat();
                let row = device.inner(l, inside)?;
                let held = (!is_loop(l)).then(|| self.uses.iter().map(|u| u.bytes[self.moments.of(&path).0]).collect());
                let from = l.instr.reads().into_iter().filter_map(|v| makers.get(v).cloned()).collect::<Vec<_>>().join(" ");
                self.rows.extend(cells(&row, format!("{}{}", "  ".repeat(path.len() - 1), l.instr.id), from, None, held));
                for text in under(&row, device.plan.device) {
                    self.between(Between::Under(text));
                }
                self.body(l, Some(inside), &path, &makers)?;
                if is_loop(l) && n + 1 < body.lines.len() {
                    self.between(Between::Rule(format!("{title}, continued")));
                }
            }
            Ok(())
        }).unwrap_or(Ok(()))
    }
}

fn is_loop(p: &Placed) -> bool {
    rounds(p).is_some()
}

/// How values go into the rounds of a loop, from one to the next, and out of them.
fn passes(i: &Instr, inside: &Inside) -> Vec<String> {
    let (Kind::Loop { rounds, carry }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return vec![] };
    let mut out: Vec<String> = carry.iter().zip(&body.yields).map(|(c, y)| format!("{} is {} in the first round, then the {y} of the round before", c.name, c.first)).collect();
    for (k, (o, y)) in i.outs().zip(&body.yields).enumerate() {
        let of = |axis: &moonlet::Axis| axis.split.iter().any(|d| d.level == rounds.name);
        let along = inside.values.get(y).and_then(|v| v.ty.axes.iter().find(|a| of(a)));
        out.push(match along {
            _ if k < carry.len() => format!("{} is the {y} of the last round", o.name),
            Some(a) => format!("{} is the {y} of all rounds, one after the other along {}", o.name, a.name),
            None => format!("{} is the sum of the {y} of all rounds", o.name),
        });
    }
    out
}

/// The rows of a line, one for each value. The number of a layer is written as the distance from `round`.
fn cells(row: &Row, id: String, from: String, round: Option<usize>, held: Option<Vec<u64>>) -> Vec<Cells> {
    let once = |n: usize, text: &str| if n == 0 { text.to_string() } else { String::new() };
    row.values.iter().enumerate().map(|(n, v)| Cells {
        id: once(n, &id),
        op: once(n, row.op),
        from: once(n, &from),
        makes: value(&v.value.name, round),
        shape: v.shape.clone(),
        bytes: v.bytes,
        held: held.clone(),
    }).collect()
}

pub fn show(plan: &Plan, device: usize, w: usize) -> Result<Vec<String>, Error> {
    let line = plan.devices.get(device).ok_or(Error::NoDevice { devices: plan.devices.len() })?;
    let d = Device::new(line, &plan.programs[&line.program])?;
    let steps = &d.program.steps;
    let same: Vec<usize> = plan.devices.iter().filter(|o| o.program == line.program).map(|o| o.device).collect();
    let same = if same.len() > 1 { format!("the same on devices {}", ranges(&same)) } else { "on no other device".to_string() };
    // every round counts
    let mut count = 0;
    d.every(|row, times| count += if is_loop(row.placed) { 0 } else { times })?;
    let mut out = vec![format!("device {device}  {}      {count} steps, {same}", name(line, d.program))];
    let pieces = d.cells()?;
    if !pieces.is_empty() {
        out.extend(wrap("its cells:", listed(pieces), 4, w));
    }

    let filled = plan.filled(d.program)?;
    let uses = filled.of(d.local);
    let moments = Moments::new(&filled);
    let held = |k: usize| uses.iter().map(|u| u.bytes[moments.of(&[steps[k].id()]).0]).collect::<Vec<_>>();
    let heads: Vec<String> = uses.iter().map(|u| match (u.memory, u.devices) {
        (None, _) => "held".to_string(),
        (Some(m), 1) => m.name.to_string(),
        (Some(m), n) => format!("{} ×{n}", m.name),
    }).collect();

    let fold = Fold::new(d.program);
    let made = steps.iter().filter(|s| s.section == d.program.section).flat_map(|s| s.placed.instr.outs().map(|o| (&o.name, s.placed.instr.id.to_string())));
    let makers: HashMap<&ValueName, String> = made.collect();
    let mut all = Loops { device: &d, uses: &uses, heads: &heads, moments: &moments, rows: vec![], between: vec![] };
    // single lines that are all repeated as often are one block
    let mut block: Option<(usize, usize)> = None;
    for p in fold.parts() {
        let round = fold.round(&p);
        let single = round.filter(|_| p.lines == 1).map(|r| (r, p.times));
        if block != single && block.is_some() {
            all.between(Between::Rule(String::new()));
        }
        if let Some(r) = round.filter(|_| single.is_none() || block != single) {
            let numbers = format!("l = {r}..{}", r + p.times - 1);
            all.between(Between::Rule(match single {
                Some(_) => format!("{numbers}: each step {} times, then the next", p.times),
                None => format!("{numbers}: these {} steps {} times{}", p.lines, p.times, changes(&p, &heads, held)),
            }));
        }
        block = single;
        for (k, step) in steps.iter().enumerate().skip(p.start).take(p.lines) {
            let row = d.row(step)?;
            let id = &row.placed.instr.id;
            // a single line fills the memories until its last round
            let held = (!is_loop(row.placed)).then(|| held(if single.is_some() { k + p.times - 1 } else { k }));
            all.rows.extend(cells(&row, format!("{}{}", id.name, at(&id.layer, round)), fold.from(&p, k).join(" "), round, held));
            for text in under(&row, device).into_iter().chain(others(&fold, &p, k)) {
                all.between(Between::Under(text));
            }
            if is_loop(row.placed) {
                all.body(row.placed, None, &[step.id()], &makers)?;
                all.between(Between::Rule(String::new()));
            }
        }
        if round.is_some() && single.is_none() {
            all.between(Between::Rule(String::new()));
        }
    }
    if block.is_some() {
        all.between(Between::Rule(String::new()));
    }

    let Loops { rows, between, .. } = all;
    let left = |head: &str, cell: fn(&Cells) -> &String| Column { head: head.to_string(), cells: rows.iter().map(|r| cell(r).clone()).collect(), right: false };
    let right = |head: &str, cells: Vec<u64>| Column { head: head.to_string(), cells: sizes(&cells), right: true };
    let mut columns = vec![left("step", |r| &r.id), left("", |r| &r.op), left("from", |r| &r.from), left("makes", |r| &r.makes), left("shape here(whole)", |r| &r.shape)];
    columns.push(right("bytes", rows.iter().map(|r| r.bytes).collect()));
    columns.extend(heads.iter().enumerate().map(|(m, head)| {
        let mut texts = sizes(&rows.iter().filter_map(|r| Some(r.held.as_ref()?[m])).collect::<Vec<_>>()).into_iter();
        let cells = rows.iter().map(|r| r.held.as_ref().and_then(|_| texts.next()).unwrap_or_default()).collect();
        Column { head: head.clone(), cells, right: true }
    }));
    let mut table = Table { columns, between };
    // where the values come from is only shown if there is room for it
    if table.fits(w) {
        out.extend(table.lines(w, 3));
    } else {
        table.columns.remove(2);
        out.extend(table.lines(w, 2));
    }

    if !d.program.returns.is_empty() {
        out.extend(wrap("returns", listed(d.program.returns.iter().map(|v| v.to_string()).collect()), 8, w));
    }
    out.extend(uses.iter().flat_map(|u| fullest(u, &filled, w)));
    if d.program.steps.iter().flat_map(|s| s.placed.every()).flat_map(|p| p.instr.outs()).any(|o| o.ty.axes.iter().any(|a| a.size.bound().is_some())) {
        out.extend(wrap("", "Sizes with .. are known when the program starts. All bytes are the most that there can be.".split(' ').map(String::from), 0, w));
    }
    Ok(out)
}

/// How the bytes in the memories change from one round to the next, since only those of the first one are shown.
fn changes(p: &Part, heads: &[String], held: impl Fn(usize) -> Vec<u64>) -> String {
    let all = |m: usize| (p.start..p.start + p.lines * (p.times - 1)).map(|k| held(k + p.lines)[m].cmp(&held(k)[m])).collect::<Vec<_>>();
    heads.iter().enumerate().filter_map(|(m, head)| {
        let found = all(m);
        let less = found.contains(&Ordering::Less);
        let word = match (less, found.contains(&Ordering::Greater)) {
            (false, false) => return None,
            (true, false) => "less",
            (false, true) => "more",
            (true, true) => "other",
        };
        Some(format!("; {head}: the first time, later {word}"))
    }).collect()
}

/// With whom a line communicates, and what it reads only a piece of.
fn under(row: &Row, device: usize) -> Vec<String> {
    let mut out: Vec<String> = row.cuts.iter().map(|c| format!("reads only {c}")).collect();
    let Some(group) = &row.group else { return out };
    let link = &row.placed.binary;
    let others: Vec<usize> = group.iter().copied().filter(|d| *d != device).collect();
    let mut text = match (row.message(), row.makes) {
        (true, true) => format!("from {}", group[0]),
        (true, false) => format!("to {}", ranges(&others)),
        (false, _) if others.is_empty() => "with no other device".to_string(),
        (false, _) => format!("with {}", ranges(&others)),
    };
    text += &format!(", over {link}");
    text += &row.order().map_or(String::new(), |o| format!(", {o}"));
    if row.makes && row.gives > 0 && row.gives != row.gets {
        text += &format!(", gives {} and gets {}", size(row.gives), size(row.gets));
    }
    out.push(text);
    out
}

/// What is different in the first and in the last round.
fn others(fold: &Fold, p: &Part, k: usize) -> Vec<String> {
    let first = fold.first(p).into_iter().filter(|x| x.0 == k).map(|(_, now, later)| format!("reads {now} the first time, then {later}"));
    first.chain(fold.last(p).into_iter().filter(|x| x.0 == k).map(|(_, v)| format!("makes {v} the last time"))).collect()
}
