//! One device: a line for every step.

use super::fold::{Fold, Part};
use super::row::{Device, Row};
use super::text::{at, listed, ranges, size, sizes, value, wrap, Between, Column, Table};
use super::{fullest, name, Plan};
use crate::error::Error;
use std::cmp::Ordering;

/// A row of the table, which is one result of a line.
struct Cells {
    id: String,
    op: String,
    from: String,
    makes: String,
    shape: String,
    bytes: u64,
    held: Vec<u64>,
}

pub fn show(plan: &Plan, device: usize, w: usize) -> Result<Vec<String>, Error> {
    let line = plan.devices.get(device).ok_or(Error::NoDevice { devices: plan.devices.len() })?;
    let d = Device::new(line, &plan.programs[&line.program])?;
    let steps = &d.program.steps;
    let same: Vec<usize> = plan.devices.iter().filter(|o| o.program == line.program).map(|o| o.device).collect();
    let same = if same.len() > 1 { format!("the same on devices {}", ranges(&same)) } else { "on no other device".to_string() };
    let mut out = vec![format!("device {device}  {}      {} steps, {same}", name(line, d.program), steps.len())];
    let cells = d.cells()?;
    if !cells.is_empty() {
        out.extend(wrap("its cells:", listed(cells), 4, w));
    }

    let filled = plan.filled(d.program)?;
    let uses = filled.of(d.local);
    let during = plan.during(&filled, d.program);
    let held = |k: usize| uses.iter().map(|u| u.bytes[during[k]]).collect::<Vec<_>>();
    let heads: Vec<String> = uses.iter().map(|u| match (u.memory, u.devices) {
        (None, _) => "held".to_string(),
        (Some(m), 1) => m.name.to_string(),
        (Some(m), n) => format!("{} ×{n}", m.name),
    }).collect();

    let fold = Fold::new(d.program);
    let (mut rows, mut between): (Vec<Cells>, Vec<(usize, Between)>) = (vec![], vec![]);
    let rule = |at: usize, text: String| (at, Between::Rule(text));
    // single lines that are all repeated as often are one block
    let mut block: Option<(usize, usize)> = None;
    for p in fold.parts() {
        let round = fold.round(&p);
        let single = round.filter(|_| p.lines == 1).map(|r| (r, p.times));
        if block != single && block.is_some() {
            between.push(rule(rows.len(), String::new()));
        }
        if let Some(r) = round.filter(|_| single.is_none() || block != single) {
            let numbers = format!("l = {r}..{}", r + p.times - 1);
            between.push(rule(rows.len(), match single {
                Some(_) => format!("{numbers}: each step {} times, then the next", p.times),
                None => format!("{numbers}: these {} steps {} times{}", p.lines, p.times, changes(&p, &heads, held)),
            }));
        }
        block = single;
        for (k, step) in steps.iter().enumerate().skip(p.start).take(p.lines) {
            let row = d.row(step)?;
            let id = &row.step.placed.instr.id;
            // a single line fills the memories until its last round
            let held = held(if single.is_some() { k + p.times - 1 } else { k });
            for (n, v) in row.values.iter().enumerate() {
                rows.push(Cells {
                    id: if n == 0 { format!("{}{}", id.name, at(&id.layer, round)) } else { String::new() },
                    op: if n == 0 { row.op.to_string() } else { String::new() },
                    from: if n == 0 { fold.from(&p, k).join(" ") } else { String::new() },
                    makes: value(&v.value.name, round),
                    shape: v.shape.clone(),
                    bytes: v.bytes,
                    held: held.clone(),
                });
            }
            between.extend(under(&row, device).into_iter().map(|t| (rows.len(), Between::Under(t))));
            between.extend(others(&fold, &p, k).into_iter().map(|t| (rows.len(), Between::Under(t))));
        }
        if round.is_some() && single.is_none() {
            between.push(rule(rows.len(), String::new()));
        }
    }
    if block.is_some() {
        between.push(rule(rows.len(), String::new()));
    }

    let left = |head: &str, cell: fn(&Cells) -> &String| Column { head: head.to_string(), cells: rows.iter().map(|r| cell(r).clone()).collect(), right: false };
    let right = |head: &str, cells: Vec<u64>| Column { head: head.to_string(), cells: sizes(&cells), right: true };
    let mut columns = vec![left("step", |r| &r.id), left("", |r| &r.op), left("from", |r| &r.from), left("makes", |r| &r.makes), left("shape here(whole)", |r| &r.shape)];
    columns.push(right("bytes", rows.iter().map(|r| r.bytes).collect()));
    columns.extend(heads.iter().enumerate().map(|(m, head)| right(head, rows.iter().map(|r| r.held[m]).collect())));
    let mut table = Table { columns, between };
    // where the values come from is only shown if there is room for it
    if table.fits(w) {
        out.extend(table.lines(w, 3));
    } else {
        table.columns.remove(2);
        out.extend(table.lines(w, 2));
    }

    out.extend(d.program.returns.iter().map(|v| format!("returns {v}")));
    out.extend(uses.iter().flat_map(|u| fullest(u, &filled, w)));
    if d.program.steps.iter().flat_map(|s| s.placed.instr.outs()).any(|o| o.ty.axes.iter().any(|a| a.size.bound().is_some())) {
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
    let link = &row.step.placed.binary;
    let others: Vec<usize> = group.iter().copied().filter(|d| *d != device).collect();
    let mut text = match (row.message(), row.makes) {
        (true, true) => format!("from {}", group[0]),
        (true, false) => format!("to {}", ranges(&others)),
        (false, _) if others.is_empty() => "with no other device".to_string(),
        (false, _) => format!("with {}", ranges(&others)),
    };
    text += &format!(", over {link}");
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
