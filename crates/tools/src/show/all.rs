//! All devices: a column for every program that differs, with every communication and what is computed between two of them.

use super::fold::Fold;
use super::row::{rounds, Device, Inside, Row};
use super::text::{at, listed, ranges, size, value, width, wrap};
use super::{moment, name, Plan};
use crate::error::Error;
use moonlet::ops::Kind;
use moonlet::{BinaryName, InstrRef, Name, Placed};

/// A column is not made narrower than this; more columns go below.
const COLUMN: usize = 30;
/// So many groups or pairs of devices are named.
const GROUPS: usize = 4;

/// What a row of the table is about. Two programs share a row if it is the same.
#[derive(PartialEq, Clone)]
enum About {
    /// The first of the lines, and the label, because one program can repeat what another one does once.
    Lines(InstrRef, String),
    /// The first loads, the second ones and so on. They have nothing to do with each other.
    Loads(usize),
    Returns,
    Links,
    Memory(usize),
}

struct Entry {
    about: About,
    label: String,
    /// Each starts a line, unless all fit into one. A line can only end between the parts of a text.
    texts: Vec<Vec<String>>,
    /// Set apart from the row before.
    apart: bool,
}

struct Col {
    head: String,
    rows: Vec<Entry>,
}

pub fn show(plan: &Plan, w: usize) -> Result<Vec<String>, Error> {
    let n = plan.devices.len();
    let same = match (n, plan.programs.len()) {
        (1, _) => "1 device".to_string(),
        (_, 1) => format!("{n} devices, all do the same"),
        (_, k) => format!("{n} devices, {k} different programs"),
    };
    let mut out = vec![format!("{}: {same}", plan.file)];
    let cols = plan.programs.keys().map(|p| column(plan, p.as_str())).collect::<Result<Vec<_>, _>>()?;
    let label = cols.iter().flat_map(|c| &c.rows).map(|r| width(&r.label)).max().unwrap_or(0) + 2;
    let beside = (w.saturating_sub(label) + 2) / (COLUMN + 2);
    for some in cols.chunks(beside.max(1)) {
        out.push(String::new());
        out.extend(table(some, label, (w.saturating_sub(label) + 2) / some.len() - 2));
    }
    Ok(out)
}

/// The columns side by side, in the order that all devices share. `w` is the width of one.
fn table(cols: &[Col], label: usize, w: usize) -> Vec<String> {
    let line = |label_: &str, cells: Vec<&str>| {
        let cells: Vec<_> = cells.into_iter().map(|c| format!("{c:<w$}")).collect();
        format!("{label_:<label$}{}", cells.join("  ")).trim_end().to_string()
    };
    let heads: Vec<_> = cols.iter().map(|c| wrap("", c.head.split(' ').map(String::from), 0, w)).collect();
    let block = |label: &str, cells: &[Vec<String>]| -> Vec<String> {
        let height = cells.iter().map(Vec::len).max().unwrap_or(0);
        (0..height).map(|k| line(if k == 0 { label } else { "" }, cells.iter().map(|c| c.get(k).map_or("", |s| s)).collect())).collect()
    };
    let mut out = block("", &heads);
    let mut left: Vec<&[Entry]> = cols.iter().map(|c| &c.rows[..]).collect();
    while let Some(next) = next(&left) {
        let mut cells = vec![];
        let first = &left[next][0];
        for rest in &mut left {
            match rest.split_first().filter(|(r, _)| r.about == first.about) {
                Some((r, more)) => {
                    cells.push(texts(&r.texts, w));
                    *rest = more;
                }
                None => cells.push(vec!["·".to_string()]),
            }
        }
        if first.apart {
            out.push(String::new());
        }
        out.extend(block(&first.label, &cells));
    }
    out
}

/// The column whose next row can be written: no other one has the same row further below. If all wait for each other, the first.
fn next(left: &[&[Entry]]) -> Option<usize> {
    let alone = |r: &Entry| matches!(r.about, About::Loads(_) | About::Returns);
    let waits = |r: &Entry| !alone(r) && left.iter().any(|rest| rest.iter().skip(1).any(|o| o.about == r.about) && rest[0].about != r.about);
    let mut some = left.iter().enumerate().filter_map(|(k, rest)| Some((k, rest.first()?)));
    let first = some.clone().next()?.0;
    Some(some.find(|(_, r)| !waits(r)).map_or(first, |(k, _)| k))
}

fn texts(all: &[Vec<String>], w: usize) -> Vec<String> {
    let one = all.iter().map(|t| t.join(" ")).collect::<Vec<_>>().join("  ");
    if width(&one) <= w { vec![one] } else { all.iter().flat_map(|t| wrap("", t.iter().cloned(), 2, w)).collect() }
}

fn column(plan: &Plan, program: &str) -> Result<Col, Error> {
    let p = &plan.programs.iter().find(|(n, _)| n.as_str() == program).expect("one of them").1;
    let devices = plan.devices.iter().filter(|d| d.program.as_str() == program).map(|d| Device::new(d, p)).collect::<Result<Vec<_>, _>>()?;
    let first = &devices[0];
    let numbers: Vec<usize> = devices.iter().map(|d| d.plan.device).collect();
    // the coordinates that all of them have
    let shared = devices.iter().fold(first.plan.clone(), |mut a, d| {
        a.coords.retain(|c| d.plan.coords.contains(c));
        a
    });
    let what = name(&shared, p);
    let head = format!("{} {}{}", if numbers.len() == 1 { "device" } else { "devices" }, ranges(&numbers), if what.is_empty() { what } else { format!(" ({what})") });

    let fold = Fold::new(p);
    let mut c = Lines { rows: vec![], run: vec![], loads: 0, indent: String::new(), path: String::new(), section: p.section.as_ref() };
    for part in fold.parts() {
        let round = fold.round(&part);
        // loads of all layers are one row
        let alone = part.lines == 1 && loads(&p.steps[part.start].placed);
        if let Some(r) = round.filter(|_| !alone) {
            c.flush();
            c.lines(p.steps[part.start].id(), format!("l = {r}..{}", r + part.times - 1), vec![vec![format!("{} times:", part.times)]]);
            c.indent = "  ".to_string();
        }
        let steps = part.start..part.start + part.lines * if alone { part.times } else { 1 };
        for step in &p.steps[steps] {
            let groups = devices.iter().map(|d| Ok(d.row(step)?.group.unwrap_or_default())).collect::<Result<_, Error>>()?;
            c.row_of(step.id(), &first.row(step)?, groups, round);
            c.body(&devices, &step.placed, None)?;
        }
        if round.is_some() && !alone {
            c.flush();
            c.indent.clear();
        }
    }
    c.flush();
    if !p.returns.is_empty() {
        c.rows.push(Entry { about: About::Returns, label: "return".to_string(), texts: vec![listed(p.returns.iter().map(|v| v.to_string()).collect())], apart: false });
    }
    c.rows.push(Entry { about: About::Links, label: "in all".to_string(), texts: totals(first)?, apart: true });

    let filled = plan.filled(p)?;
    let uses = filled.of(first.local);
    for (m, u) in uses.iter().enumerate() {
        // devices that do the same can share a memory with some that do not
        let others = if u.devices > 1 { devices.iter().map(|d| filled.of(d.local).swap_remove(m)).collect() } else { vec![] };
        let most = others.iter().chain([u]).max_by_key(|u| u.bytes.get(u.most)).expect("there is one");
        let bytes = size(most.bytes.get(most.most).copied().unwrap_or(0));
        let bytes = u.memory.map_or(bytes.clone(), |l| format!("{bytes} of {}", size(l.bytes())));
        let at = moment(&filled, most.most).map_or(vec![], |l| vec![format!("at {l}")]);
        let of = if u.devices > 1 { vec![format!("for {} devices", u.devices)] } else { vec![] };
        c.rows.push(Entry { about: About::Memory(m), label: u.memory.map_or("held".to_string(), |l| l.name.to_string()), texts: vec![listed([vec![bytes], at, of].concat())], apart: false });
    }
    Ok(Col { head, rows: c.rows })
}

fn loads(p: &Placed) -> bool {
    matches!(p.instr.op.kind(), Kind::Load { .. })
}

/// A line that communicates with nobody.
struct Alone {
    id: InstrRef,
    op: String,
    loads: bool,
    bytes: Vec<u64>,
}

/// The rows of a column so far, and the lines after them that communicate with nobody.
struct Lines<'a> {
    rows: Vec<Entry>,
    run: Vec<Alone>,
    /// How many rows with loads there are.
    loads: usize,
    indent: String,
    /// The loops that the lines are in. Lines of two loops can have the same name.
    path: String,
    section: Option<&'a Name>,
}

impl Lines<'_> {
    fn row(&mut self, about: About, label: String, texts: Vec<Vec<String>>) {
        self.rows.push(Entry { about, label: format!("{}{label}", self.indent), texts, apart: false });
    }

    /// A row about lines of which this is the first.
    fn lines(&mut self, first: InstrRef, label: String, texts: Vec<Vec<String>>) {
        self.row(About::Lines(first, format!("{}{label}", self.path)), label, texts);
    }

    /// The line of a device. `groups` are those of all devices in the column.
    fn row_of(&mut self, id: InstrRef, row: &Row, groups: Vec<Vec<usize>>, round: Option<usize>) {
        if rounds(row.placed).is_some() {
            return; // its lines have rows
        }
        if row.group.is_none() {
            return self.add(id, row);
        }
        self.flush();
        let mut different: Vec<Vec<usize>> = vec![];
        for g in groups {
            if !different.contains(&g) {
                different.push(g);
            }
        }
        let name = format!("{}{}", id.id.name, at(&id.id.layer, round));
        let values = row.values.iter().map(|v| value(&v.value.name, round)).collect::<Vec<_>>().join(", ");
        let bytes = if row.message() || row.gives == row.gets { vec![size(row.gives.max(row.gets))] } else { vec![format!("gives {}", size(row.gives)), format!("gets {}", size(row.gets))] };
        let shapes = row.values.iter().map(|v| v.shape.clone());
        self.lines(id, name, vec![vec![row.op.to_string(), values], listed(shapes.chain(bytes).collect()), [partners(&different, row.message()), row.order().into_iter().collect()].concat()]);
    }

    /// The lines of the loop `p`, if it is one. `around` is what is around it: `None` for the program.
    fn body(&mut self, devices: &[Device], p: &Placed, around: Option<&Inside>) -> Result<(), Error> {
        let Some((rounds, body)) = rounds(p) else { return Ok(()) };
        let name = |p: &Placed| InstrRef { section: self.section.cloned(), binary: p.binary.clone(), id: p.instr.id.clone() };
        let ids: Vec<InstrRef> = body.lines.iter().map(name).collect();
        let id = name(p);
        self.flush();
        let makes = p.instr.outs().map(|o| value(&o.name, None)).collect::<Vec<_>>().join(", ");
        self.lines(id, format!("{} = 0..{}", rounds.name, rounds.count - 1), vec![vec![format!("{} times,", rounds.count), format!("for {makes}:")]]);
        let (indent, path) = (self.indent.clone(), self.path.clone());
        self.indent += "  ";
        self.path += &format!("{}/", p.instr.id);
        devices[0].round(p, around, |inside| {
            for (l, id) in body.lines.iter().zip(ids) {
                let groups = devices.iter().map(|d| Ok(d.inner(l, inside)?.group.unwrap_or_default())).collect::<Result<_, Error>>()?;
                self.row_of(id, &devices[0].inner(l, inside)?, groups, None);
                self.body(devices, l, Some(inside))?;
            }
            Ok::<_, Error>(())
        }).unwrap_or(Ok(()))?;
        self.flush();
        (self.indent, self.path) = (indent, path);
        Ok(())
    }

    fn add(&mut self, id: InstrRef, row: &Row) {
        let loads = loads(row.placed);
        if self.run.first().is_some_and(|r| r.loads != loads) {
            self.flush();
        }
        self.run.push(Alone { id, op: row.op.to_string(), loads, bytes: row.values.iter().map(|v| v.bytes).collect() });
    }

    /// Writes the lines that communicate with nobody as one row.
    fn flush(&mut self) {
        let run = std::mem::take(&mut self.run);
        let Some(first) = run.first() else { return };
        if first.loads {
            let bytes = run.iter().flat_map(|r| &r.bytes).copied().fold(0u64, u64::saturating_add);
            let values = format!("{} value{}", run.len(), if run.len() == 1 { "" } else { "s" });
            self.row(About::Loads(self.loads), "load".to_string(), vec![listed(vec![values, size(bytes)])]);
            self.loads += 1;
            return;
        }
        let mut ops: Vec<(&str, usize)> = vec![];
        for r in &run {
            match ops.iter_mut().find(|o| o.0 == r.op) {
                Some((_, n)) => *n += 1,
                None => ops.push((&r.op, 1)),
            }
        }
        let ops: Vec<_> = ops.into_iter().map(|(op, n)| if n > 1 { format!("{op} ×{n}") } else { op.to_string() }).collect();
        self.lines(first.id.clone(), "compute".to_string(), vec![[vec![format!("{}:", run.len())], listed(ops)].concat()]);
    }
}

/// `among 0-3, 4-7` or `0→4 1→5`.
fn partners(groups: &[Vec<usize>], message: bool) -> Vec<String> {
    let shown = groups.iter().take(GROUPS).map(|g| if message { format!("{}→{}", g[0], ranges(&g[1..])) } else { ranges(g) }).collect();
    let mut out = if message { shown } else { [vec!["among".to_string()], listed(shown)].concat() };
    if groups.len() > GROUPS {
        out.push(format!("… {} in all", groups.len()));
    }
    out
}

/// For each kind of link, what a device puts into all communication over it, and what it gets.
fn totals(d: &Device) -> Result<Vec<Vec<String>>, Error> {
    let mut all: Vec<(BinaryName, usize, u64, u64)> = vec![];
    d.every(|row, times| {
        if row.group.is_none() {
            return;
        }
        let link = &row.placed.binary;
        let k = all.iter().position(|a| a.0 == *link).unwrap_or(all.len());
        if k == all.len() {
            all.push((link.clone(), 0, 0, 0));
        }
        let bytes = |all: u64, one: u64| all.saturating_add(one.saturating_mul(times as u64));
        let (_, n, gives, gets) = &mut all[k];
        (*n, *gives, *gets) = (*n + times, bytes(*gives, row.gives), bytes(*gets, row.gets));
    })?;
    let line = |(link, n, gives, gets): (BinaryName, usize, u64, u64)| listed(vec![format!("{link} ×{n}"), format!("gives {}", size(gives)), format!("gets {}", size(gets))]);
    Ok(if all.is_empty() { vec![vec!["no communication".to_string()]] } else { all.into_iter().map(line).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{InstrId, Name};
    use test_case::test_case;

    /// Columns of rows: `load`, or the name of a line.
    fn order(cols: &[&str]) -> Vec<String> {
        let entry = |s: &str| {
            let about = if s == "load" { About::Loads(0) } else { About::Lines(InstrRef { section: None, binary: BinaryName::new("chip").unwrap(), id: InstrId { name: Name::new(s).unwrap(), layer: None } }, s.to_string()) };
            Entry { about, label: s.to_string(), texts: vec![vec!["x".to_string()]], apart: false }
        };
        let cols: Vec<_> = cols.iter().map(|c| Col { head: String::new(), rows: c.split(' ').map(entry).collect() }).collect();
        table(&cols, 6, 1).into_iter().skip(1).collect()
    }

    #[test_case(&["load e1 ar1", "load ar1 e2"] => vec!["load  x  x", "e1    x  ·", "ar1   x  x", "e2    ·  x"]; "what both do is one row")]
    #[test_case(&["mv1 load", "load e1 mv1"] => vec!["load  ·  x", "e1    ·  x", "mv1   x  x", "load  x  ·"]; "a value is sent before it arrives")]
    #[test_case(&["ar1 ar2", "ar2 ar1"] => vec!["ar1   x  ·", "ar2   x  x", "ar1   ·  x"]; "another order does not stop it")]
    fn rows_in_common(cols: &[&str]) -> Vec<String> {
        order(cols)
    }

    #[test_case(&[vec![0, 1], vec![2, 3]], false => "among 0 1, 2 3"; "groups")]
    #[test_case(&[vec![4, 0, 1, 2]], true => "4→0-2"; "one to several")]
    #[test_case(&[vec![0, 5], vec![1, 6], vec![2, 7], vec![3, 8], vec![4, 9]], true => "0→5 1→6 2→7 3→8 … 5 in all"; "many")]
    fn who_with_whom(groups: &[Vec<usize>], message: bool) -> String {
        partners(groups, message).join(" ")
    }
}
