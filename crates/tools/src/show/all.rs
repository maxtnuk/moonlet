//! All devices: a column for every program that differs, with every communication and what is computed between two of them.

use super::fold::Fold;
use super::row::{at_once, rounds, Device, Inside, Row};
use crate::text::{at, listed, ranges, size, value, width, wrap};
use super::{moment, name, Shown};
use crate::error::Error;
use moonlet::ops::Kind;
use moonlet::{counted, InstrRef, Name, Placed};
use moonlet_split::DeviceProgram;

/// The least width of a column. Columns that do not fit beside the others go below them.
const COLUMN: usize = 30;
const GROUPS: usize = 4;

/// Two programs share a row if this is the same.
#[derive(PartialEq, Clone)]
enum About {
    /// With the label, because one program can repeat what another one does once.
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

impl Entry {
    /// At most `w` wide.
    fn lines(&self, w: usize) -> Vec<String> {
        let one = self.texts.iter().map(|t| t.join(" ")).collect::<Vec<_>>().join("  ");
        if width(&one) <= w { vec![one] } else { self.texts.iter().flat_map(|t| wrap("", t.iter().cloned(), 2, w)).collect() }
    }
}

impl Shown {
    /// At most `w` wide, if the names allow it.
    pub fn all(&self, w: usize) -> Result<Vec<String>, Error> {
        let n = self.devices.len();
        let same = match (n, self.programs.len()) {
            (1, _) => "1 device".to_string(),
            (_, 1) => format!("{n} devices, all do the same"),
            (_, k) => format!("{n} devices, {k} different programs"),
        };
        let mut out = vec![format!("{}: {same}", self.file)];
        let cols = self.programs.keys().map(|p| self.column(p.as_str())).collect::<Result<Vec<_>, _>>()?;
        let label = cols.iter().flat_map(|c| &c.rows).map(|r| width(&r.label)).max().unwrap_or(0) + 2;
        let beside = (w.saturating_sub(label) + 2) / (COLUMN + 2);
        for some in cols.chunks(beside.max(1)) {
            out.push(String::new());
            out.extend(table(some, label, (w.saturating_sub(label) + 2) / some.len() - 2));
        }
        Ok(out)
    }

    /// The column of the devices with this program.
    fn column(&self, program: &str) -> Result<DeviceColumn<'_>, Error> {
        let p = &self.programs.iter().find(|(n, _)| n.as_str() == program).expect("one of them").1;
        let devices = self.devices.iter().filter(|d| d.program.as_str() == program).map(|d| Device::new(d, p)).collect::<Result<Vec<_>, _>>()?;
        let first = &devices[0];
        let fold = Fold::new(p);
        let mut c = DeviceColumn { head: head(p, &devices), section: p.section.as_ref(), ..DeviceColumn::default() };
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
        c.rows.push(Entry { about: About::Links, label: "in all".to_string(), texts: first.totals()?, apart: true });

        c.rows.extend(self.memories(p, &devices)?);
        Ok(c)
    }

    /// The most that is in each memory of the devices, which all have the program `p`.
    fn memories(&self, p: &DeviceProgram, devices: &[Device]) -> Result<Vec<Entry>, Error> {
        let filled = self.filled(p)?;
        let uses = filled.of(devices[0].local);
        Ok(uses.iter().enumerate().map(|(m, u)| {
            // devices that do the same can share a memory with some that do not
            let others = if u.devices > 1 { devices.iter().map(|d| filled.of(d.local).swap_remove(m)).collect() } else { vec![] };
            let most = others.iter().chain([u]).max_by_key(|u| u.bytes.get(u.most)).expect("there is one");
            let bytes = size(most.bytes.get(most.most).copied().unwrap_or(0));
            let bytes = u.memory.map_or(bytes.clone(), |l| format!("{bytes} of {}", size(l.bytes())));
            let at = moment(&filled, most.most).map_or(vec![], |l| vec![format!("at {l}")]);
            let of = if u.devices > 1 { vec![format!("for {} devices", u.devices)] } else { vec![] };
            Entry { about: About::Memory(m), label: u.memory.map_or("held".to_string(), |l| l.name.to_string()), texts: vec![listed([vec![bytes], at, of].concat())], apart: false }
        }).collect())
    }
}

/// The head of a column, as in `devices 0 1 (node:0)`, with the coordinates that all of them have.
fn head(p: &DeviceProgram, devices: &[Device]) -> String {
    let numbers: Vec<usize> = devices.iter().map(|d| d.line.device).collect();
    let shared = devices.iter().fold(devices[0].line.clone(), |mut a, d| {
        a.coords.retain(|c| d.line.coords.contains(c));
        a
    });
    let what = name(&shared, p);
    format!("{} {}{}", if numbers.len() == 1 { "device" } else { "devices" }, ranges(&numbers), if what.is_empty() { what } else { format!(" ({what})") })
}

fn table(cols: &[DeviceColumn], label: usize, w: usize) -> Vec<String> {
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
                    cells.push(r.lines(w));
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

/// The column whose next row no other one has further below. If all wait for each other, the first.
///
/// ```text
/// e1    x  ·     The second column begins with ar1, which the first one still has below e1. So e1 comes first,
/// ar1   x  x     and ar1 is one row for both.
/// e2    ·  x
/// ```
fn next(left: &[&[Entry]]) -> Option<usize> {
    let alone = |r: &Entry| matches!(r.about, About::Loads(_) | About::Returns);
    let waits = |r: &Entry| !alone(r) && left.iter().any(|rest| rest.iter().skip(1).any(|o| o.about == r.about) && rest[0].about != r.about);
    let mut some = left.iter().enumerate().filter_map(|(k, rest)| Some((k, rest.first()?)));
    let first = some.clone().next()?.0;
    Some(some.find(|(_, r)| !waits(r)).map_or(first, |(k, _)| k))
}

fn loads(p: &Placed) -> bool {
    matches!(p.instr.op.kind(), Kind::Load { .. })
}

/// A line that communicates with nobody. A [`Row`] cannot be kept: in a loop, it borrows what the round carries.
struct Alone {
    id: InstrRef,
    op: String,
    loads: bool,
    bytes: Vec<u64>,
}

#[derive(Default)]
struct DeviceColumn<'a> {
    head: String,
    rows: Vec<Entry>,
    run: Vec<Alone>,
    loads: usize,
    indent: String,
    /// Lines of two loops can have the same name.
    path: String,
    section: Option<&'a Name>,
}

impl DeviceColumn<'_> {
    fn row(&mut self, about: About, label: String, texts: Vec<Vec<String>>) {
        self.rows.push(Entry { about, label: format!("{}{label}", self.indent), texts, apart: false });
    }

    /// `first` is the first of the lines.
    fn lines(&mut self, first: InstrRef, label: String, texts: Vec<Vec<String>>) {
        self.row(About::Lines(first, format!("{}{label}", self.path)), label, texts);
    }

    /// `groups` are those of all devices in the column.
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
        let bytes = if row.message() || row.gives == row.holds { vec![size(row.gives.max(row.holds))] } else { vec![format!("gives {}", size(row.gives)), format!("holds {}", size(row.holds))] };
        let shapes = row.values.iter().map(|v| v.shape.clone());
        self.lines(id, name, vec![vec![row.op.to_string(), values], listed(shapes.chain(bytes).collect()), [partners(&different, row.message()), row.order().into_iter().collect()].concat()]);
    }

    /// Nothing if `p` is no loop. `around` is `None` for the program.
    fn body(&mut self, devices: &[Device], p: &Placed, around: Option<&Inside>) -> Result<(), Error> {
        let Some((rounds, body)) = rounds(p) else { return Ok(()) };
        let name = |p: &Placed| p.at_in(self.section);
        let ids: Vec<InstrRef> = body.lines.iter().map(name).collect();
        let id = name(p);
        self.flush();
        let makes = p.instr.outs().map(|o| value(&o.name, None)).collect::<Vec<_>>().join(", ");
        self.lines(id, format!("{} = 0..{}", rounds.name, rounds.count - 1), vec![[vec![counted(rounds.count, "time") + ","], at_once(rounds).map(|n| n + ",").into_iter().collect(), vec![format!("for {makes}:")]].concat()]);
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

    /// Lines that communicate with nobody are one row.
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

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{BinaryName, InstrId, Name};
    use test_case::test_case;

    fn order(cols: &[&str]) -> Vec<String> {
        let entry = |s: &str| {
            let about = if s == "load" { About::Loads(0) } else { About::Lines(InstrRef { section: None, binary: BinaryName::new("chip").unwrap(), id: InstrId { name: Name::new(s).unwrap(), layer: None } }, s.to_string()) };
            Entry { about, label: s.to_string(), texts: vec![vec!["x".to_string()]], apart: false }
        };
        let cols: Vec<_> = cols.iter().map(|c| DeviceColumn { rows: c.split(' ').map(entry).collect(), ..DeviceColumn::default() }).collect();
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
