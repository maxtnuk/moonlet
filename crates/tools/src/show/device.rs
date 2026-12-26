use super::fold::{Block, Fold};
use super::row::{at_once, rounds, Device, Inside, Row};
use crate::text::{at, listed, ranges, size, sizes, some, value, wrap, Between, Column, Table};
use super::{fullest, name, Moments, Shown, NAMED};
use crate::error::Error;
use moonlet::ops::Kind;
use moonlet::verify::Use;
use moonlet::{counted, InstrRef, Placed, ValueName};
use std::collections::HashMap;

/// One result of a line.
struct Cells {
    id: String,
    op: String,
    from: String,
    makes: String,
    shape: String,
    bytes: u64,
    /// The bytes in each memory. `None` for a loop, which has the bytes of its lines.
    held: Option<Vec<u64>>,
}

impl Cells {
    /// One `Cells` for each value of the row. The number of a layer is written as the distance from `round`.
    fn of(row: &Row, id: String, from: String, round: Option<usize>, held: Option<Vec<u64>>) -> Vec<Cells> {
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
}

struct Rows<'a> {
    device: &'a Device<'a>,
    uses: &'a [Use<'a>],
    heads: &'a [String],
    moments: &'a Moments,
    rows: Vec<Cells>,
    between: Vec<(usize, Between)>,
}

impl Rows<'_> {
    fn between(&mut self, b: Between) {
        self.between.push((self.rows.len(), b));
    }

    /// The rows for the lines of a loop. Nothing if `p` is no loop. `path` leads to it, `around` is `None` for the program, and `makers` are the
    /// names of the lines that make the values there.
    fn body(&mut self, p: &Placed, around: Option<&Inside>, path: &[InstrRef], makers: &HashMap<&ValueName, String>) -> Result<(), Error> {
        let Some((rounds, body)) = rounds(p) else { return Ok(()) };
        let device = self.device;
        device.round(p, around, |inside| {
            let overlap = at_once(rounds).map(|n| format!("{n}: a round can begin before the ones before it are over"));
            for text in inside.passes(&p.instr).into_iter().chain(overlap) {
                self.between(Between::Under(text));
            }
            let steps = self.moments.steps(path);
            // for every round, what is in each memory at its steps
            let held: Vec<Vec<Vec<u64>>> = (0..rounds.count).map(|k| {
                let steps = self.moments.shown(path, Some(k));
                self.uses.iter().map(|u| steps.iter().map(|s| u.bytes[*s]).collect()).collect()
            }).collect();
            let alike = held.iter().all(|h| *h == held[0]);
            let bytes = match rounds.ahead {
                _ if alike => "the same bytes each time",
                0 => "with the bytes of round 0",
                _ => "with the most bytes of all rounds",
            };
            self.most_of_rounds(&held);
            let title = format!("{} = 0..{}", rounds.name, rounds.count - 1);
            let steps = if steps == 1 { "this step".to_string() } else { format!("these {steps} steps") };
            self.between(Between::Rule(format!("{title}: {steps} {}, {bytes}", counted(rounds.count, "time"))));

            let mut makers = makers.clone();
            if let Kind::Loop { carry, .. } = p.instr.op.kind() {
                makers.extend(carry.iter().map(|c| (&c.name, p.instr.id.to_string())));
            }
            makers.extend(body.lines.iter().flat_map(|l| l.instr.outs().map(|o| (&o.name, l.instr.id.to_string()))));
            for (n, l) in body.lines.iter().enumerate() {
                self.inner(l, inside, path, &makers)?;
                if is_loop(l) && n + 1 < body.lines.len() {
                    self.between(Between::Rule(format!("{title}, continued")));
                }
            }
            Ok(())
        }).unwrap_or(Ok(()))
    }

    /// For each memory that has not the same in every round. `held[round][memory]` has the bytes at each step.
    fn most_of_rounds(&mut self, held: &[Vec<Vec<u64>>]) {
        for (m, head) in self.heads.iter().enumerate() {
            let mut all: Vec<(u64, Vec<usize>)> = vec![];
            for (k, held) in held.iter().enumerate() {
                let most = held[m].iter().copied().max().unwrap_or(0);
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
    }

    /// A line in the loop at `path`.
    fn inner(&mut self, l: &Placed, inside: &Inside, path: &[InstrRef], makers: &HashMap<&ValueName, String>) -> Result<(), Error> {
        let path = [path, &[l.at_in(path[0].section.as_ref())]].concat();
        let row = self.device.inner(l, inside)?;
        let held = (!is_loop(l)).then(|| {
            let steps = self.moments.shown(&path, None);
            self.uses.iter().map(|u| steps.iter().map(|s| u.bytes[*s]).max().unwrap_or(0)).collect()
        });
        let from = l.instr.reads().into_iter().filter_map(|v| makers.get(v).cloned()).collect::<Vec<_>>().join(" ");
        self.rows.extend(Cells::of(&row, format!("{}{}", "  ".repeat(path.len() - 1), l.instr.id), from, None, held));
        for text in row.under(self.device.line.device) {
            self.between(Between::Under(text));
        }
        self.body(l, Some(inside), &path, makers)
    }

    /// The lines of the program, with those that repeat only once.
    fn steps(&mut self) -> Result<(), Error> {
        let (d, uses, moments) = (self.device, self.uses, self.moments);
        let steps = &d.program.steps;
        let held = |k: usize| uses.iter().map(|u| u.bytes[moments.first(&[steps[k].id()])]).collect::<Vec<_>>();
        let made = steps.iter().filter(|s| s.section == d.program.section).flat_map(|s| s.placed.instr.outs().map(|o| (&o.name, s.placed.instr.id.to_string())));
        let makers: HashMap<&ValueName, String> = made.collect();
        let fold = Fold::new(d.program);
        // single lines that are all repeated as often are one block
        let mut block: Option<(usize, usize)> = None;
        for p in fold.parts() {
            let round = fold.round(&p);
            let single = round.filter(|_| p.lines == 1).map(|r| (r, p.times));
            if block != single && block.is_some() {
                self.between(Between::Rule(String::new()));
            }
            if let Some(r) = round.filter(|_| single.is_none() || block != single) {
                let numbers = format!("l = {r}..{}", r + p.times - 1);
                self.between(Between::Rule(match single {
                    Some(_) => format!("{numbers}: each step {} times, then the next", p.times),
                    None => format!("{numbers}: these {} steps {} times{}", p.lines, p.times, p.changes(self.heads, held)),
                }));
            }
            block = single;
            for k in p.start..steps.len().min(p.start + p.lines) {
                // a single line fills the memories until its last round
                let held = held(if single.is_some() { k + p.times - 1 } else { k });
                self.step(&fold, &p, k, held, &makers)?;
            }
            if round.is_some() && single.is_none() {
                self.between(Between::Rule(String::new()));
            }
        }
        if block.is_some() {
            self.between(Between::Rule(String::new()));
        }
        Ok(())
    }

    /// Line `k` of the program, which is in the part `p`.
    fn step(&mut self, fold: &Fold, p: &Block, k: usize, held: Vec<u64>, makers: &HashMap<&ValueName, String>) -> Result<(), Error> {
        let (step, round) = (&self.device.program.steps[k], fold.round(p));
        let row = self.device.row(step)?;
        let id = &row.placed.instr.id;
        let held = (!is_loop(row.placed)).then_some(held);
        self.rows.extend(Cells::of(&row, format!("{}{}", id.name, at(&id.layer, round)), fold.from(p, k).join(" "), round, held));
        for text in row.under(self.device.line.device).into_iter().chain(fold.others(p, k)) {
            self.between(Between::Under(text));
        }
        if is_loop(row.placed) {
            self.body(row.placed, None, &[step.id()], makers)?;
            self.between(Between::Rule(String::new()));
        }
        Ok(())
    }

    fn table(self) -> Table {
        let Rows { rows, between, heads, .. } = self;
        let left = |head: &str, cell: fn(&Cells) -> &String| Column { head: head.to_string(), cells: rows.iter().map(|r| cell(r).clone()).collect(), right: false };
        let right = |head: &str, cells: Vec<u64>| Column { head: head.to_string(), cells: sizes(&cells), right: true };
        let mut columns = vec![left("step", |r| &r.id), left("", |r| &r.op), left("from", |r| &r.from), left("makes", |r| &r.makes), left("shape here(whole)", |r| &r.shape)];
        columns.push(right("bytes", rows.iter().map(|r| r.bytes).collect()));
        columns.extend(heads.iter().enumerate().map(|(m, head)| {
            let mut texts = sizes(&rows.iter().filter_map(|r| Some(r.held.as_ref()?[m])).collect::<Vec<_>>()).into_iter();
            let cells = rows.iter().map(|r| r.held.as_ref().and_then(|_| texts.next()).unwrap_or_default()).collect();
            Column { head: head.clone(), cells, right: true }
        }));
        Table { columns, between }
    }
}

/// As in `dram ×2` for a memory of two devices.
fn head(u: &Use) -> String {
    match (u.memory, u.devices) {
        (None, _) => "held".to_string(),
        (Some(m), 1) => m.name.to_string(),
        (Some(m), n) => format!("{} ×{n}", m.name),
    }
}

fn is_loop(p: &Placed) -> bool {
    rounds(p).is_some()
}

impl Shown {
    /// At most `w` wide, if the names allow it.
    pub fn device(&self, device: usize, w: usize) -> Result<Vec<String>, Error> {
        let line = self.devices.get(device).ok_or(Error::NoDevice { devices: self.devices.len() })?;
        let d = Device::new(line, &self.programs[&line.program])?;
        let same: Vec<usize> = self.devices.iter().filter(|o| o.program == line.program).map(|o| o.device).collect();
        let same = if same.len() > 1 { format!("the same on devices {}", ranges(&same)) } else { "on no other device".to_string() };
        // every round counts
        let mut count = 0;
        d.every(|row, times| count += if is_loop(row.placed) { 0 } else { times })?;
        let mut out = vec![format!("device {device}  {}      {}, {same}", name(line, d.program), counted(count, "step"))];
        let pieces = d.cells()?;
        if !pieces.is_empty() {
            out.extend(wrap("its cells:", listed(pieces), 4, w));
        }

        let filled = self.filled(d.program)?;
        let uses = filled.of(d.local);
        let moments = Moments::new(&filled);
        let heads: Vec<String> = uses.iter().map(head).collect();

        let mut all = Rows { device: &d, uses: &uses, heads: &heads, moments: &moments, rows: vec![], between: vec![] };
        all.steps()?;
        let mut table = all.table();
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
}
