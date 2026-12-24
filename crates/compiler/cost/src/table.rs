//! Markdown. All times are estimates.

use crate::{schedule, CostModel, Exposed, Fact, LinkUse, NoTime, Schedule, Seconds, Work};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Each with its name for the head of the table.
pub type Models<'a> = [(&'a str, &'a dyn CostModel)];

impl Work {
    pub fn time(&self, m: &dyn CostModel) -> Result<Seconds, NoTime> {
        match self {
            Work::Compute(c) => m.compute_time(c),
            Work::Comm(c) => m.communication_time(c),
        }
    }

    /// `matmul`, `all_reduce`, …
    pub fn kind(&self) -> &'static str {
        match self {
            Work::Compute(c) => c.kind,
            Work::Comm(c) => c.kind,
        }
    }

    /// From `read (B)` to `links crossed`. Empty: it does not apply to this kind of work. `—`: it is not known.
    fn cells(&self) -> [String; 5] {
        match self {
            Work::Compute(c) => {
                let muls = c.muls.map_or("—".to_string(), |n| n.to_string());
                [c.bytes_read.to_string(), c.bytes_written.to_string(), muls, String::new(), String::new()]
            }
            Work::Comm(c) => {
                let bw = |l: &LinkUse| l.bw.map_or("unknown bw".to_string(), |b| b.to_string());
                let links: Vec<_> = c.links.iter().map(|l| format!("{} {} ×{}", l.kind, bw(l), l.sharing)).collect();
                [c.bytes_in.to_string(), c.bytes_out.to_string(), String::new(), format!("{} devices × {}", c.group_size, c.groups), links.join(", ")]
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Sum {
    seconds: Seconds,
    known: usize,
    unknown: usize,
}

impl Sum {
    fn add(&mut self, t: &Result<Seconds, NoTime>) {
        match t {
            Ok(s) => {
                self.seconds += s;
                self.known += 1;
            }
            Err(_) => self.unknown += 1,
        }
    }

    fn show(&self) -> String {
        match (self.known, self.unknown) {
            (0, 0) => String::new(),
            (0, _) => "—".to_string(),
            (_, 0) => format!("{:.3e}", self.seconds),
            (_, n) => format!("{:.3e} (+ {n} without a time)", self.seconds),
        }
    }
}

fn row(cells: impl IntoIterator<Item = String>) -> String {
    format!("| {} |\n", cells.into_iter().collect::<Vec<_>>().join(" | "))
}

fn head(cells: Vec<String>) -> String {
    let line = row(cells.iter().map(|_| "---".to_string()));
    row(cells) + &line
}

pub fn instrs(file: &str, facts: &[Fact], models: &Models) -> String {
    let mut out = format!("## {file}\n\n");
    let mut names: Vec<String> = ["instruction", "kind", "read (B)", "written (B)", "multiplications", "groups", "links crossed"].map(String::from).to_vec();
    names.extend(models.iter().map(|(n, _)| format!("{n} estimate (s)")));
    out += &head(names);
    let mut sums = vec![Sum::default(); models.len()];
    let mut why: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut times: Vec<Vec<Seconds>> = vec![vec![]; models.len()];
    // a line of a loop has the same facts in every round, so it has one row
    let mut rounds: HashMap<&str, usize> = HashMap::new();
    facts.iter().filter(|f| !f.rounds.is_empty()).for_each(|f| *rounds.entry(&f.at).or_default() += 1);
    let mut shown = HashSet::new();
    for f in facts {
        let name = rounds.get(f.at.as_str()).map_or(f.at.clone(), |n| format!("{} ×{n}", f.at));
        let mut cells = vec![name, f.work.kind().to_string()];
        cells.extend(f.work.cells());
        for (i, (_, m)) in models.iter().enumerate() {
            let t = f.work.time(*m);
            sums[i].add(&t);
            cells.push(match t {
                Ok(s) => {
                    times[i].push(s);
                    format!("{s:.3e}")
                }
                Err(e) => {
                    *why.entry((i, e.to_string())).or_default() += 1;
                    "—".to_string()
                }
            });
        }
        if f.rounds.is_empty() || shown.insert(&f.at) {
            out += &row(cells);
        }
    }
    let mut last = vec![String::new(); 7];
    last[0] = "total".to_string();
    last.extend(sums.iter().map(Sum::show));
    out += &row(last);
    out += "\nLinks are written `kind bandwidth(GB/s in one direction) ×number of groups sharing it`. Totals add up the estimates of single instructions; they are not the running time. What overlaps is only told if every instruction has a time.\n";
    if !rounds.is_empty() {
        out += "`×8` after an instruction: it is in a loop and done 8 times. The row is for one of them, and the total has all.\n";
    }
    for ((i, e), n) in why {
        out += &format!("- {}: {} without a time: {e}\n", models[i].0, moonlet::counted(n, "instruction"));
    }
    for ((name, _), times) in models.iter().zip(&times).filter(|(_, t)| t.len() == facts.len()) {
        out += &overlap(name, facts, &schedule(facts, times));
    }
    out
}

fn overlap(model: &str, facts: &[Fact], s: &Schedule) -> String {
    let hidden = s.hidden.map_or("nothing is communicated".to_string(), |h| format!("{:.0} % of the communication is hidden behind computing", h * 100.0));
    let mut out = format!("- {model}: {:.3e} s with one line after the other, {:.3e} s if computing and communicating overlap: {hidden}\n", s.one_by_one, s.overlapped);
    // one entry for all rounds of a line, or a loop of 100 rounds would say the same 100 times
    let mut lines: Vec<Vec<&Exposed>> = vec![];
    for e in &s.exposed {
        match lines.iter_mut().find(|l| !facts[e.line].rounds.is_empty() && l[0].at == e.at) {
            Some(l) => l.push(e),
            None => lines.push(vec![e]),
        }
    }
    for l in lines {
        let most = l.iter().fold(l[0], |a, b| if b.seconds > a.seconds { *b } else { a });
        let all: Seconds = l.iter().map(|e| e.seconds).sum();
        out += &match l.len() {
            1 => format!("  - {}: {all:.3e} s not hidden: {most}\n", facts[most.line].name()),
            n => format!("  - {} in {n} rounds: {all:.3e} s not hidden, most of it in round {}: {most}\n", most.at, facts[most.line].numbers()),
        };
    }
    out
}

/// For each file, the number of instructions and the sum of each model.
type Counted = Vec<(usize, Vec<Sum>)>;

/// For each binary and kind of instruction, and for all.
fn counted(files: &[(String, Vec<Fact>)], models: &Models) -> (BTreeMap<(String, &'static str), Counted>, Counted) {
    let mut rows = BTreeMap::new();
    let empty = vec![(0, vec![Sum::default(); models.len()]); files.len()];
    let mut total = empty.clone();
    for (k, (_, facts)) in files.iter().enumerate() {
        for f in facts {
            let r = rows.entry((f.binary.clone(), f.work.kind())).or_insert_with(|| empty.clone());
            for (n, sums) in [&mut r[k], &mut total[k]] {
                *n += 1;
                sums.iter_mut().zip(models).for_each(|(s, (_, m))| s.add(&f.work.time(*m)));
            }
        }
    }
    (rows, total)
}

/// Side by side, for each binary and kind of instruction.
pub fn compare(files: &[(String, Vec<Fact>)], models: &Models) -> String {
    let (rows, total) = counted(files, models);
    let mut out = String::from("## Comparison\n\n");
    for (k, (name, _)) in files.iter().enumerate() {
        out += &format!("- ({}) {name}\n", k + 1);
    }
    let mut names = vec!["binary".to_string(), "kind".to_string()];
    names.extend((1..=files.len()).map(|k| format!("({k}) count")));
    for (m, _) in models {
        names.extend((1..=files.len()).map(|k| format!("({k}) {m} estimate (s)")));
    }
    out += "\n";
    out += &head(names);
    let mut line = |a: &str, b: &str, r: &Counted| {
        let mut cells = vec![a.to_string(), b.to_string()];
        cells.extend(r.iter().map(|(n, _)| n.to_string()));
        for m in 0..models.len() {
            cells.extend(r.iter().map(|(_, s)| s[m].show()));
        }
        out += &row(cells);
    };
    for ((binary, kind), r) in &rows {
        line(binary, kind, r);
    }
    line("total", "", &total);
    out
}
