//! The logs of a run in the form that the page draws, without a plan.
//!
//! ```text
//! rank 0: mm at f.py:3 → cells 0..8 of value 5         one line of the page, mm, on both ranks
//! rank 1: mm at f.py:3 → cells 8..16 of value 5        one value of the page, of which each has a piece
//! rank 1: mm at f.py:3 → cells of value 7              … or two values, if they are not known to be the same one
//! ```
//!
//! Steps are put together by where they are in the program, and that says nothing about cells: only the numbers of `moonlet_follow::seen` do.

use super::json::{Axis, Clock, Devices, Does, Found, Has, Level, Line, Plan, Run, Value};
use super::modules::Modules;
use super::paths::without_folders;
use super::ran;
use super::{html, Error, MOST};
use moonlet::counted;
use moonlet_follow::seen::{Along, Cells, Held, Seen, Step};
use moonlet_follow::trace::Times;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// A step of a rank: the rank, and the number of the step.
pub(super) type At = (usize, usize);

/// One page for a run, from what its logs say, and from traces if there are times. `file` is what the page calls it.
///
/// ```
/// let log = "moonlet recording 1\nrank 0 of 1\ninput x %0:float32[2]&0\naten::silu(self=%0) -> %1:float32[2]&1 @ f.py:3\nresult %1 @ f.py:4\nfinished\n";
/// let seen = moonlet_follow::seen::seen(&[("rank0.rec".into(), log.into())], &|_, _, _| None).unwrap();
/// assert!(moonlet_view::run("my-run", &seen, None).unwrap().contains("What stands out"));
/// ```
pub fn run(file: &str, seen: &Seen, times: Option<&Times>) -> Result<String, Error> {
    let lines = lines(seen);
    let modules = Modules::of(&seen.modules);
    if lines.len() > MOST {
        return Err(Error::LongRun { lines: lines.len(), most: MOST });
    }
    let ranks = seen.steps.len();
    let clock = |id, spans: Vec<Vec<Span>>| {
        let spans = spans.into_iter().map(|own| own.into_iter().map(|(a, b, ranks)| (a, b, Devices(ranks))).collect()).collect();
        Clock { id, speeds: None, overlap: true, hidden: None, exposed: None, spans, filled: None, kinds: None }
    };
    let ran = times.map(|t| ran::Drawn::of(t, &seen.steps));
    let mut clocks = vec![clock("order", spans(&lines, &seen.steps))];
    clocks.extend(ran.iter().map(|ran| clock("trace", lines.iter().map(|l| ran.line(&l.steps)).collect())));
    let mut drawn = Drawn { steps: &seen.steps, values: vec![], shares: vec![], places: HashMap::new(), named: HashMap::new() };
    let made: Vec<Vec<usize>> = lines.iter().map(|l| drawn.made(l)).collect();
    let makers: HashMap<usize, usize> = made.iter().enumerate().flat_map(|(k, all)| all.iter().map(move |v| (*v, k))).collect();
    let mut returns = vec![];
    for (r, steps) in seen.steps.iter().enumerate() {
        steps.iter().filter(|s| s.what == RESULT).for_each(|s| drawn.reads(r, s, &mut returns));
    }
    let mut called: HashMap<String, usize> = HashMap::new();
    let mut json: Vec<Line> = vec![];
    for (l, makes) in lines.iter().zip(made) {
        let step = drawn.step(l.steps[0]);
        let mut reads = vec![];
        l.steps.iter().for_each(|(r, k)| drawn.reads(*r, &seen.steps[*r][*k], &mut reads));
        let after: BTreeSet<usize> = reads.iter().filter_map(|v| makers.get(v)).filter(|k| !lines[**k].is_load(&seen.steps)).copied().collect();
        let op = op(step);
        let within = modules.around(l.steps.iter().filter_map(|(r, k)| Some((*r, seen.steps[*r][*k].module?))));
        let name = if step.place.is_empty() { op.to_string() } else { format!("{} {op}", step.place) };
        let nth = called.entry(name.clone()).or_default();
        *nth += 1;
        let (does, lane) = match &step.shared {
            _ if l.is_load(&seen.steps) => (Does::Load, RANK),
            Some(_) => (Does::Comm, LINK),
            None => (Does::Compute, RANK),
        };
        json.push(Line {
            at: if *nth > 1 { format!("{name} ({nth})") } else { name },
            rounds: vec![],
            lane: lane.into(),
            text: [step.what.as_str(), step.place.as_str()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join(" @ "),
            op,
            does,
            level: step.shared.as_ref().map(|_| RANK),
            order: None,
            operands: vec![],
            layer: within.and_then(|k| modules.layer(k)),
            within,
            piece: None,
            after: after.into_iter().collect(),
            devices: Devices(l.steps.iter().map(|s| s.0).collect()),
            group: l.group,
            bytes: l.steps.iter().map(|at| drawn.bytes(*at)).max().unwrap_or(0),
            muls: None,
            reads,
            makes,
            why: None,
            r#loop: None,
            other: None,
        });
    }
    let open = drawn.shares.iter().filter(|has| has.iter().any(|h| h.unknown.is_some())).count();
    let mut unsaid = seen.unsaid.clone();
    if open > 0 {
        unsaid.push(format!("where the cells of {open} of the {} are in a whole one. These have a question mark, and only what a rank has is drawn", counted(drawn.values.len(), "value")));
    }
    let types: BTreeSet<&str> = seen.steps.iter().flatten().flat_map(|s| &s.makes).filter(|h| h.bytes().is_none()).map(|h| h.dtype.as_str()).collect();
    if !types.is_empty() {
        unsaid.push(format!("how many bytes the tensors of {} have: they count as 0", types.into_iter().collect::<Vec<_>>().join(", ")));
    }
    unsaid.push(match times {
        None => "when anything began or ended: the recording has the order and no times",
        Some(_) => "whether the program waits where nothing is computed: the time between two operations is also that of Python",
    }.into());
    let plan = Plan {
        file,
        name: file.to_string(),
        own: None,
        levels: vec![Level { name: RANK, count: ranks, link: Some(LINK), bw: None, shape: "switch" }],
        pairs: vec![],
        top: Some("the run".into()),
        program: None,
        digits: BTreeMap::from([(RANK.to_string(), (1, ranks))]),
        along: None,
        returns,
        shares: drawn.shares,
        values: drawn.values,
        lines: json,
        clocks: &clocks,
        measured: None,
        speeds_by: None,
        run: Some(Run { found: found(seen, &lines), unsaid, trace: ran.map(|r| r.said), modules: modules.calls }),
        memories: None,
    };
    let plans = [plan];
    let json = serde_json::to_string(&plans).expect("texts and numbers can be JSON");
    Ok(html::document(&plans, &json).into_string())
}

const RANK: &str = "rank";
const LINK: &str = "c10d";
const RESULT: &str = "result";

/// Steps of several ranks that are one line of the page.
#[derive(Debug, Clone, PartialEq)]
struct Together {
    /// Of a collective, one group after the other.
    steps: Vec<At>,
    /// How many of them did it with each other.
    group: usize,
}

impl Together {
    fn is_load(&self, steps: &[Vec<Step>]) -> bool {
        let (r, k) = self.steps[0];
        is_load(&steps[r][k])
    }
}

fn is_load(s: &Step) -> bool {
    s.what.is_empty() || s.what.starts_with("input ")
}

/// `aten::mm` → `mm`
fn op(s: &Step) -> &str {
    match &s.shared {
        // the page has a sign and words for a sum, which would be wrong for a maximum
        Some(shared) => if shared.name == "all_reduce sum" { "all_reduce" } else { &shared.name },
        None if s.what.is_empty() => "not in the recording",
        None => s.what.rsplit("::").next().unwrap_or(&s.what),
    }
}

/// The lines of the page, such that each stands after those before it on every rank.
fn lines(seen: &Seen) -> Vec<Together> {
    let steps = &seen.steps;
    let all = together(seen);
    let line_of: HashMap<At, usize> = all.iter().enumerate().flat_map(|(n, l)| l.steps.iter().map(move |at| (*at, n))).collect();
    let (mut next, mut done, mut order) = (vec![0; steps.len()], vec![false; all.len()], vec![]);
    loop {
        for (r, own) in steps.iter().enumerate() {
            // the result is no line
            while next[r] < own.len() && line_of.get(&(r, next[r])).is_none_or(|n| done[*n]) {
                next[r] += 1;
            }
        }
        let heads: Vec<usize> = next.iter().enumerate().filter_map(|(r, k)| line_of.get(&(r, *k)).copied()).collect();
        let ready = heads.iter().find(|n| all[**n].steps.iter().all(|(r, k)| next[*r] == *k));
        // ranks that did the same in another order never have it next at the same time
        let Some(n) = ready.or(heads.first()) else { break };
        done[*n] = true;
        order.push(all[*n].clone());
    }
    order
}

/// What ranks did at the same place of the program, in the same module, for the same time is one line. Of collectives, only those that really met are.
fn together(seen: &Seen) -> Vec<Together> {
    let steps = &seen.steps;
    let mut met: BTreeMap<usize, Vec<At>> = BTreeMap::new();
    let mut same: BTreeMap<(&str, &str, &str, &str, usize), Vec<At>> = BTreeMap::new();
    for (r, own) in steps.iter().enumerate() {
        let mut times: HashMap<_, usize> = HashMap::new();
        for (k, s) in own.iter().enumerate().filter(|(_, s)| s.what != RESULT) {
            let module = s.module.map_or("", |m| &seen.modules[r][m].name);
            let key = (s.what.as_str(), s.place.as_str(), op(s), module);
            let nth = times.entry(key).or_default();
            same.entry((key.0, key.1, key.2, key.3, *nth)).or_default().push((r, k));
            *nth += 1;
            if let Some(m) = s.shared.as_ref().and_then(|x| x.meeting) {
                met.entry(m).or_default().push((r, k));
            }
        }
    }
    let shared = |at: &At| steps[at.0][at.1].shared.as_ref();
    let meeting = |at: &At| shared(at).and_then(|x| x.meeting);
    for all in met.values_mut() {
        all.sort_by_key(|at| shared(at).and_then(|x| x.ranks.iter().position(|r| *r == at.0)));
    }
    let (mut out, mut seen) = (vec![], BTreeSet::new());
    for all in same.into_values() {
        if shared(&all[0]).is_none() {
            out.push(Together { steps: all, group: 1 });
            continue;
        }
        let groups: BTreeSet<Option<usize>> = all.iter().map(meeting).collect();
        let whole: Option<Vec<&Vec<At>>> = groups.iter().map(|m| met.get(m.as_ref()?)).collect();
        // several groups at once, such as a sum in each row of a mesh
        let alike = whole.filter(|w| w.iter().all(|g| g.len() == w[0].len()) && w.iter().flat_map(|g| *g).all(|at| all.contains(at)));
        if let Some(w) = alike {
            out.push(Together { group: w[0].len(), steps: w.into_iter().flatten().copied().collect() });
            continue;
        }
        for at in &all {
            match meeting(at) {
                Some(m) if !seen.insert(m) => {}
                Some(m) => out.push(Together { group: met[&m].len(), steps: met[&m].clone() }),
                None => out.push(Together { steps: vec![*at], group: 1 }),
            }
        }
    }
    out
}

/// What stands out, with the lines where it is.
fn found(seen: &Seen, lines: &[Together]) -> Vec<Found> {
    let line = |(r, k): &At| {
        let steps = &seen.steps[*r];
        let mut k = *k;
        // a result is no line and a view has no bar, so the one that made the cells stands for them
        while let step = steps.get(k)? && (step.what == RESULT || !step.makes.is_empty() && step.makes.iter().all(|h| h.is_view)) && let Some((maker, _)) = step.reads.first() {
            k = *maker;
        }
        lines.iter().position(|l| l.steps.contains(&(*r, k)))
    };
    seen.found.iter().map(|f| {
        let all: BTreeSet<usize> = f.steps.iter().filter_map(line).collect();
        let place = if f.place.is_empty() { String::new() } else { format!("{}: ", f.place) };
        let ranks: Vec<String> = f.ranks.iter().map(|r| r.to_string()).collect();
        let text = format!("{place}{} (rank{} {})", without_folders(&f.text), if ranks.len() > 1 { "s" } else { "" }, ranks.join(" "));
        Found { text, given: f.given.clone(), line: all.first().copied(), lines: all.into_iter().collect() }
    }).collect()
}

/// Begin, end, and the ranks with these times.
pub(super) type Span = (f64, f64, Vec<usize>);

/// When each line is, if all but inputs and views take one step. A collective begins when the last rank of its group has come, and for each rank
/// it lasts until that one has waited for it.
fn spans(lines: &[Together], steps: &[Vec<Step>]) -> Vec<Vec<Span>> {
    let mut now = vec![0.0f64; steps.len()];
    let mut out: Vec<Vec<Span>> = vec![];
    // of each rank: how many steps it had begun when it had waited, and the span, by its line and its place there
    let mut open: Vec<Vec<(usize, usize, usize)>> = vec![vec![]; steps.len()];
    let settle = |waits: &mut Vec<(usize, usize, usize)>, now: &mut f64, out: &mut [Vec<Span>], k: usize| {
        waits.retain(|(done, line, at)| {
            if *done <= k {
                let span = &mut out[*line][*at];
                span.1 = span.1.max(*now);
                *now = span.1;
            }
            *done > k
        });
    };
    for (n, l) in lines.iter().enumerate() {
        l.steps.iter().for_each(|(r, k)| settle(&mut open[*r], &mut now[*r], &mut out, *k));
        let mut own: Vec<Span> = vec![];
        for team in l.steps.chunks(l.group) {
            let start = team.iter().map(|(r, _)| now[*r]).fold(0.0, f64::max);
            for (r, k) in team {
                let step = &steps[*r][*k];
                if is_load(step) {
                    own.push((0.0, 0.0, vec![*r]));
                } else if let Some(shared) = &step.shared {
                    open[*r].extend(shared.done.map(|done| (done, n, own.len())));
                    own.push((start, start + 1.0, vec![*r]));
                } else {
                    let long = if !step.makes.is_empty() && step.makes.iter().all(|h| h.is_view) { 0.0 } else { 1.0 };
                    own.push((now[*r], now[*r] + long, vec![*r]));
                    now[*r] += long;
                }
            }
        }
        out.push(own);
    }
    (0..steps.len()).for_each(|r| settle(&mut open[r], &mut now[r], &mut out, usize::MAX));
    out.into_iter().map(alike).collect()
}

/// Ranks with the same times are said together.
fn alike(all: Vec<Span>) -> Vec<Span> {
    let mut out: Vec<Span> = vec![];
    for (a, b, ranks) in all {
        match out.iter_mut().find(|s| (s.0, s.1) == (a, b)) {
            Some(s) => s.2.extend(ranks),
            None => out.push((a, b, ranks)),
        }
    }
    out
}

/// What must be the same for two ranks to have cells of one value on the page.
#[derive(PartialEq)]
struct Kind {
    dtype: String,
    axes: Vec<Axis>,
    /// The number of the value, and the entries of the axes that no dimension has. `None` if nobody knows where the cells are.
    placed: Option<(usize, Vec<Along>)>,
}

impl Kind {
    fn of(h: &Held, name: &str) -> Kind {
        let axis = |name: String, size: usize| Axis { name, size: Some(size), actual: Some(size), bound: false, over: vec![], window: None };
        let along = h.cells.as_ref().ok().and_then(|c| c.along.as_ref());
        let named = |a: &Along| format!("{}{}", if a.axes.is_empty() { "one".into() } else { a.axes.join("·") }, if a.step > 1 { format!(" by {}", a.step) } else { String::new() });
        let placed = h.cells.as_ref().ok().filter(|c| c.unplaced.is_none() && c.along.is_some()).map(|c| (c.value, c.at.clone()));
        let axes = h.shape.iter().enumerate().map(|(k, n)| match along {
            Some(all) => axis(named(&all[k]), if placed.is_some() { all[k].of } else { *n }),
            None => axis(format!("{name}.{k}"), *n),
        });
        Kind { dtype: h.dtype.clone(), axes: axes.collect(), placed }
    }
}

struct Drawn<'a> {
    steps: &'a [Vec<Step>],
    values: Vec<Value>,
    /// For each of `values`.
    shares: Vec<Vec<Has>>,
    /// The value of each result of a step.
    places: HashMap<(At, usize), usize>,
    /// How many lines with this name there were.
    named: HashMap<String, usize>,
}

impl<'a> Drawn<'a> {
    fn step(&self, (r, k): At) -> &'a Step {
        &self.steps[r][k]
    }

    fn reads(&self, r: usize, step: &Step, out: &mut Vec<usize>) {
        for (maker, which) in &step.reads {
            let v = self.places[&((r, *maker), *which)];
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }

    /// What a rank sends, or else what it makes.
    fn bytes(&self, at: At) -> u64 {
        let s = self.step(at);
        if s.shared.is_some() { s.reads.iter().map(|(k, j)| all(&self.steps[at.0][*k].makes[*j])).sum() } else { s.makes.iter().map(size).sum() }
    }

    /// The values that a line makes.
    fn made(&mut self, l: &Together) -> Vec<usize> {
        let first = self.step(l.steps[0]);
        let most = l.steps.iter().map(|at| self.step(*at).makes.len()).max().unwrap_or(0);
        if let Some((name, done)) = self.source(l.steps[0]) {
            let nth = |j: usize| if most > 1 { format!("{done}[{j}]") } else { done.clone() };
            return (0..most).flat_map(|j| self.one(l, j, &format!("{name} ({})", nth(j)), Some((name.clone(), nth(j))))).collect();
        }
        let base = first.what.strip_prefix("input ").map_or_else(|| if first.what.is_empty() { "unnamed".into() } else { op(first).trim_matches('_').replace(' ', "_") }, String::from);
        let nth = self.named.entry(base.clone()).or_default();
        *nth += 1;
        let base = if *nth > 1 || !first.what.starts_with("input ") { format!("{base}.{nth}") } else { base };
        (0..most).flat_map(|j| self.one(l, j, &if most > 1 { format!("{base}[{j}]") } else { base.clone() }, None)).collect()
    }

    /// Of a view: the name of the value that has the memory, and what was done to it.
    fn source(&self, at: At) -> Option<(String, String)> {
        let s = self.step(at);
        let (maker, which) = s.reads.first()?;
        if is_load(s) || s.shared.is_some() || s.makes.is_empty() || s.makes.iter().any(|h| !h.is_view) {
            return None;
        }
        let from = &self.values[*self.places.get(&((at.0, *maker), *which))?];
        Some(match &from.view {
            Some((name, done)) => (name.clone(), format!("{done}, {}", op(s))),
            None => (from.name.clone(), op(s).to_string()),
        })
    }

    /// The values that are the result `j` of a line: one if the ranks have cells of the same value.
    fn one(&mut self, l: &Together, j: usize, name: &str, view: Option<(String, String)>) -> Vec<usize> {
        let mut kinds: Vec<(Kind, Vec<At>)> = vec![];
        for at in &l.steps {
            let Some(h) = self.step(*at).makes.get(j) else { continue };
            let kind = Kind::of(h, name);
            match kinds.iter_mut().find(|k| k.0 == kind) {
                Some(k) => k.1.push(*at),
                None => kinds.push((kind, vec![*at])),
            }
        }
        let many = kinds.len() > 1;
        kinds.into_iter().map(|(kind, all)| {
            let id = self.values.len();
            let ranks: Vec<String> = all.iter().map(|at| at.0.to_string()).collect();
            let (value, has) = self.value(if many { format!("{name} of rank {}", ranks.join(" ")) } else { name.to_string() }, kind, &all, j, view.clone());
            self.values.push(value);
            self.shares.push(has);
            self.places.extend(all.iter().map(|at| ((*at, j), id)));
            id
        }).collect()
    }

    fn value(&self, name: String, kind: Kind, all: &[At], j: usize, view: Option<(String, String)>) -> (Value, Vec<Has>) {
        // ranks with the same cells of the same value are together, wherever these cells are
        let mut has: Vec<(Option<&Cells>, Has)> = vec![];
        for at in all {
            let h = &self.step(*at).makes[j];
            let cells = h.cells.as_ref().ok();
            match has.iter_mut().find(|x| cells.is_some() && x.0 == cells && x.1.bytes == size(h)) {
                Some(x) => x.1.devices.0.push(at.0),
                None => has.push((cells, self.has(at.0, h))),
            }
        }
        let sizes: Vec<String> = kind.axes.iter().map(|a| format!("{}:{}", a.name, a.size.unwrap_or(0))).collect();
        let at: String = kind.placed.iter().flat_map(|p| &p.1).map(|a| format!(", {} {} of {}", a.axes.join("·"), a.start, a.of)).collect();
        let whole = kind.placed.as_ref().and_then(|_| {
            let first = &self.step(all[0]).makes[j];
            Held { shape: kind.axes.iter().map(|a| a.size.unwrap_or(0)).collect(), ..first.clone() }.bytes()
        });
        let value = Value {
            name,
            rounds: vec![],
            later: None,
            ty: format!("{{{}}} {}{at}{}", sizes.join(", "), kind.dtype, if kind.placed.is_none() { " on one rank" } else { "" }),
            bytes: whole.map(|n| n as u64),
            axes: kind.axes,
            memory: None,
            over: vec![],
            state: None,
            has: self.shares.len(),
            number: kind.placed.map(|p| p.0),
            view,
        };
        (value, has.into_iter().map(|x| x.1).collect())
    }

    fn has(&self, rank: usize, h: &Held) -> Has {
        let bytes = size(h);
        let (cells, part, unknown) = match &h.cells {
            Err(why) => (None, None, Some(why.clone())),
            Ok(c) => match (&c.unplaced, &c.along) {
                // that the ranks have parts of the same sum is not known either
                (Some(why), _) => (None, None, Some(why.clone())),
                (_, None) => (None, None, Some("they are not in one row".into())),
                (_, Some(all)) => (Some(all.iter().zip(&h.shape).map(|(a, n)| (a.start, a.start + n)).collect()), c.part, (c.is_part && c.part.is_none()).then(|| "a part of a sum, which is divided in several ways".into())),
            },
        };
        Has { devices: Devices(vec![rank]), cells, part, bytes, unknown }
    }
}

/// 0 for a view, which has no memory of its own, and for a type of which the size is not known. The page says that there are such.
fn size(h: &Held) -> u64 {
    if h.is_view { 0 } else { all(h) }
}

fn all(h: &Held) -> u64 {
    h.bytes().unwrap_or(0) as u64
}
