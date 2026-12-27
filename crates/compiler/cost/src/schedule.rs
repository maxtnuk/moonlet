//! When every instruction of a plan would run on every device: one after the other, or with computing and communicating at the same time.
//!
//! ```text
//! chip:m1      ████            compute lane of a device
//! chip:m2          ████
//! nvswitch:ar1     ██████      lane of nvswitch: 4 of the 6 are hidden behind m2
//! chip:m3                ██    waits for ar1
//! ```
//!
//! Nothing is reordered: every lane takes its lines in the order of the file, so all devices communicate in the same order.

use crate::{CostModel, ComputeFacts, CommFacts, Fact, NoTime, Seconds, Work};
use std::collections::HashMap;
use std::fmt::{self, Display, Formatter};

#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// Until the last device is done, if each does one line after the other, as the executor of Moonlet does without `--overlap`.
    pub one_by_one: Seconds,
    /// With a lane for computing on each device, and one for each kind of link.
    pub overlapped: Seconds,
    /// The part of the time of communication, from 0 to 1, in which the device computes too. `None` if nothing is communicated.
    pub hidden: Option<f64>,
    /// In the order of the file.
    pub exposed: Vec<Exposed>,
}

/// A communication in which a device does not compute all the time.
#[derive(Debug, Clone, PartialEq)]
pub struct Exposed {
    pub at: String,
    /// The number of its fact.
    pub line: usize,
    /// The time in which it does not compute, on the device where that is longest.
    pub seconds: Seconds,
    /// What this device computes next, and what that waits for if it is not this communication. `None` if nothing is left to compute.
    pub next: Option<(String, Option<String>)>,
    /// A later line that could be computed instead, if the lines had another order.
    pub meanwhile: Option<String>,
}

impl Display for Exposed {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match &self.next {
            None => write!(f, "nothing is left to compute")?,
            Some((next, None)) => write!(f, "{next}, which is computed next, waits for it")?,
            Some((next, Some(on))) => write!(f, "{next}, which is computed next, waits for {on}")?,
        }
        self.meanwhile.iter().try_for_each(|m| write!(f, "; {m} could be computed meanwhile, but is a later line"))
    }
}

/// A model for a program whose inputs are on the devices already, as in every run but the first: a `load` takes no time.
pub struct Loaded<M>(pub M);

impl<M: CostModel> CostModel for Loaded<M> {
    fn compute_time(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        if f.kind == "load" { Ok(0.0) } else { self.0.compute_time(f) }
    }
    fn communication_time(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        self.0.communication_time(f)
    }
}

/// By the number of the line, then by that of the device. A device that does not take part has NaN.
#[derive(Debug, Clone)]
pub struct Times {
    pub start: Vec<Vec<Seconds>>,
    pub end: Vec<Vec<Seconds>>,
}

impl Times {
    /// `overlap`: a device has a lane for computing and one for each kind of link, and else one for all.
    pub fn new(facts: &[Fact], seconds: &[Seconds], overlap: bool) -> Times {
        let lane = if overlap { lanes(facts) } else { vec![0; facts.len()] };
        run(facts, seconds, count(facts), |i| lane[i], if overlap { (0..facts.len()).collect() } else { by_rounds(facts) })
    }

    /// As if a device could do any number of lines at once: each begins as soon as all that it waits for is over. Those that begin together do not wait for
    /// each other, and nothing here does them together: [`Times::new`] has what runs.
    ///
    /// ```text
    /// q   x · W_q              0-1        of three products of x, none waits for another one
    /// k   x · W_k              0-1
    /// v   x · W_v              0-1
    /// s   q · k   after q, k   1-2
    /// ```
    pub fn by_waits(facts: &[Fact], seconds: &[Seconds]) -> Times {
        run(facts, seconds, count(facts), |i| i, (0..facts.len()).collect())
    }

    /// If layers are on different devices, a line can run at several times.
    pub fn spans(&self, line: usize) -> Vec<Span> {
        let mut all: Vec<Span> = vec![];
        for (device, (&start, &end)) in self.start[line].iter().zip(&self.end[line]).enumerate().filter(|(_, (_, end))| !end.is_nan()) {
            match all.iter_mut().find(|s| (s.start, s.end) == (start, end)) {
                Some(s) => s.devices.push(device),
                None => all.push(Span { devices: vec![device], start, end }),
            }
        }
        all
    }

    pub fn last(&self) -> Seconds {
        self.end.iter().flatten().copied().fold(0.0, f64::max)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub devices: Vec<usize>,
    pub start: Seconds,
    pub end: Seconds,
}

fn count(facts: &[Fact]) -> usize {
    facts.iter().flat_map(|f| &f.devices).max().map_or(0, |d| d + 1)
}

/// The lane of each fact: 0 for computing, and one more for each kind of link.
fn lanes(facts: &[Fact]) -> Vec<usize> {
    let mut links: Vec<&str> = vec![];
    facts.iter().map(|f| {
        let Work::Comm(_) = f.work else { return 0 };
        1 + links.iter().position(|l| *l == f.binary).unwrap_or_else(|| {
            links.push(&f.binary);
            links.len() - 1
        })
    }).collect()
}

/// The lines with one round of a loop after the other. The facts of a loop with `ahead` are in the order in which its rounds overlap.
fn by_rounds(facts: &[Fact]) -> Vec<usize> {
    let mut first: HashMap<&str, usize> = HashMap::new();
    let mut order: Vec<usize> = (0..facts.len()).collect();
    // the rounds of a loop inside of another one are in order already
    order.sort_by_cached_key(|i| facts[*i].rounds.first().map_or((*i, 0, 0), |r| (*first.entry(&r.of).or_insert(*i), r.number, r.line)));
    order
}

fn run(facts: &[Fact], seconds: &[Seconds], devices: usize, lane: impl Fn(usize) -> usize, order: Vec<usize>) -> Times {
    let nobody = || vec![vec![f64::NAN; devices]; facts.len()];
    let mut t = Times { start: nobody(), end: nobody() };
    let mut free: HashMap<(usize, usize), Seconds> = HashMap::new();
    // a line comes after those that it waits for. If there is only one lane, those that come later are only of other rounds, and it need not wait
    for i in order {
        let f = &facts[i];
        let lane = lane(i);
        for group in f.devices.chunks(f.together()) {
            // those that communicate begin together. `max` leaves out the devices that did not take part in a line before
            let ready = |d: usize| f.after.iter().map(|a| t.end[*a][d]).fold(free.get(&(d, lane)).copied().unwrap_or(0.0), f64::max);
            let start = group.iter().map(|d| ready(*d)).fold(0.0, f64::max);
            for d in group {
                (t.start[i][*d], t.end[i][*d]) = (start, start + seconds[i]);
                free.insert((*d, lane), start + seconds[i]);
            }
        }
    }
    t
}

/// The devices of a group begin a communication together, and each device only waits for what it does itself. What two lanes do to each
/// other is not covered: sharing the memory, or a link that two kinds of communication cross.
pub fn schedule(facts: &[Fact], seconds: &[Seconds]) -> Schedule {
    let (devices, lane) = (count(facts), lanes(facts));
    let one_by_one = Times::new(facts, seconds, false).last();
    let t = run(facts, seconds, devices, |i| lane[i], (0..facts.len()).collect());
    let computed: Vec<Vec<usize>> = (0..devices).map(|d| (0..facts.len()).filter(|i| lane[*i] == 0 && !t.end[*i][d].is_nan()).collect()).collect();
    let (mut all, mut open, mut exposed) = (0.0, 0.0, vec![]);
    for i in (0..facts.len()).filter(|i| lane[*i] > 0) {
        let mut worst: Option<(Seconds, usize, Seconds)> = None;
        for &d in &facts[i].devices {
            let (gap, first) = uncovered(&t, &computed[d], d, t.start[i][d], t.end[i][d]);
            all += seconds[i];
            // a gap this small comes from the rounding of the sums
            if gap <= 1e-9 * t.end[i][d] {
                continue;
            }
            open += gap;
            if worst.is_none_or(|(g, ..)| gap > g) {
                worst = Some((gap, d, first));
            }
        }
        if let Some((gap, d, first)) = worst {
            exposed.push(why(facts, seconds, &t, &computed[d], d, i, first, gap));
        }
    }
    Schedule { one_by_one, overlapped: t.last(), hidden: (all > 0.0).then(|| (1.0 - open / all).clamp(0.0, 1.0)), exposed }
}

/// (for how long the device does not compute between `from` and `to`, from when on)
fn uncovered(t: &Times, computed: &[usize], d: usize, from: Seconds, to: Seconds) -> (Seconds, Seconds) {
    let (mut now, mut gap, mut first) = (from, 0.0, None);
    for &c in &computed[computed.partition_point(|c| t.end[*c][d] <= from)..] {
        if now >= to {
            break;
        }
        let idle = t.start[c][d].min(to) - now;
        if idle > 0.0 {
            gap += idle;
            first = first.or(Some(now));
        }
        now = now.max(t.end[c][d]);
    }
    if now < to {
        gap += to - now;
        first = first.or(Some(now));
    }
    (gap, first.unwrap_or(from))
}

/// `first`: from when on it does not compute. `comm`: the line in which it communicates then.
#[allow(clippy::too_many_arguments)]
fn why(facts: &[Fact], seconds: &[Seconds], t: &Times, computed: &[usize], d: usize, comm: usize, first: Seconds, gap: Seconds) -> Exposed {
    let left = &computed[computed.partition_point(|c| t.end[*c][d] <= first)..];
    let at = |i: usize| facts[i].name();
    let next = left.first().map(|n| {
        let on = facts[*n].after.iter().copied().filter(|a| !t.end[*a][d].is_nan()).max_by(|a, b| t.end[*a][d].total_cmp(&t.end[*b][d]));
        (at(*n), on.filter(|on| *on != comm).map(at))
    });
    // this never finds the line that is computed next, because that one waits. One that takes no time, such as a load, would hide nothing
    let can = |c: &&usize| seconds[**c] > 0.0 && !facts[**c].after.iter().any(|a| t.end[*a][d] > first);
    Exposed { at: facts[comm].at.clone(), line: comm, seconds: gap, next, meanwhile: left.iter().find(can).map(|c| at(*c)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts;
    use moonlet::System;
    use test_case::test_case;

    /// A device communicates from 2 to 8, and computes at these times.
    #[test_case(&[(0.0, 3.0), (4.0, 6.0)] => (3.0, 3.0); "in between and at the end")]
    #[test_case(&[(5.0, 9.0)] => (3.0, 2.0); "at the beginning")]
    #[test_case(&[(0.0, 1.0), (1.0, 9.0)] => (0.0, 2.0); "never")]
    #[test_case(&[(0.0, 2.0), (8.0, 9.0)] => (6.0, 2.0); "all the time")]
    fn time_without_computing(computed: &[(Seconds, Seconds)]) -> (Seconds, Seconds) {
        let (start, end) = computed.iter().map(|(a, b)| (vec![*a], vec![*b])).unzip();
        uncovered(&Times { start, end }, &(0..computed.len()).collect::<Vec<_>>(), 0, 2.0, 8.0)
    }

    const NODE: &str = "  level node = chip × 2  nvswitch bw=900\n";

    /// Each line takes the seconds after the `|`.
    fn planned(levels: &str, lines: &str, result: &str) -> Schedule {
        let (all, seconds) = counted(levels, lines, result);
        schedule(&all, &seconds)
    }

    fn counted(levels: &str, lines: &str, result: &str) -> (Vec<Fact>, Vec<Seconds>) {
        let (text, seconds): (Vec<&str>, Vec<Seconds>) = lines.lines().map(|l| l.rsplit_once(" | ").unwrap()).map(|(l, s)| (l, s.parse::<f64>().unwrap())).unzip();
        let text = format!(r#"topology
  level chip device
{levels}
program
{}
  return {result}
"#, text.join("\n"));
        let all = facts(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap_or_else(|e| panic!("{e}\n{text}"));
        (all, seconds)
    }

    fn said(s: &Schedule) -> String {
        let exposed: String = s.exposed.iter().map(|e| format!("|{} {}: {e}", e.at, e.seconds)).collect();
        format!("{} {} {:?}{exposed}", s.one_by_one, s.overlapped, s.hidden)
    }

    /// A sum, what needs it (`e3`), and what does not (`e2`), in this order or the other one.
    fn one_sum(sum: &str, first: &str, second: &str) -> Schedule {
        let line = |l: &str| match l.split_once(' ').unwrap() {
            ("needs", s) => format!("  chip:e3: silu s[h] → u : {{h:4}} f64 ^  after(nvswitch:ar1) | {s}"),
            (_, s) => format!("  chip:e2: silu x[h] → v : {{h:4}} f64 ^  after(chip:ld1) | {s}"),
        };
        planned(NODE, &format!(
            "  chip:ld1: load x ← ext → x : {{h:4}} f64 ^ | 0
  chip:ld2: load y ← ext → y : {{t:4/chip, h:4}} f64 | 0
  chip:e1: sum y[t/chip, h] over=t → s.p : {{h:4}} f64 +chip  after(chip:ld2) | 1
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {{h:4}} f64 ^  after(chip:e1) | {sum}
{}
{}
  chip:e4: add u[h], v[h] → w : {{h:4}} f64 ^  after(chip:e2, chip:e3) | 1", line(first), line(second)), "w")
    }

    #[test_case("4", "other 4", "needs 2" => "12 8 Some(1.0)"; "all of it is hidden")]
    #[test_case("4", "other 3", "needs 2" => "11 8 Some(0.75)|nvswitch:ar1 1: chip:e3, which is computed next, waits for it"; "a part of it")]
    #[test_case("4", "other 9", "needs 2" => "17 13 Some(1.0)"; "computing takes longer")]
    #[test_case("4", "needs 2", "other 4" => "12 12 Some(0.0)|nvswitch:ar1 4: chip:e3, which is computed next, waits for it; chip:e2 could be computed meanwhile, but is a later line"; "the line that needs it stands first")]
    #[test_case("4", "needs 2", "other 0" => "8 8 Some(0.0)|nvswitch:ar1 4: chip:e3, which is computed next, waits for it"; "the other one takes no time")]
    fn a_sum(sum: &str, first: &str, second: &str) -> String {
        said(&one_sum(sum, first, second))
    }

    #[test]
    fn nothing_is_left() {
        let lines = "  chip:ld1: load y ← ext → y : {t:4/chip, h:4} f64 | 0
  chip:e1: sum y[t/chip, h] over=t → s.p : {h:4} f64 +chip  after(chip:ld1) | 1
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {h:4} f64 ^  after(chip:e1) | 2";
        assert_eq!(said(&planned(NODE, lines, "s")), "3 3 Some(0.0)|nvswitch:ar1 2: nothing is left to compute");
        assert_eq!(said(&planned(NODE, &lines.lines().take(2).collect::<Vec<_>>().join("\n"), "y")), "1 1 None");
    }

    /// Two layers on two nodes. Node 1 has work of its own (`e2`), and waits for what node 0 sends.
    #[test]
    fn nodes_that_do_different_things() {
        let levels = "  level node = chip × 1  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n";
        let lines = |own: f64| format!("  chip:ld1: load x ← ext → x : {{h:4}} f64 ^chip @node:0 | 0
  chip:ld2: load z ← ext → z : {{h:4}} f64 ^chip @node:1 | 0
  chip:e1: silu x[h] → a : {{h:4}} f64 ^chip @node:0  after(chip:ld1) | 3
  ib:sd1: send a group=node from=0 to=1 → b : {{h:4}} f64 ^chip @node:1  after(chip:e1) | 4
  chip:e2: silu z[h] → c : {{h:4}} f64 ^chip @node:1  after(chip:ld2) | {own}
  chip:e3: add b[h], c[h] → d : {{h:4}} f64 ^chip @node:1  after(ib:sd1, chip:e2) | 1");
        // Node 1 computes e2 from 0 to 5, and e3 from 7. Node 0 has nothing to do while it sends, and node 1 for 2 of the 4 seconds
        assert_eq!(said(&planned(levels, &lines(5.0), "d")), "13 8 Some(0.25)|ib:sd1 4: nothing is left to compute");
        // now it is the longer one
        assert_eq!(planned(levels, &lines(9.0), "d").overlapped, 10.0);
    }

    /// Chip 0 of each node has something to compute before the last line, and chip 1 has not.
    #[test_case(true => "[0, 1, 2, 3] 0-0|[0, 1, 2, 3] 0-4|[0, 2] 0-3|[0, 2] 3-5 [1, 3] 0-2"; "overlapped")]
    #[test_case(false => "[0, 1, 2, 3] 0-0|[0, 1, 2, 3] 0-4|[0, 2] 4-7|[0, 2] 7-9 [1, 3] 4-6"; "one line after the other")]
    fn devices_that_run_a_line_at_other_times(overlap: bool) -> String {
        let levels = "  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n";
        let lines = "  chip:ld1: load x ← ext → x : {t:4/node, h:4} f64 ^chip | 0
  ib:ag1: all_gather x group=node axis=t order=[0 1] → b : {t:4, h:4} f64 ^  after(chip:ld1) | 4
  chip:e1: silu x[t/node, h] → a : {t:4/node, h:4} f64 @chip:0  after(chip:ld1) | 3
  chip:e2: silu x[t/node, h] → c : {t:4/node, h:4} f64 ^chip  after(chip:ld1) | 2";
        let (all, seconds) = counted(levels, lines, "c");
        let times = Times::new(&all, &seconds, overlap);
        let line = |k| times.spans(k).iter().map(|s| format!("{:?} {}-{}", s.devices, s.start, s.end)).collect::<Vec<_>>().join(" ");
        (0..all.len()).map(line).collect::<Vec<_>>().join("|")
    }

    /// `e1`, `e2` and the gathering of another value begin together, and what needs two of them comes after the later one.
    #[test_case(NODE, "  chip:ld1: load x ← ext → x : {h:4} f64 ^ | 0
  chip:ld2: load y ← ext → y : {h:4/chip} f64 | 0
  nvswitch:ag1: all_gather y group=chip axis=h order=[0 1] → c : {h:4} f64 ^  after(chip:ld2) | 1
  chip:e1: silu x[h] → a : {h:4} f64 ^  after(chip:ld1) | 1
  chip:e2: silu x[h] → b : {h:4} f64 ^  after(chip:ld1) | 1
  chip:e3: silu b[h] → d : {h:4} f64 ^  after(chip:e2) | 1
  chip:e4: add a[h], d[h] → e : {h:4} f64 ^  after(chip:e1, chip:e3) | 1" => "ld1 0, ld2 0, ag1 0, e1 0, e2 0, e3 1, e4 2"; "the lines of one device")]
    #[test_case("  level node = chip × 1  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n", "  chip:ld1: load x ← ext → x : {h:4} f64 ^chip @node:0 | 0
  chip:ld2: load z ← ext → z : {h:4} f64 ^chip @node:1 | 0
  chip:e1: silu x[h] → a : {h:4} f64 ^chip @node:0  after(chip:ld1) | 1
  ib:sd1: send a group=node from=0 to=1 → b : {h:4} f64 ^chip @node:1  after(chip:e1) | 1
  chip:e2: silu z[h] → c : {h:4} f64 ^chip @node:1  after(chip:ld2) | 1
  chip:e3: add b[h], c[h] → e : {h:4} f64 ^chip @node:1  after(ib:sd1, chip:e2) | 1" => "ld1 0, ld2 0, e1 0, sd1 1, e2 0, e3 2"; "what another device sends")]
    fn first_steps(levels: &str, lines: &str) -> String {
        let (all, seconds) = counted(levels, lines, "e");
        begins(&all, &Times::by_waits(&all, &seconds))
    }

    /// The rounds of a loop still come one after the other, unless it has `ahead`.
    #[test_case("" => "ld1 0, ag1 0, e1₀ 3, ag2₀ 4, e2₀ 6, e1₁ 7, ag2₁ 8, e2₁ 10, e1₂ 11, ag2₂ 12, e2₂ 14, e3 15, ag3 16"; "round by round")]
    #[test_case(" ahead=1" => "ld1 0, ag1 0, e1₀ 3, ag2₀ 4, e1₁ 4, ag2₁ 6, e2₀ 6, e1₂ 7, ag2₂ 8, e2₁ 8, e2₂ 10, e3 11, ag3 12"; "two at a time")]
    fn first_steps_of_rounds(ahead: &str) -> String {
        let (all, seconds) = looped(ahead);
        begins(&all, &Times::by_waits(&all, &seconds))
    }

    /// On the first device that does it.
    fn begins(all: &[Fact], times: &Times) -> String {
        let round = |f: &Fact| f.rounds.first().map_or("", |r| ["₀", "₁", "₂"][r.number]);
        all.iter().enumerate().map(|(k, f)| format!("{}{} {}", f.at.split_once(':').unwrap().1, round(f), times.spans(k)[0].start)).collect::<Vec<_>>().join(", ")
    }

    /// Both kinds of links are busy at the same time. Neither is hidden, because nothing is computed meanwhile.
    #[test]
    fn every_kind_of_link_has_a_lane() {
        let levels = "  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n";
        let lines = "  chip:ld1: load x ← ext → x : {t:4/chip} f64 ^node | 0
  nvswitch:ag1: all_gather x group=chip axis=t order=[0 1] → a : {t:4} f64 ^  after(chip:ld1) | 3
  chip:ld2: load y ← ext → y : {t:4/node} f64 ^chip | 0
  ib:ag2: all_gather y group=node axis=t order=[0 1] → b : {t:4} f64 ^  after(chip:ld2) | 5
  chip:e1: add a[t], b[t] → c : {t:4} f64 ^  after(nvswitch:ag1, ib:ag2) | 1";
        let waits = "chip:e1, which is computed next, waits for";
        assert_eq!(said(&planned(levels, lines, "c")), format!("9 6 Some(0.0)|nvswitch:ag1 3: {waits} ib:ag2|ib:ag2 5: {waits} it"));
    }

    /// A loop whose rounds compute for 1 second, communicate for 2, and compute for 1, between two sums that have nothing to do with it.
    fn looped(ahead: &str) -> (Vec<Fact>, Vec<Seconds>) {
        let text = format!("topology
  level chip device
{NODE}
program
  chip:ld1: load x ← ext → x : {{t:6, h:4/chip}} f64
  nvswitch:ag1: all_gather x group=chip axis=h order=[0 1] → a : {{t:6, h:4}} f64 ^  after(chip:ld1)
  chip:lp1: loop i:3{ahead} → y : {{t:6, h:4}} f64 ^  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → p : {{t:6/i, h:4/chip}} f64
    nvswitch:ag2: all_gather p group=chip axis=h order=[0 1] → q : {{t:6/i, h:4}} f64 ^  after(chip:e1)
    chip:e2: silu q[t/i, h] → r : {{t:6/i, h:4}} f64 ^  after(nvswitch:ag2)
    yield r
  chip:e3: silu x[t, h/chip] → c : {{t:6, h:4/chip}} f64  after(chip:ld1)
  nvswitch:ag3: all_gather c group=chip axis=h order=[0 1] → b : {{t:6, h:4}} f64 ^  after(chip:e3)
  return a, b, y
");
        let all = facts(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        let seconds = all.iter().map(|f| match f.at.as_str() { "chip:ld1" => 0.0, "nvswitch:ag1" => 3.0, "nvswitch:ag2" => 2.0, _ => 1.0 }).collect();
        (all, seconds)
    }

    /// The loop begins when the first sum is over, because it needs the lane.
    #[test_case("", true => "ld1 0-0, ag1 0-3, e1₀ 3-4, ag2₀ 4-6, e2₀ 6-7, e1₁ 7-8, ag2₁ 8-10, e2₁ 10-11, e1₂ 11-12, ag2₂ 12-14, e2₂ 14-15, e3 15-16, ag3 16-17"; "round by round")]
    #[test_case(" ahead=1", true => "ld1 0-0, ag1 0-3, e1₀ 3-4, ag2₀ 4-6, e1₁ 4-5, ag2₁ 6-8, e2₀ 6-7, e1₂ 7-8, ag2₂ 8-10, e2₁ 8-9, e2₂ 10-11, e3 11-12, ag3 12-13"; "two at a time")]
    #[test_case(" ahead=2", true => "ld1 0-0, ag1 0-3, e1₀ 3-4, ag2₀ 4-6, e1₁ 4-5, ag2₁ 6-8, e2₀ 6-7, e1₂ 7-8, ag2₂ 8-10, e2₁ 8-9, e2₂ 10-11, e3 11-12, ag3 12-13"; "more do not help")]
    #[test_case(" ahead=1", false => "ld1 0-0, ag1 0-3, e1₀ 3-4, ag2₀ 4-6, e1₁ 7-8, ag2₁ 8-10, e2₀ 6-7, e1₂ 11-12, ag2₂ 12-14, e2₁ 10-11, e2₂ 14-15, e3 15-16, ag3 16-17"; "one line after the other")]
    fn rounds(ahead: &str, overlap: bool) -> String {
        let (all, seconds) = looped(ahead);
        let times = Times::new(&all, &seconds, overlap);
        let line = |(k, f): (usize, &Fact)| {
            let round = f.rounds.first().map_or("", |r| ["₀", "₁", "₂"][r.number]);
            format!("{}{round} {}-{}", f.at.split_once(':').unwrap().1, times.start[k][0], times.end[k][0])
        };
        all.iter().enumerate().map(line).collect::<Vec<_>>().join(", ")
    }

    /// While ag2 of round 0 is on its way, e1 of round 1 takes one of its two seconds.
    #[test]
    fn what_rounds_hide() {
        let (all, seconds) = looped(" ahead=1");
        let s = schedule(&all, &seconds);
        // ag1 0 of 3, ag2 1 of 2 and 2 of 2 and 1 of 2, ag3 0 of 1
        assert_eq!((s.one_by_one, s.overlapped, s.hidden), (17.0, 13.0, Some(0.4)));
        let said: Vec<String> = s.exposed.iter().map(|e| format!("{} {}: {e}", all[e.line].name(), e.seconds)).collect();
        assert_eq!(said, [
            "nvswitch:ag1 3: chip:e1 in round 0, which is computed next, waits for it",
            "nvswitch:ag2 in round 0 1: chip:e2 in round 0, which is computed next, waits for it",
            "nvswitch:ag2 in round 2 1: chip:e2 in round 2, which is computed next, waits for it",
            "nvswitch:ag3 1: nothing is left to compute",
        ]);
    }
}
