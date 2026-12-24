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

/// What [`schedule`] finds.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// Until the last device is done, if each does one line after the other. This is what the executor of Moonlet does without `--overlap`.
    pub one_by_one: Seconds,
    /// The same if a device computes and communicates at the same time: it has a lane for computing, and one for each kind of link.
    pub overlapped: Seconds,
    /// The part of the time of communication, from 0 to 1, in which the device computes too. `None` if nothing is communicated.
    pub hidden: Option<f64>,
    /// The communication that is not hidden, or only in part, in the order of the file.
    pub exposed: Vec<Exposed>,
}

/// A communication in which a device does not compute all the time.
#[derive(Debug, Clone, PartialEq)]
pub struct Exposed {
    pub at: String,
    /// The time in which it does not compute, on the device where that is longest.
    pub seconds: Seconds,
    /// The next line that this device computes, and the one that it waits for. `None` if nothing is left to compute.
    pub next: Option<(String, String)>,
    /// A later line that could be computed instead, if the lines had another order.
    pub meanwhile: Option<String>,
}

/// Why it is not hidden.
impl Display for Exposed {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match &self.next {
            None => write!(f, "nothing is left to compute")?,
            Some((next, on)) if *on == self.at => write!(f, "{next}, which is computed next, waits for it")?,
            Some((next, on)) => write!(f, "{next}, which is computed next, waits for {on}")?,
        }
        self.meanwhile.iter().try_for_each(|m| write!(f, "; {m} could be computed meanwhile, but is a later line"))
    }
}

/// A model for a program whose inputs are on the devices already, as in every run but the first: a `load` takes no time.
pub struct Loaded<M>(pub M);

impl<M: CostModel> CostModel for Loaded<M> {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        if f.kind == "load" { Ok(0.0) } else { self.0.compute(f) }
    }
    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        self.0.comm(f)
    }
}

/// When every line begins and ends: by the number of the line, then by that of the device. A device that does not take part has NaN.
#[derive(Debug, Clone)]
pub struct Times {
    pub start: Vec<Vec<Seconds>>,
    pub end: Vec<Vec<Seconds>>,
}

impl Times {
    /// When the lines run, from the seconds that each takes: one after the other, or with a lane for computing and one for each kind of link.
    pub fn new(facts: &[Fact], seconds: &[Seconds], overlap: bool) -> Times {
        let lane = if overlap { lanes(facts) } else { vec![0; facts.len()] };
        run(facts, seconds, count(facts), |i| lane[i])
    }

    /// When the line with this number runs, and on which devices. If layers are on different devices, there can be several times.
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

    /// When the last device is done.
    pub fn last(&self) -> Seconds {
        self.end.iter().flatten().copied().fold(0.0, f64::max)
    }
}

/// The devices that begin a line together and end it together.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub devices: Vec<usize>,
    pub start: Seconds,
    pub end: Seconds,
}

/// The number of devices that do anything.
fn count(facts: &[Fact]) -> usize {
    facts.iter().flat_map(|f| &f.devices).max().map_or(0, |d| d + 1)
}

/// The number of the lane of every line. 0 is for computing.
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

/// Gives every line to its lane. `lane` is the number of the lane on each of its devices.
fn run(facts: &[Fact], seconds: &[Seconds], devices: usize, lane: impl Fn(usize) -> usize) -> Times {
    let nobody = || vec![vec![f64::NAN; devices]; facts.len()];
    let mut t = Times { start: nobody(), end: nobody() };
    let mut free: HashMap<(usize, usize), Seconds> = HashMap::new();
    // in the order of a file, a line comes after those that it waits for
    for (i, f) in facts.iter().enumerate() {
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

/// When the lines of a plan run, from the seconds that each takes.
///
/// The devices of a group begin a communication together, and each device only waits for what it does itself. What two lanes do to each
/// other is not covered: sharing the memory, or a link that two kinds of communication cross.
pub fn schedule(facts: &[Fact], seconds: &[Seconds]) -> Schedule {
    let (devices, lane) = (count(facts), lanes(facts));
    let one_by_one = Times::new(facts, seconds, false).last();
    let t = run(facts, seconds, devices, |i| lane[i]);
    // what each device computes, in this order
    let computed: Vec<Vec<usize>> = (0..devices).map(|d| (0..facts.len()).filter(|i| lane[*i] == 0 && !t.end[*i][d].is_nan()).collect()).collect();
    let (mut all, mut open, mut exposed) = (0.0, 0.0, vec![]);
    for i in (0..facts.len()).filter(|i| lane[*i] > 0) {
        let mut worst: Option<(Seconds, usize, Seconds)> = None;
        for &d in &facts[i].devices {
            let (gap, first) = uncovered(&t, &computed[d], d, t.start[i][d], t.end[i][d]);
            all += seconds[i];
            // less than the rounding of the sums is nothing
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

/// How long a device does not compute between two times, and when that begins.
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

/// Says what device `d` waits for, from the time `first` on, while it communicates in line `comm`.
#[allow(clippy::too_many_arguments)]
fn why(facts: &[Fact], seconds: &[Seconds], t: &Times, computed: &[usize], d: usize, comm: usize, first: Seconds, gap: Seconds) -> Exposed {
    let left = &computed[computed.partition_point(|c| t.end[*c][d] <= first)..];
    let at = |i: usize| facts[i].at.clone();
    let next = left.first().map(|n| {
        let on = facts[*n].after.iter().copied().filter(|a| !t.end[*a][d].is_nan()).max_by(|a, b| t.end[*a][d].total_cmp(&t.end[*b][d]));
        (at(*n), at(on.unwrap_or(comm)))
    });
    // the next line is none of them, because it waits. One that takes no time, such as a load, would hide nothing
    let can = |c: &&usize| seconds[**c] > 0.0 && !facts[**c].after.iter().any(|a| t.end[*a][d] > first);
    Exposed { at: at(comm), seconds: gap, next, meanwhile: left.iter().find(can).map(|c| at(*c)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts;
    use moonlet::System;
    use test_case::test_case;

    const NODE: &str = "  level node = chip × 2  nvswitch bw=900\n";

    /// Each line takes the seconds after the `|`.
    fn planned(levels: &str, lines: &str, result: &str) -> Schedule {
        let (all, seconds) = counted(levels, lines, result);
        schedule(&all, &seconds)
    }

    fn counted(levels: &str, lines: &str, result: &str) -> (Vec<Fact>, Vec<Seconds>) {
        let (text, seconds): (Vec<&str>, Vec<Seconds>) = lines.lines().map(|l| l.rsplit_once(" | ").unwrap()).map(|(l, s)| (l, s.parse::<f64>().unwrap())).unzip();
        let text = format!("topology\n  level chip device\n{levels}\nprogram\n{}\n  return {result}\n", text.join("\n"));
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
        let lines = |own: f64| format!("  chip:ld1: load x ← ext → x : {{h:4}} f64 @node:0 | 0
  chip:ld2: load z ← ext → z : {{h:4}} f64 @node:1 | 0
  chip:e1: silu x[h] → a : {{h:4}} f64 @node:0  after(chip:ld1) | 3
  ib:sd1: send a group=node from=0 to=1 → b : {{h:4}} f64 @node:1  after(chip:e1) | 4
  chip:e2: silu z[h] → c : {{h:4}} f64 @node:1  after(chip:ld2) | {own}
  chip:e3: add b[h], c[h] → d : {{h:4}} f64 @node:1  after(ib:sd1, chip:e2) | 1");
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

    /// Both kinds of links are busy at the same time, and one is hidden behind nothing.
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
}
