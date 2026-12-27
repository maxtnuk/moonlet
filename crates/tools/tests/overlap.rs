//! A device that computes while it communicates: the same bits as line by line, in whatever order the messages come, and no device that waits for ever.

mod common;
#[path = "common/wires.rs"]
mod wires;

use common::*;
use moonlet::verify::{busiest, Queued};
use moonlet::OpDef;
use moonlet_cpu::Cpu;
use moonlet_runtime::{Device, Kernels, Ready, Reason, Tensor, Transport, Watch};
use moonlet_split::DeviceProgram;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Condvar, Mutex};
use std::time::Duration;
use test_case::test_case;
use wires::{Wire, Wires};

type Pieces = Vec<Result<Vec<Tensor>, Reason>>;

/// Runs the programs `runs` times with the same lanes. Gives the results of the last run.
fn overlapped(programs: &[DeviceProgram], backend: &(dyn Device + Sync), inputs: &Path, runs: usize) -> Pieces {
    on_threads(programs, |device, connect| over(&programs[device], device, backend, inputs, &mut connect()?, runs))
}

fn over(program: &DeviceProgram, device: usize, backend: &dyn Device, inputs: &Path, net: &mut dyn Transport, runs: usize) -> Result<Vec<Tensor>, Reason> {
    let ready = Ready::new(program, device, backend, inputs)?;
    let lanes = ready.lanes(net)?;
    for _ in 1..runs {
        ready.overlapped(net, &lanes, &mut ())?;
    }
    Ok(ready.overlapped(net, &lanes, &mut ())?)
}

fn on_wires(programs: &[DeviceProgram], wires: &Wires, f: impl Fn(usize, &mut Wire) -> Result<Vec<Tensor>, Reason> + Sync) -> Pieces {
    std::thread::scope(|s| {
        let f = &f;
        let all: Vec<_> = (0..programs.len()).map(|d| s.spawn(move || f(d, &mut wires.end(d)))).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

#[track_caller]
fn same(want: &Pieces, got: &Pieces, what: &str) {
    for (d, (a, b)) in want.iter().zip(got).enumerate() {
        let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap_or_else(|e| panic!("device {d}: {e}\n{what}")));
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.same_bits(b)), "device {d}: {a:?} {b:?}\n{what}");
    }
}

const WHOLE: &str = "{a:4, b:8} f32 ^";

/// Makes a random plan for 2 × 2 devices with two kinds of links. All values have the axes a and b or only b, and every device has the whole ones.
struct Plan {
    random: Random,
    lines: Vec<(String, String, Vec<usize>)>,
    /// The values that every device has whole, each with the line that makes it: those with a and b, and those with b.
    whole: [Vec<(String, usize)>; 2],
    /// Of how many kinds the lines are: 9, or 6 without loops.
    kinds: usize,
}

impl Plan {
    fn pick(&mut self, of: usize) -> usize {
        (self.random.next() % of as u64) as usize
    }

    fn any(&mut self, kind: usize) -> (String, usize) {
        let k = self.pick(self.whole[kind].len());
        self.whole[kind][k].clone()
    }

    /// `line` has no name and no `after`.
    fn add(&mut self, binary: &str, line: &str, after: &[usize]) -> usize {
        self.lines.push((binary.to_string(), line.to_string(), after.to_vec()));
        self.lines.len() - 1
    }

    fn grow(&mut self) {
        let (n, w) = (self.lines.len(), WHOLE);
        let (x, at) = self.any(0);
        let (binary, level, other) = if self.pick(2) == 0 { ("nvswitch", "chip", "node") } else { ("ib", "node", "chip") };
        let made = match self.pick(self.kinds) {
            0 => self.add("chip", &format!("silu {x}[a, b] → v{n} : {w}"), &[at]),
            1 => {
                let (y, from) = self.any(0);
                self.add("chip", &format!("add {x}[a, b], {y}[a, b] → v{n} : {w}"), &[at, from])
            }
            2 if !self.whole[1].is_empty() => {
                let (y, from) = self.any(1);
                self.add("chip", &format!("mul {x}[a, b], {y}[b] → v{n} : {w}"), &[at, from])
            }
            // pieces that are put together
            2 | 3 => {
                let p = self.add("chip", &format!("silu {x}[a/{level}, b] → p{n} : {{a:4/{level}, b:8}} f32 ^{other}"), &[at]);
                self.add(binary, &format!("all_gather p{n} group={level} axis=a order=[0 1] → v{n} : {w}"), &[p])
            }
            // a sum in one stage, or in two over both links
            4 => {
                let p = self.add("chip", &format!("sumsq {x}[a/{level}, b] over=a → q{n} : {{b:8}} f32 +{level} ^{other}"), &[at]);
                let k = self.add(binary, &format!("all_reduce q{n} group={level} op=sum order=[0 1] → s{n} : {{b:8}} f32 ^"), &[p]);
                return self.whole[1].push((format!("s{n}"), k));
            }
            5 => {
                let p = self.add("chip", &format!("sumsq {x}[a/(node·chip), b] over=a → q{n} : {{b:8}} f32 +node +chip"), &[at]);
                let r = self.add("nvswitch", &format!("all_reduce q{n} group=chip op=sum order=[0 1] → r{n} : {{b:8}} f32 +node ^chip"), &[p]);
                let k = self.add("ib", &format!("all_reduce r{n} group=node op=sum order=[0 1] → s{n} : {{b:8}} f32 ^"), &[r]);
                return self.whole[1].push((format!("s{n}"), k));
            }
            6 | 7 => self.rounds((x, at), (binary, level, other)),
            // communication in every round of a loop
            _ => self.add("chip", &format!("loop i{n}:2 → v{n} : {w}  AFTER\n    chip:e{n}: silu {x}[a/i{n}, b/{level}] → p{n} : {{a:4/i{n}, b:8/{level}}} f32 ^{other}\n    {binary}:g{n}: all_gather p{n} group={level} axis=b order=[0 1] → g{n} : {{a:4/i{n}, b:8}} f32 ^  after(chip:e{n})\n    yield g{n}"), &[at]),
        };
        self.whole[0].push((format!("v{n}"), made));
    }

    /// Rounds that overlap: one line needs what is communicated, one loop carries a value, and one result is a sum.
    fn rounds(&mut self, (x, at): (String, usize), (binary, level, other): (&str, &str, &str)) -> usize {
        let (n, w) = (self.lines.len(), WHOLE);
        let (ahead, carried) = (1 + self.pick(3), self.pick(2) == 0);
        let (r, e, g) = (format!("a:4/i{n}"), format!("chip:e{n}"), format!("{binary}:g{n}"));
        let (carry, state, made) = if carried { (format!(" carry c{n}={x}"), format!("c{n}"), format!("n{n}")) } else { (String::new(), x.clone(), x.clone()) };
        let results = if carried { format!("t{n} : {w}, v{n} : {w}, s{n} : {{b:8}} f32 ^") } else { format!("v{n} : {w}, s{n} : {{b:8}} f32 ^") };
        let step = if carried { format!("\n    chip:c{n}: silu {state}[a, b] → {made} : {w}") } else { String::new() };
        let body = format!("    {e}: silu {x}[a/i{n}, b/{level}] → p{n} : {{{r}, b:8/{level}}} f32 ^{other}
    {g}: all_gather p{n} group={level} axis=b order=[0 1] → g{n} : {{{r}, b:8}} f32 ^  after({e}){step}
    chip:f{n}: silu g{n}[a/i{n}, b] → f{n} : {{{r}, b:8}} f32 ^  after({g})
    chip:h{n}: sumsq f{n}[a/i{n}, b] over=a → h{n} : {{b:8}} f32 ^ +i{n}  after(chip:f{n})
    {binary}:k{n}: all_gather p{n} group={level} axis=b order=[0 1] → k{n} : {{{r}, b:8}} f32 ^  after(chip:h{n})
    yield {}k{n}, h{n}", if carried { format!("{made}, ") } else { String::new() });
        let k = self.add("chip", &format!("loop i{n}:4 ahead={ahead}{carry} → {results}  AFTER\n{body}"), &[at]);
        self.whole[1].push((format!("s{n}"), k));
        if carried {
            self.whole[0].push((format!("t{n}"), k));
        }
        k
    }

    /// The lines of each binary are in a random order that `after` allows.
    fn text(mut self) -> String {
        let name = |k: usize| format!("{}:l{k}", self.lines[k].0);
        let mut order: Vec<usize> = vec![];
        let mut random = Random(self.random.next());
        while order.len() < self.lines.len() {
            let can: Vec<usize> = (0..self.lines.len()).filter(|k| !order.contains(k) && self.lines[*k].2.iter().all(|a| order.contains(a))).collect();
            order.push(can[(random.next() % can.len() as u64) as usize]);
        }
        // SPEC 1.2: another binary than the leaf first, then the smallest name
        let (mut written, mut text) = (vec![], String::new());
        while written.len() < order.len() {
            let first = |b: &str| order.iter().copied().find(|k| !written.contains(k) && self.lines[*k].0 == b);
            let k = ["ib", "nvswitch", "chip"].iter().filter_map(|b| first(b)).find(|k| self.lines[*k].2.iter().all(|a| written.contains(a))).unwrap();
            let mut after: Vec<String> = self.lines[k].2.iter().map(|a| name(*a)).collect();
            after.dedup();
            let after = if after.is_empty() { String::new() } else { format!("  after({})", after.join(", ")) };
            let line = &self.lines[k].1;
            text += &if line.contains("  AFTER") { format!("  {}: {}\n", name(k), line.replace("  AFTER", &after)) } else { format!("  {}: {line}{after}\n", name(k)) };
            written.push(k);
        }
        let all: Vec<_> = self.whole.iter().flatten().map(|v| v.0.clone()).collect();
        format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level rack = node × 2  ib bw=50\n\nprogram\n{text}  return {}\n", all.join(", "))
    }

    fn text_of(seed: u64, kinds: usize) -> String {
        let mut p = Plan { random: Random(seed), lines: vec![], whole: [vec![], vec![]], kinds };
        for x in ["x", "y"] {
            let k = p.add("chip", &format!("load {x} ← ext → {x} : {{a:4, b:8}} f32 ^"), &[]);
            p.whole[0].push((x.to_string(), k));
        }
        (0..12).for_each(|_| p.grow());
        p.text()
    }
}

/// Every message is late by another time, on every device. So lines end in another order in every run.
#[test]
fn random_plans_give_the_same_bits() {
    let mut loops = 0;
    for seed in 0..60 {
        let text = Plan::text_of(seed, 9);
        loops += text.matches("loop ").count();
        let (dir, programs) = (folder(&format!("overlap-random-{seed}")), programs(&text));
        let (inputs, _) = inputs(&dir, &text, seed);
        let want = run_threads(&programs, &Cpu, &inputs, |_, net| net);
        for turn in 0..3 {
            let late = Mutex::new(Random(seed * 100 + turn));
            let wires = Wires::late(move |_, _| Duration::from_micros(late.lock().unwrap().next() % 400));
            same(&want, &on_wires(&programs, &wires, |d, net| over(&programs[d], d, &Cpu, &inputs, net, 1)), &text);
        }
        same(&want, &overlapped(&programs, &Cpu, &inputs, 2), &text);
    }
    assert!(loops > 20, "{loops}");
}

/// Real plans: collectives in stages, a pipeline, and several programs with a `move`.
#[test]
fn plans_with_sends_and_several_programs() {
    let cases = PRODUCTS.iter().filter(|c| !c.contains("rack3")).chain(&PIPELINES).map(|c| (*c, system(c)));
    for (name, text) in cases.chain([("prep", PREP_TRAIN), ("two", THERE_AND_BACK)].map(|(n, t)| (n, t.to_string()))) {
        let (dir, programs) = (folder(&format!("overlap-plan-{name}")), programs(&text));
        let (inputs, _) = inputs(&dir, &text, 7);
        let want = run_threads(&programs, &Cpu, &inputs, |_, net| net);
        same(&want, &overlapped(&programs, &Cpu, &inputs, 2), name);
    }
}

/// A backend with the instruction `hop`, which does what a test needs and returns its input.
fn with_hop(hop: impl Fn(usize) -> Result<(), Reason> + Send + Sync + 'static) -> Kernels {
    let mut backend = moonlet_cpu::kernels();
    let def: OpDef = "hop x{*} → {*}".parse().unwrap();
    backend.add_fn(def, move |c, x| hop(c.block(c.out)?[0].start).map(|()| vec![x[0].clone()])).unwrap();
    backend
}

/// Device 1 has the second half of `x`, and `hop` does not need what the two lanes bring.
const HOP: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 1  ib bw=50

op hop x{*} → {*}

program
  chip:ld1: load x ← ext → x : {a:4/chip} f64 ^node
  nvswitch:ar1: all_gather x group=chip axis=a order=[0 1] → y : {a:4} f64 ^  after(chip:ld1)
  chip:h1: hop x[a/chip] → z : {a:4/chip} f64 ^node  after(chip:ld1)
  return y, z
";

/// The messages arrive only after both devices have computed `hop`. Line by line this would never end.
#[test]
fn a_device_computes_while_a_message_is_on_its_way() {
    let hops = std::sync::Arc::new((Mutex::new(0), Condvar::new()));
    let (ours, theirs) = (hops.clone(), hops);
    let backend = with_hop(move |_| {
        *ours.0.lock().unwrap() += 1;
        ours.1.notify_all();
        Ok(())
    });
    let wires = Wires::late(move |_, _| {
        let (_seen, late) = theirs.1.wait_timeout_while(theirs.0.lock().unwrap(), Duration::from_secs(20), |n| *n < 2).unwrap();
        assert!(!late.timed_out(), "nobody computes while a message is on its way");
        Duration::ZERO
    });
    let (dir, programs) = (folder("overlap-gate"), programs(HOP));
    let (inputs, _) = inputs(&dir, HOP, 1);
    let all = on_wires(&programs, &wires, |d, net| over(&programs[d], d, &backend, &inputs, net, 1));
    assert!(all.iter().all(|r| r.is_ok()));
}

/// Device 1 fails while device 0 waits in both lanes, and so does another line of device 1 itself. All end soon, and say why.
#[test_case(false; "an error")]
#[test_case(true; "a panic")]
fn a_line_that_fails_ends_all_queues(panics: bool) {
    let backend = with_hop(move |first| match first {
        0 => Ok(()),
        _ if panics => panic!("13"),
        _ => {
            std::thread::sleep(Duration::from_millis(100));
            Err("13".into())
        }
    });
    // ar1 needs what device 1 never makes, and sd1 waits for a message that never comes
    let text = HOP
        .replace("  nvswitch:ar1: all_gather x group=chip axis=a order=[0 1] → y : {a:4} f64 ^  after(chip:ld1)\n", "")
        .replace("  return y, z", "  nvswitch:ar1: all_gather z group=chip axis=a order=[0 1] → y : {a:4} f64 ^  after(chip:h1)\n  return y");
    let (dir, programs) = (folder(&format!("overlap-fails-{panics}")), programs(&text));
    let (inputs, _) = inputs(&dir, &text, 1);
    let start = std::time::Instant::now();
    let all = on_threads(&programs, |d, connect| {
        let mut net = connect()?;
        let run = std::panic::AssertUnwindSafe(|| over(&programs[d], d, &backend, &inputs, &mut net, 1));
        std::panic::catch_unwind(run).unwrap_or_else(|_| Err("panicked".into()))
    });
    let said: Vec<_> = all.into_iter().map(|r| r.unwrap_err().to_string()).collect();
    let want = if panics { ["nvswitch:ar1: device 1 closed its connection", "panicked"] } else { ["nvswitch:ar1: the run was stopped by device 1: chip:h1: 13", "chip:h1: 13"] };
    assert_eq!(said, want);
    assert!(start.elapsed() < Duration::from_secs(10), "{:?}", start.elapsed());
}

/// Device 1 fails while its own lane waits for device 0, which comes only when device 1 has ended.
#[test]
fn a_device_that_fails_does_not_wait_for_its_own_lanes() {
    let (ended, calls) = (std::sync::Arc::new((Mutex::new(false), Condvar::new())), Mutex::new(0));
    let theirs = ended.clone();
    let backend = with_hop(move |first| {
        if first == 0 {
            let (_seen, late) = theirs.1.wait_timeout_while(theirs.0.lock().unwrap(), Duration::from_secs(20), |ended| !*ended).unwrap();
            return if late.timed_out() { Err("device 1 still waits".into()) } else { Ok(()) };
        }
        let mut calls = calls.lock().unwrap();
        *calls += 1;
        if *calls == 2 { Err("13".into()) } else { Ok(()) }
    });
    let text = HOP
        .replace("  nvswitch:ar1: all_gather x group=chip axis=a order=[0 1] → y : {a:4} f64 ^  after(chip:ld1)\n", "")
        .replace("  return y, z", "  nvswitch:ar1: all_gather z group=chip axis=a order=[0 1] → y : {a:4} f64 ^  after(chip:h1)\n  chip:h2: hop z[a/chip] → w : {a:4/chip} f64 ^node  after(chip:h1)\n  return y, w");
    let (dir, programs) = (folder("overlap-own-lane"), programs(&text));
    let (inputs, _) = inputs(&dir, &text, 1);
    let all = on_threads(&programs, |d, connect| {
        let r = over(&programs[d], d, &backend, &inputs, &mut connect()?, 1);
        if d == 1 {
            *ended.0.lock().unwrap() = true;
            ended.1.notify_all();
        }
        r
    });
    // device 0 may have got all that it needs before, but it must not have given up
    assert!(all[0].as_ref().err().is_none_or(|e| !e.to_string().contains("still waits")), "{all:?}");
    assert_eq!(all[1].as_ref().unwrap_err().to_string(), "chip:h2: 13");
}

/// `h1` does not need what is on its way, and `h2` of the same round does.
const ROUNDS: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op hop x{*} → {*}

program
  chip:ld1: load x ← ext → x : {a:4/chip, t:3} f64
  chip:lp1: loop i:3 ahead=1 → y : {a:4, t:3} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/chip, t/i] → p : {a:4/chip, t:3/i} f64
    chip:h1: hop p[a/chip, t/i] → z : {a:4/chip, t:3/i} f64  after(chip:e1)
    nvswitch:ar1: all_gather z group=chip axis=a order=[0 1] → g : {a:4, t:3/i} f64 ^  after(chip:h1)
    chip:h2: silu g[a, t/i] → w : {a:4, t:3/i} f64 ^  after(nvswitch:ar1)
    yield w
  return y
";

/// The messages of round 0 arrive only after both devices have computed `h1` of round 1. That needs more than rounds whose lines follow each other:
/// `h2` of round 0 waits too.
#[test]
fn a_round_begins_while_the_one_before_it_waits() {
    let hops = std::sync::Arc::new((Mutex::new(0), Condvar::new()));
    let (ours, theirs) = (hops.clone(), hops);
    let backend = with_hop(move |_| {
        *ours.0.lock().unwrap() += 1;
        ours.1.notify_all();
        Ok(())
    });
    let wires = Wires::late(move |_, _| {
        let (_seen, late) = theirs.1.wait_timeout_while(theirs.0.lock().unwrap(), Duration::from_secs(20), |n| *n < 4).unwrap();
        assert!(!late.timed_out(), "no round begins while a message is on its way");
        Duration::ZERO
    });
    let (dir, programs) = (folder("overlap-rounds"), programs(ROUNDS));
    let (inputs, _) = inputs(&dir, ROUNDS, 1);
    let all = on_wires(&programs, &wires, |d, net| over(&programs[d], d, &backend, &inputs, net, 1));
    same(&run_threads(&programs, &with_hop(|_| Ok(())), &inputs, |_, net| net), &all, ROUNDS);
}

/// A loop inside of the rounds communicates. It is done where the device computes, as one line.
#[test]
fn a_loop_inside_of_rounds_that_overlap() {
    let text = ROUNDS.replace("    yield w\n", "    chip:lp2: loop j:2 → q : {a:4, t:3/i} f64 ^  after(chip:h1, chip:h2)
      nvswitch:ar2: all_gather z group=chip axis=a order=[0 1] → r : {a:4, t:3/i} f64 ^
      chip:e2: silu r[a/j, t/i] → s : {a:4/j, t:3/i} f64 ^  after(nvswitch:ar2)
      yield s
    yield q
");
    let (dir, programs) = (folder("overlap-inside"), programs(&text));
    let (inputs, _) = inputs(&dir, &text, 1);
    let want = run_threads(&programs, &with_hop(|_| Ok(())), &inputs, |_, net| net);
    same(&want, &overlapped(&programs, &with_hop(|_| Ok(())), &inputs, 2), &text);
}

/// The lane makes `y`, and the device computes `z`. In both queues a line is seen before it begins, and once after it has ended.
#[test]
fn every_line_is_seen_twice() {
    #[derive(Default)]
    struct Seen(Vec<usize>, Vec<(usize, usize)>);
    impl Watch for Seen {
        fn before(&mut self, line: usize) {
            self.0.push(line);
        }
        fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason> {
            assert!(self.0.contains(&line), "{line} has not begun");
            self.1.push((line, made.len()));
            Ok(())
        }
    }
    let (dir, programs) = (folder("overlap-seen"), programs(HOP));
    let (inputs, _) = inputs(&dir, HOP, 1);
    let all: Pieces = on_threads(&programs, |d, connect| {
        let (mut net, backend, mut seen) = (connect()?, with_hop(|_| Ok(())), Seen::default());
        let ready = Ready::new(&programs[d], d, &backend, &inputs)?;
        let lanes = ready.lanes(&mut net)?;
        let results = ready.overlapped(&mut net, &lanes, &mut seen)?;
        seen.0.sort();
        seen.1.sort();
        assert_eq!((seen.0, seen.1), (vec![0, 1, 2], vec![(0, 1), (1, 1), (2, 1)]));
        Ok(results)
    });
    all.into_iter().for_each(|r| drop(r.unwrap()));
}

/// Device 1 fails in round 1, whose messages device 0 waits for, if not still for those of round 0.
#[test]
fn a_round_that_fails_ends_all() {
    let calls = Mutex::new(0);
    let backend = with_hop(move |first| {
        let mut calls = calls.lock().unwrap();
        *calls += usize::from(first > 0);
        if first > 0 && *calls == 2 { Err("13".into()) } else { Ok(()) }
    });
    let (dir, programs) = (folder("overlap-round-fails"), programs(ROUNDS));
    let (inputs, _) = inputs(&dir, ROUNDS, 1);
    let all = overlapped(&programs, &backend, &inputs, 1);
    let said: Vec<_> = all.into_iter().map(|r| r.unwrap_err().to_string()).collect();
    assert_eq!(said[1], "chip:lp1: in round 1 of i: chip:h1: 13");
    assert!(said[0].starts_with("chip:lp1: in round ") && said[0].ends_with(said[1].as_str()), "{said:?}");
}

/// While `h2` is computed, `ar1` can still read `x`, so all four values are there. Line by line, `x` is gone then. Two chips share `ram`, and each has half of it.
#[test_case("chip", 10 => None; "enough")]
#[test_case("chip", 9 => Some("to compute while it communicates, this device needs 10 KiB of `ram` at `chip:h2`, and it has 9 KiB: `y` 4 KiB, `x` 2 KiB, `z` 2 KiB, `w` 2 KiB. Run the lines one after the other".to_string()); "too little")]
#[test_case("node", 20 => None; "enough for two")]
#[test_case("node", 19 => Some("to compute while it communicates, this device needs 10 KiB of `ram` at `chip:h2`, and it has 9728 bytes: `y` 4 KiB, `x` 2 KiB, `z` 2 KiB, `w` 2 KiB. Run the lines one after the other".to_string()); "too little for two")]
fn room_for_lines_that_overlap(of: &str, size: usize) -> Option<String> {
    let text = HOP.replace("bw=50\n", &format!("bw=50\n  memory ram of {of}  dram size={size}KiB\n")).replace("  return y, z", "  chip:h2: hop z[a/chip] → w : {a:4/chip} f64 ^node  after(chip:h1)\n  return y, z, w").replace("a:4", "a:512");
    // it keeps ME4
    assert_eq!(moonlet::SystemFile::parse("x", &text).unwrap().verify().unwrap().violations, []);
    let (dir, backend) = (folder(&format!("overlap-room-{of}-{size}")), with_hop(|_| Ok(())));
    let (inputs, _) = inputs(&dir, &text, 1);
    let programs = programs(&text);
    let want = run_threads(&programs, &backend, &inputs, |_, net| net);
    let mut got = overlapped(&programs, &backend, &inputs, 1);
    if got.iter().all(|r| r.is_ok()) {
        same(&want, &got, &text);
        return None;
    }
    Some(got.swap_remove(0).unwrap_err().to_string())
}

/// In random plans whose lines take random times, no device ever has more bytes than [`busiest`] counted, and at some time as much if there are no
/// loops. A loop is one line here, with what is around it and what it makes. What is in its rounds is counted, and not seen.
#[test]
fn no_device_has_more_than_was_counted() {
    let mut plans = 0;
    for seed in 0..200 {
        let text = Plan::text_of(seed, if seed % 2 == 0 { 6 } else { 9 }).replace("bw=50\n", "bw=50\n  memory ram of chip  dram size=1MiB\n");
        let program = &programs(&text)[(seed % 4) as usize];
        let steps = &program.steps;
        // the lines before each: the last ones in its queues, and those that `after` names
        let (mut last, mut before) = (HashMap::new(), Vec::<Vec<usize>>::new());
        for (k, s) in steps.iter().enumerate() {
            let mut all: Vec<usize> = s.placed.lanes().into_iter().filter_map(|q| last.insert(q, k)).collect();
            all.extend(s.placed.instr.after.iter().filter_map(|a| steps.iter().position(|o| o.id() == *a)));
            before.push(all);
        }
        let queued: Vec<Queued> = steps.iter().zip(&before).map(|(s, before)| Queued { line: &s.placed, before, makes: true }).collect();
        let count = |d: &moonlet::Digit| program.machine.pieces(std::slice::from_ref(d)).ok();
        let counted = busiest(&program.memories, &count, &queued, &program.returns).unwrap().swap_remove(0);
        assert_eq!(counted.values.iter().map(|v| v.bytes()).sum::<u64>(), counted.bytes, "seed {seed}\n{text}");
        let counted = counted.bytes;

        let bytes = |ty: &moonlet::Type, split: &dyn Fn(&moonlet::Axis) -> Vec<moonlet::Digit>| {
            ty.axes.iter().map(|a| a.size.most().unwrap().div_ceil(split(a).iter().map(|d| count(d).unwrap_or(4)).product())).product::<usize>() as u64 * 4
        };
        let mut random = Random(seed);
        let mut most = 0;
        for _ in 0..200 {
            // when each line begins and ends
            let mut times: Vec<(u64, u64)> = vec![];
            for all in &before {
                let begin = all.iter().map(|b| times[*b].1).max().unwrap_or(0);
                let long = [1, 3, 40, 1000][(random.next() % 4) as usize];
                times.push((begin, begin + 1 + random.next() % long));
            }
            let end = times.iter().map(|t| t.1).max().unwrap();
            // from when to when each value and each part that is read is there
            let mut there: Vec<(u64, u64, u64)> = vec![];
            for (k, s) in steps.iter().enumerate() {
                for o in s.placed.instr.outs() {
                    let readers = steps.iter().zip(&times).filter(|(r, _)| r.reads().contains(&&o.name)).map(|(_, t)| t.1);
                    let to = if program.returns.contains(&o.name) { end } else { readers.chain([times[k].1]).max().unwrap() };
                    there.push((times[k].0, to, bytes(&o.ty, &|a| a.split.clone())));
                }
                for x in s.placed.instr.op.written_axes() {
                    let ty = program.type_of(&x.value).unwrap();
                    let split = |a: &moonlet::Axis| x.axes.iter().find(|r| r.name == a.name).map_or(a.split.clone(), |r| r.split.to_vec());
                    if ty.axes.iter().any(|a| split(a) != a.split) {
                        there.push((times[k].0, times[k].1, bytes(ty, &split)));
                    }
                }
            }
            most = times.iter().map(|t| there.iter().filter(|v| v.0 <= t.0 && t.0 < v.1).map(|v| v.2).sum()).chain([most]).max().unwrap();
        }
        assert!(most <= counted, "seed {seed}: {most} and not at most {counted}\n{text}");
        if !text.contains("loop ") {
            plans += 1;
            assert_eq!(most, counted, "seed {seed}\n{text}");
        }
    }
    assert_eq!(plans, 100);
}

/// Device 0 sends `x`, and does not have the `z` that it becomes on device 1.
#[test]
fn room_for_a_message() {
    let text = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory ram of chip  dram size=4KiB

program
  chip:ld1: load x ← ext → x : {a:256} f64 @chip:0
  nvswitch:sd1: send x group=chip from=0 to=1 → z : {a:256} f64 @chip:1  after(chip:ld1)
  chip:e2: silu z[a] → w : {a:256} f64 @chip:1  after(nvswitch:sd1)
  return w
";
    let (dir, all) = (folder("overlap-message"), programs(text));
    let (inputs, _) = inputs(&dir, text, 1);
    same(&run_threads(&all, &Cpu, &inputs, |_, net| net), &overlapped(&all, &Cpu, &inputs, 1), text);
    // as if the memory were smaller, which `moonlet split` would refuse
    let small: Vec<_> = all.iter().map(|p| DeviceProgram::parse("t", &p.to_string().replace("size=4KiB", "size=1KiB")).unwrap()).collect();
    let said: Vec<_> = overlapped(&small, &Cpu, &inputs, 1).into_iter().map(|r| r.unwrap_err().to_string()).collect();
    assert!(said[0].contains("needs 2 KiB of `ram` at `chip:ld1`, and it has 1 KiB: `x` 2 KiB."), "{said:?}");
    assert!(said[1].contains("needs 4 KiB of `ram` at `chip:e2`, and it has 1 KiB: `z` 2 KiB, `w` 2 KiB."), "{said:?}");
}

/// What is not known to be right is refused before the first line.
#[test]
fn what_cannot_overlap() {
    let (dir, backend) = (folder("overlap-refused"), with_hop(|_| Ok(())));
    let (inputs, _) = inputs(&dir, HOP, 1);
    // device 1 does its lines one after the other
    let programs = programs(HOP);
    let all = on_threads(&programs, |d, connect| {
        let mut net = connect()?;
        if d == 0 { over(&programs[d], d, &backend, &inputs, &mut net, 1) } else { Ok(Ready::new(&programs[d], d, &backend, &inputs)?.run(&mut net)?) }
    });
    let said: Vec<_> = all.into_iter().map(|r| r.unwrap_err().to_string()).collect();
    assert!(said[0].contains("start all devices in the same way") || said[1].contains("message for lanes"), "{said:?}");
}

/// A run on processes, a recording of it that one device plays back, and the times.
#[test]
fn the_command() {
    let (dir, text) = (folder("overlap-command"), Plan::text_of(1, 9));
    let (file, (inputs, _)) = (dir.join("p.system.moonlet"), inputs(&dir, &text, 4));
    std::fs::write(&file, &text).unwrap();
    let run = |results: &str, more: &[&str]| {
        let (code, out, err) = moonlet(&[&["run", s(&file), "--inputs", s(&inputs), "--results", s(&dir.join(results))], more].concat());
        assert!(code == 0 && err.is_empty(), "{out}{err}");
    };
    let recording = dir.join("recording");
    run("line-by-line", &[]);
    run("overlap", &["--overlap", "--record", s(&recording)]);
    run("alone", &["--overlap", "--device", "3", "--replay", s(&recording)]);
    let read = |results: &str| {
        let files = std::fs::read_dir(dir.join(results)).unwrap().map(|f| f.unwrap());
        files.map(|f| (f.file_name().into_string().unwrap(), std::fs::read(f.path()).unwrap())).collect::<std::collections::BTreeMap<_, _>>()
    };
    let want = read("line-by-line");
    assert!(want == read("overlap"), "other bytes");
    let mine: std::collections::BTreeMap<_, _> = want.into_iter().filter(|f| f.0.contains("device3")).collect();
    assert!(!mine.is_empty() && mine == read("alone"), "other bytes alone");

    let (code, out, err) = moonlet(&["run", s(&file), "--times", "--random", "1", "--repeat", "3", "--overlap"]);
    assert!(code == 0 && err.is_empty(), "{out}{err}");
    let hidden = out.lines().last().unwrap().split("\"hidden_us\": ").skip(1).map(|t| t.split(',').next().unwrap().parse::<f64>().unwrap());
    assert!(hidden.clone().count() == 4 && hidden.sum::<f64>() > 0.0 && out.contains("\nhidden: "), "{out}");
}

#[test_case(&["--built", "x"]; "executables")]
#[test_case(&["--device-program", "chip=x"]; "another program")]
fn only_devices_of_the_command_overlap(more: &[&str]) {
    let (code, _, err) = moonlet(&[&["run", "x.system.moonlet", "--inputs", "x", "--results", "y", "--overlap"], more].concat());
    assert!(code == 2 && err.starts_with("`--overlap` is only for"), "{code} {err}");
}
