//! Splitting, joining, and folders that `join` must reject.

use moonlet::dtype::{DType, Precision};
use moonlet::ops::Instructions;
use moonlet_split::{join, join_with, split, split_with, Files, Fingerprint};

const TWO_CHIPS: &str = include_str!("../../../../examples/matmul-2-chips.system.moonlet");

/// Node 0 computes a and b and sends b to node 1, which goes on. All chips reduce over their own node.
const PIPELINE: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {tok:8, a:4/chip} f64 @node:0
  chip:ld2: load V ← ext → V : {a:4/chip, b:4} f64 @node:0
  chip:ld3: load W ← ext → W : {b:4/chip, c:6} f64 @node:1
  chip:m1: matmul x[tok, a/chip], V[a/chip, b] contract=a → y.p : {tok:8, b:4} f64 +chip @node:0  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, b:4} f64 ^chip @node:0  after(chip:m1)
  ib:sd1: send y group=node from=0 to=1 → y.to1 : {tok:8, b:4} f64 ^chip @node:1  after(nvswitch:ar1)
  chip:m2: matmul y.to1[tok, b/chip], W[b/chip, c] contract=b → z.p : {tok:8, c:6} f64 +chip @node:1  after(ib:sd1, chip:ld3)
  nvswitch:ar2: all_reduce z.p group=chip op=sum → z : {tok:8, c:6} f64 ^chip @node:1  after(chip:m2)
  return z
";

/// Two independent reductions, so their order could be swapped without breaking `after`.
const TWO_REDUCTIONS: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, a:4/chip} f64
  chip:s1: sumsq x[tok, a/chip] over=a → p : {tok:8} f64 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce p group=chip op=sum → p.r : {tok:8} f64 ^  after(chip:s1)
  chip:s2: sumsq x[tok, a/chip] over=a → q : {tok:8} f64 +chip  after(chip:ld1)
  nvswitch:ar2: all_reduce q group=chip op=sum → q.r : {tok:8} f64 ^  after(chip:s2)
  chip:a1: add p.r[tok], q.r[tok] → y : {tok:8} f64 ^  after(nvswitch:ar1, nvswitch:ar2)
  return y
";

fn names(files: &Files) -> Vec<&str> {
    files.keys().map(|k| k.as_str()).collect()
}

/// Replaces text that must be there exactly once.
fn edit(files: &mut Files, file: &str, from: &str, to: &str) {
    let text = files.get_mut(file).unwrap();
    assert_eq!(text.matches(from).count(), 1, "{from}");
    *text = text.replace(from, to);
}

/// Removes the one line that contains `part`, and returns it.
fn remove(files: &mut Files, file: &str, part: &str) -> String {
    let line = files[file].split_inclusive('\n').find(|l| l.contains(part)).unwrap().to_string();
    edit(files, file, &line, "");
    line
}

/// Gives the last device a program of its own, a copy of the one it has, to be changed by the test.
fn own_program(files: &mut Files) {
    let (rest, program) = files["run.plan"].trim_end().rsplit_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).unwrap();
    files.insert("run.plan".into(), format!("{rest} other\n"));
    files.insert("other.prog".into(), files[&format!("{program}.prog")].clone());
}

#[track_caller]
fn rejected(files: &Files, why: &str) {
    let e = join(files).unwrap_err();
    assert!(e.contains(why), "{e}");
}

#[test]
fn devices_that_do_the_same_share_a_program() {
    let files = split(TWO_CHIPS).unwrap();
    assert_eq!(names(&files), ["p0.prog", "run.plan", "system.moonlet"]);
    let source = Fingerprint::of(TWO_CHIPS);
    let program = TWO_CHIPS.split_once("program\n").unwrap().1;
    let head = format!("moonlet device program (provisional)\nsource {source}\nlevels chip × 2\n\nprogram\n");
    assert_eq!(files["p0.prog"], head + program);
    let plan = format!("moonlet run plan (provisional)\nsource {source}\ndevice 0 chip:0 runs p0\ndevice 1 chip:1 runs p0\n");
    assert_eq!(files["run.plan"], plan);
    assert_eq!(join(&files).unwrap(), TWO_CHIPS);
}

#[test]
fn a_pipeline_has_two_programs() {
    let files = split(PIPELINE).unwrap();
    assert_eq!(names(&files), ["p0.prog", "p1.prog", "run.plan", "system.moonlet"]);
    let plan: Vec<_> = files["run.plan"].lines().skip(2).collect();
    assert_eq!(plan, ["device 0 node:0 chip:0 runs p0", "device 1 node:0 chip:1 runs p0", "device 2 node:1 chip:0 runs p1", "device 3 node:1 chip:1 runs p1"]);
    let ids = |f: &str| files[f].lines().filter_map(|l| l.strip_prefix("  ")).map(|l| l.split(' ').take(2).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>();
    assert_eq!(ids("p0.prog"), ["chip:ld1: load", "chip:ld2: load", "chip:m1: matmul", "nvswitch:ar1: all_reduce", "ib:sd1: send"]);
    assert_eq!(ids("p1.prog"), ["chip:ld3: load", "ib:sd1: recv", "chip:m2: matmul", "nvswitch:ar2: all_reduce", "return z"]);
    assert_eq!(join(&files).unwrap(), PIPELINE);
}

#[test]
fn join_rejects_missing_or_swapped_communication() {
    let mut files = split(TWO_REDUCTIONS).unwrap();
    assert_eq!(join(&files).unwrap(), TWO_REDUCTIONS);
    own_program(&mut files);
    rejected(&files, "same program"); // stored twice
    let mut removed = files.clone();
    remove(&mut removed, "other.prog", "nvswitch:ar2");
    rejected(&removed, "device 1 (other.prog): chip:a1 reads q.r");

    // every line stays after the lines it depends on; only the two reductions change places
    let line = remove(&mut files, "other.prog", "nvswitch:ar1");
    edit(&mut files, "other.prog", "  chip:a1", &format!("{line}  chip:a1"));
    rejected(&files, "other.prog: nvswitch:ar1 is not in the order");

    // a reduction whose result nobody reads on the device
    let mut files = split(TWO_CHIPS).unwrap();
    own_program(&mut files);
    remove(&mut files, "other.prog", "nvswitch:ar1");
    rejected(&files, "device 1 (other.prog): nvswitch:ar1 is missing");
}

#[test]
fn join_rejects_unpaired_messages() {
    let good = split(PIPELINE).unwrap();
    let mut files = good.clone();
    remove(&mut files, "p0.prog", "ib:sd1");
    rejected(&files, "ib:sd1 on device 2 needs device 0");
    let mut files = good.clone();
    remove(&mut files, "p1.prog", "ib:sd1");
    rejected(&files, "chip:m2 reads y.to1");
    let mut files = good.clone();
    edit(&mut files, "p1.prog", "recv", "send");
    rejected(&files, "ib:sd1 reads y, which is not on this device");
    let mut files = good;
    edit(&mut files, "p0.prog", "send", "recv");
    rejected(&files, "ib:sd1 must not be on this device");
}

#[test]
fn join_rejects_files_that_do_not_belong_together() {
    let good = split(PIPELINE).unwrap();
    let (here, other) = (Fingerprint::of(PIPELINE).to_string(), Fingerprint::of(TWO_CHIPS).to_string());
    for file in ["p1.prog", "run.plan"] {
        let mut files = good.clone();
        edit(&mut files, file, &here, &other);
        rejected(&files, &format!("{file} belongs to another system"));
    }
    let mut files = good.clone();
    edit(&mut files, "system.moonlet", "bw=50", "bw=51");
    rejected(&files, "belongs to another system");
    let mut files = good.clone();
    edit(&mut files, "p1.prog", "node × 2", "node × 4");
    rejected(&files, "does not have the levels");
    for file in ["system.moonlet", "run.plan", "p1.prog"] {
        let mut files = good.clone();
        files.remove(file);
        rejected(&files, "missing");
    }
    let mut files = good.clone();
    files.insert("p2.prog".into(), good["p1.prog"].clone());
    rejected(&files, "no device in run.plan runs p2.prog");
}

#[test]
fn join_rejects_a_wrong_plan() {
    let good = split(PIPELINE).unwrap();
    let mut files = good.clone();
    remove(&mut files, "run.plan", "device 1");
    rejected(&files, "at device 1 it has 'device 2 node:1 chip:0 runs p1'");
    let mut files = good.clone();
    remove(&mut files, "run.plan", "device 3");
    rejected(&files, "at device 3 it has the end");
    let mut files = good.clone();
    edit(&mut files, "run.plan", "device 3 node:1 chip:1 runs p1\n", "device 3 node:1 chip:1 runs p1\ndevice 4 node:2 chip:0 runs p1\n");
    rejected(&files, "at device 4");
    let mut files = good.clone();
    edit(&mut files, "run.plan", "node:0 chip:1", "node:1 chip:0");
    rejected(&files, "at device 1");
    let mut files = good.clone();
    edit(&mut files, "run.plan", "device 1 ", "device 1 chip ");
    rejected(&files, "with their coordinates; at device 1 it has 'device 1 chip node:0 chip:1");
    let mut files = good;
    edit(&mut files, "run.plan", "chip:1 runs p1", "chip:1 runs p0");
    rejected(&files, "device 3 (p0.prog): chip:ld1 must not be on this device");
}

#[test]
fn join_rejects_changed_text() {
    let good = split(PIPELINE).unwrap();
    let mut files = good.clone();
    edit(&mut files, "p1.prog", "from=0 to=1", "from=1 to=0");
    rejected(&files, "ib:sd1 differs");
    let mut files = good.clone();
    edit(&mut files, "p1.prog", "chip:ld3:", "chip:ld4:");
    rejected(&files, "chip:ld4 is not in system.moonlet");
    let mut files = good.clone();
    remove(&mut files, "p1.prog", "return z");
    rejected(&files, "must return z");
    // reading is strict
    for (from, to) in [("levels node", "levels  node"), ("program\n", "program \n"), ("return z\n", "return z\n\n"), ("return z\n", "return z"), ("return z\n", "return z\n  return z\n")] {
        let mut files = good.clone();
        edit(&mut files, "p1.prog", &format!("\n{from}").replace("\nreturn", "\n  return"), &format!("\n{to}").replace("\nreturn", "\n  return"));
        rejected(&files, "p1.prog:");
    }
}

/// A number in another form than the printed one is the same number, and the copy of the system keeps its text.
#[test]
fn numbers_in_another_form() {
    let text = |eps: &str| format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:8/chip, h:4}} f64\n  chip:e1: rmsnorm x[tok/chip, h] over=h eps={eps} → y : {{tok:8/chip, h:4}} f64  after(chip:ld1)\n  return y\n");
    let mut files = split(&text("0.00001")).unwrap();
    assert!(files["p0.prog"].contains("eps=1e-5 →") && files["system.moonlet"] == text("0.00001"));
    assert_eq!(join(&files).unwrap(), text("0.00001"));
    edit(&mut files, "p0.prog", "eps=1e-5", "eps=1e-6");
    rejected(&files, "chip:e1 differs");
}

#[test]
fn split_stops_at_what_it_cannot_do() {
    let stops = |text: &str, why: &str| {
        let e = split(text).unwrap_err();
        assert!(e.contains(why), "{e}");
    };
    stops(include_str!("../../../../examples/matmul-2-chips-broken.system.moonlet"), "2 violations; the first is MM2");
    stops("topology\n", "system.moonlet:1: missing line");
    let uneven = PIPELINE.replace("  level pod = node × 2  ib bw=50\n", "  level pod = node × 2  ib bw=50\n  level node[1] = chip × 4  nvswitch bw=900\n");
    stops(&uneven, "different sizes");
    // the same size with another bandwidth is fine
    let slower = uneven.replace("chip × 4  nvswitch bw=900", "chip × 2  nvswitch bw=450");
    assert_eq!(join(&split(&slower).unwrap()).unwrap(), slower);
    let root = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext at=chip:0 → x.w : {tok:8} f64 @chip:0
  nvswitch:bc1: broadcast x.w group=chip root=0 → x : {tok:8} f64 ^  after(chip:ld1)
  return x
";
    stops(root, "SPEC does not define all of it: outside chip:ld1");
}

// ---------------- several programs ----------------

const PREP_TRAIN: &str = include_str!("../../../moonlet/tests/corpus/sections/prep-train.system.moonlet");
const PING_PONG: &str = include_str!("../../../moonlet/tests/corpus/sections/ping-pong.system.moonlet");

#[test]
fn every_program_goes_to_its_own_devices() {
    let files = split(PREP_TRAIN).unwrap();
    assert_eq!(names(&files), ["p0.prog", "p1.prog", "run.plan", "system.moonlet"]);
    let plan = files["run.plan"].lines().skip(2).collect::<Vec<_>>();
    assert_eq!(plan, ["device 0 chip chip:0 runs p0", "device 1 chip chip:1 runs p0", "device 2 cpu cpu:0 runs p1"]);
    let head = |name: &str| format!("moonlet device program (provisional)\nsource {}\nsection {name}\ndevices prep on cpu 2\ndevices train on chip 0 1  levels chip × 2\n\nprogram\n", Fingerprint::of(PREP_TRAIN));
    // both sides have the line of the move
    let (prep, train) = PREP_TRAIN.split_once("program prep on cpu[0]\n").unwrap().1.split_once("\nprogram train on chip[0..1]\n").unwrap();
    assert_eq!(files["p0.prog"], head("train") + train);
    let line = train.lines().next().unwrap().trim_start();
    assert_eq!(files["p1.prog"], format!("{}{prep}  train/{line}\n", head("prep")));
    assert_eq!(join(&files).unwrap(), PREP_TRAIN);
    assert_eq!(join(&split(PING_PONG).unwrap()).unwrap(), PING_PONG);
}

/// A device that no program names is not started.
#[test]
fn devices_without_a_program_are_not_in_the_plan() {
    let text = PREP_TRAIN.replace("chip × 2", "chip × 4").replace("chip[0..1]", "chip[2..3]");
    let files = split(&text).unwrap();
    let plan = files["run.plan"].lines().skip(2).collect::<Vec<_>>();
    assert_eq!(plan, ["device 0 chip chip:2 runs p0", "device 1 chip chip:3 runs p0", "device 2 cpu cpu:0 runs p1"]);
    assert_eq!(join(&files).unwrap(), text);
}

#[test]
fn join_checks_the_lines_between_programs() {
    let good = split(PREP_TRAIN).unwrap();
    let mut files = good.clone();
    remove(&mut files, "p1.prog", "train/pcie:mv1");
    rejected(&files, "train/pcie:mv1");
    let mut files = good.clone();
    edit(&mut files, "p1.prog", "devices prep on cpu 2", "devices prep on cpu 1");
    rejected(&files, "does not have the levels of system.moonlet");
    let mut files = good.clone();
    edit(&mut files, "run.plan", "chip:1 runs p0", "chip:1 runs p1");
    rejected(&files, "this is a program for other devices");
    // the kind of device is checked, and has to be there
    for wrong in ["device 2 chip cpu:0", "device 2 cpu:0"] {
        let mut files = good.clone();
        edit(&mut files, "run.plan", "device 2 cpu cpu:0", wrong);
        rejected(&files, &format!("in order, with their kinds and coordinates; at device 2 it has '{wrong} runs p1'"));
    }
    let mut files = good.clone();
    edit(&mut files, "run.plan", "device 2 cpu cpu:0", "device 2 cpu cpu cpu:0");
    rejected(&files, "expected 'device <number> [<kind>] <level>:<number> … runs <program>'");
    // the sender has a line that is not its own
    let mut files = good.clone();
    let line = files["p0.prog"].lines().find(|l| l.contains("chip:ld1: ")).unwrap().trim().to_string();
    let text = files["p1.prog"].clone() + &format!("  train/{line}\n");
    files.insert("p1.prog".into(), text);
    rejected(&files, "train/chip:ld1 is a line of another program");
}

/// Runs the communication of all devices with rendezvous: a line ends when all its members are at it. Returns whether all devices end.
fn ends(programs: &[Vec<String>], members: impl Fn(&str) -> Vec<usize>) -> bool {
    let mut at = vec![0; programs.len()];
    loop {
        let ready = (0..programs.len()).find_map(|d| {
            let m = members(programs[d].get(at[d])?);
            m.iter().all(|o| programs[*o].get(at[*o]) == programs[d].get(at[d])).then_some(m)
        });
        match ready {
            Some(m) => m.into_iter().for_each(|d| at[d] += 1),
            None => return at.iter().zip(programs).all(|(a, p)| *a == p.len()),
        }
    }
}

/// Why the order is that of the whole file: if each of two programs that send to each other started with its own move, both would
/// wait forever.
#[test]
fn ordering_each_program_alone_would_block() {
    let files = split(PING_PONG).unwrap();
    // device 0 runs b, device 1 runs a
    let lines = |file: &str, own: &str| -> Vec<String> {
        let program = files[file].split_once("\nprogram\n").unwrap().1;
        let named = |l: &str| if l.contains('/') && l.find('/') < l.find(':') { l.to_string() } else { format!("{own}/{l}") };
        program.lines().filter(|l| !l.starts_with("  return")).map(|l| named(l.trim()).split(": ").next().unwrap().to_string()).collect()
    };
    let good = [lines("p0.prog", "b"), lines("p1.prog", "a")];
    let members = |id: &str| match id {
        id if id.contains(":mv") => vec![0, 1],
        id => vec![id.starts_with("a/") as usize],
    };
    assert!(ends(&good, members));
    let mut alone = good.clone();
    alone.iter_mut().zip(["b/", "a/"]).for_each(|(p, own)| {
        let own = p.iter().position(|l| l.starts_with(own) && l.contains(":mv")).unwrap();
        let mv = p.remove(own);
        p.insert(0, mv);
    });
    assert!(!ends(&alone, members));

    // so join refuses such programs
    let mut bad = files.clone();
    let mv = remove(&mut bad, "p1.prog", "  pcie:mv1: ");
    edit(&mut bad, "p1.prog", "\nprogram\n", &format!("\nprogram\n{mv}"));
    rejected(&bad, "is not in the order of system.moonlet");
}

/// An instruction that only the file knows, with two results.
const WITH_DEFINITION: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over

program
  chip:ld1: load x ← ext → x : {tok:8/chip, expert:6} f64
  chip:t1: top_k x[tok/chip, expert] over=expert k=best:2 → v.s : {tok:8/chip, best:2} f64, i.s : {tok:8/chip, best:2} i32  after(chip:ld1)
  nvswitch:ag1: all_gather i.s group=chip axis=tok order=[0 1] → i : {tok:8, best:2} i32 ^  after(chip:t1)
  return i
";

#[test]
fn programs_have_the_definitions_of_the_system() {
    let files = split(WITH_DEFINITION).unwrap();
    assert!(files["p0.prog"].contains("\nlevels chip × 2\nop top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over\n\nprogram\n"), "{}", files["p0.prog"]);
    assert_eq!(join(&files).unwrap(), WITH_DEFINITION);

    let mut other = files.clone();
    let p = other.get_mut("p0.prog").unwrap();
    *p = p.replace("whole over", "sum over").replace(", k ≤ over", "");
    assert!(join(&other).is_err());
    let mut other = files.clone();
    let p = other.get_mut("p0.prog").unwrap();
    *p = p.replace(" i32 whole", " i64 whole");
    assert!(join(&other).is_err());
    let mut other = files;
    let p = other.get_mut("p0.prog").unwrap();
    *p = p.replace("whole over, k", "whole over, whole *, k");
    assert!(join(&other).unwrap_err().contains("does not have the definitions (op) of system.moonlet"));
}

/// 4 cells share a scale.
struct Four;

impl DType for Four {
    fn name(&self) -> &str {
        "four"
    }
    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / 4
    }
    fn block(&self) -> usize {
        4
    }
    fn adds(&self) -> bool {
        false
    }
    fn precision(&self) -> Precision {
        Precision::Digits(2)
    }
}

/// An element type of another crate goes through split and join, and the rules about it apply.
#[test]
fn element_types_of_another_crate() {
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Four).unwrap();
    let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:8/chip} bf16
  chip:ld2: load W ← ext → W : {hidden:8/chip, ffn:16} four(hidden)
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} bf16 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} bf16 ^  after(chip:m1)
  return y
";
    let files = split_with(text, &known).unwrap();
    assert!(files["p0.prog"].contains("W : {hidden:8/chip, ffn:16} four(hidden)"), "{}", files["p0.prog"]);
    assert_eq!(join_with(&files, &known).unwrap(), text);

    assert!(split(text).unwrap_err().contains("unknown element type 'four'"));
    let cut = split_with(&text.replace("hidden:8/chip", "hidden:4/chip"), &known).unwrap_err();
    assert!(cut.contains("DT3"), "{cut}");
    // a program with another element type is not a part of the system
    let mut other = files;
    let p = other.get_mut("p0.prog").unwrap();
    *p = p.replace("four(hidden)", "f16");
    assert!(join_with(&other, &known).is_err());
}
