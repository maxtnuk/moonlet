//! When most of a memory is used (ME4): programs made at random, counted here once more in the plainest way.

mod common;

use moonlet::verify::{verify_file, Peak};
use moonlet::{Size, System, SystemFile, Type};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

const TOP: &str = "topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of chip  dram size=1GiB
  memory l2 of chip  scratchpad size=1GiB  from dram
  memory l1 of core  scratchpad size=1GiB align=96  from l2

program
";
const MEMORIES: [&str; 3] = ["", " in l2", " in l1"];
const SHAPES: [&[&str]; 3] = [&["h"], &["o"], &["h", "o"]];

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }
    fn one<T: Clone>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())].clone()
    }
}

/// A value: its name, the place of its axes in SHAPES, whether `h` is split, and the place of its memory.
#[derive(Clone, Debug)]
struct V {
    name: String,
    /// The line that makes it, and the depth of that line. A loop carries it if there is none.
    by: Option<(String, usize)>,
    shape: usize,
    split: bool,
    memory: usize,
}

impl V {
    fn same_type(&self, o: &V) -> bool {
        (self.shape, self.split, self.memory) == (o.shape, o.split, o.memory)
    }
    fn ty(&self) -> String {
        let axes: Vec<_> = SHAPES[self.shape].iter().map(|a| match *a {
            "h" => format!("h:64{}", if self.split { "/core" } else { "" }),
            _ => "o:10".to_string(),
        }).collect();
        format!("{{{}}} f32{}{}", axes.join(", "), if self.split { "" } else { " ^" }, MEMORIES[self.memory])
    }
    fn read(&self, split: bool) -> String {
        let axes: Vec<_> = SHAPES[self.shape].iter().map(|a| if *a == "h" && split { "h/core" } else { a }).collect();
        format!("{}[{}]", self.name, axes.join(", "))
    }
}

/// What the programs must have between them, or the test says little.
#[derive(Debug, Default, PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
enum Has {
    #[default]
    Loop,
    OutsideReadInLoop,
    FirstReadAfterLoop,
    Cut,
    YieldsOfOutside,
}

struct Writer {
    r: Random,
    n: usize,
    text: String,
    has: BTreeSet<Has>,
}

impl Writer {
    /// One instruction, whose names end with `end`. `all` are the values that it can read.
    fn compute(&mut self, all: &[V], depth: usize, end: &str) -> V {
        self.n += 1;
        let (k, x) = (self.n, self.r.one(all));
        let cut = !x.split && x.shape != 1 && self.r.below(4) == 0;
        let split = x.split || cut;
        let (mut reads, mut v) = (vec![x.clone()], V { name: format!("v{k}{end}"), by: Some((format!("core:i{k}{end}"), depth)), split, ..x.clone() });
        let mut op = format!("silu {}", x.read(split));
        match self.r.below(4) {
            0 | 1 => {
                v.memory = [1, self.r.one(&[0, 2]), 1][x.memory];
                op = format!("copy {}", x.read(split));
            }
            2 => {
                // both have the same split, and what they share
                let others: Vec<V> = all.iter().filter(|y| y.memory == x.memory && (y.split == split || y.shape == 1) && (!split || x.shape != 1)).cloned().collect();
                if !others.is_empty() {
                    let y = self.r.one(&others);
                    v.shape = if x.shape == y.shape { x.shape } else { 2 };
                    // the axes come in the order in which they are read
                    if !(x.shape == 1 && v.shape == 2) {
                        op = format!("mul {}, {}", x.read(split), y.read(y.split));
                        reads.push(y);
                    } else {
                        v.shape = x.shape;
                    }
                }
            }
            _ => {}
        }
        if cut {
            self.has.insert(Has::Cut);
        }
        if depth > 0 && reads.iter().any(|v| v.by.as_ref().is_some_and(|b| b.1 == 0)) {
            self.has.insert(Has::OutsideReadInLoop);
        }
        self.line(depth, &format!("i{k}{end}"), &op, std::slice::from_ref(&v), &reads);
        v
    }

    fn line(&mut self, depth: usize, id: &str, op: &str, made: &[V], reads: &[V]) {
        let mut after: Vec<String> = vec![];
        for (by, _) in reads.iter().filter_map(|v| v.by.as_ref()).filter(|b| b.1 == depth) {
            if !after.contains(by) {
                after.push(by.clone());
            }
        }
        let made: Vec<_> = made.iter().map(|v| format!("{} : {}", v.name, v.ty())).collect();
        let after = if after.is_empty() { String::new() } else { format!("  after({})", after.join(", ")) };
        writeln!(self.text, "{}core:{id}: {op} → {}{after}", "  ".repeat(depth + 1), made.join(", ")).unwrap();
    }

    fn looped(&mut self, all: &mut Vec<V>) {
        self.n += 1;
        let k = self.n;
        let (l, end) = (format!("n{k}"), format!("@n{k}"));
        let (rounds, carries) = (1 + self.r.below(4), 1 + self.r.below(3));
        let first: Vec<V> = (0..carries).map(|_| self.r.one(all)).collect();
        let carried: Vec<V> = first.iter().enumerate().map(|(i, v)| V { name: format!("c{k}{end}.n{i}"), by: None, ..v.clone() }).collect();
        let before = std::mem::take(&mut self.text);
        let mut inside: Vec<V> = all.iter().chain(&carried).chain(&carried).cloned().collect();
        for _ in 0..1 + self.r.below(5) {
            let v = self.compute(&inside, 1, &end);
            inside.extend([v.clone(), v]);
        }
        let mut yields = vec![];
        for c in &carried {
            let same: Vec<V> = inside.iter().filter(|v| v.same_type(c)).cloned().collect();
            let made: Vec<V> = same.iter().filter(|v| v.by.as_ref().is_some_and(|b| b.1 == 1)).cloned().collect();
            let y = if made.is_empty() || self.r.below(4) == 0 { self.r.one(&same) } else { self.r.one(&made) };
            if y.by.as_ref().is_some_and(|b| b.1 == 0) {
                self.has.insert(Has::YieldsOfOutside);
            }
            yields.push(y.name);
        }
        let body = std::mem::replace(&mut self.text, before);
        // what the body reads from around the loop
        let mut reads = first.clone();
        reads.extend(all.iter().filter(|v| body.contains(&format!("{}[", v.name)) || yields.contains(&v.name)).cloned());
        let results: Vec<V> = first.iter().enumerate().map(|(i, v)| V { name: format!("r{k}.n{i}"), by: Some((format!("core:lp{k}"), 0)), ..v.clone() }).collect();
        let carry: Vec<_> = carried.iter().zip(&first).map(|(c, f)| format!("{}={}", c.name, f.name)).collect();
        self.line(0, &format!("lp{k}"), &format!("loop {l}:{rounds} carry {}", carry.join(", ")), &results, &reads);
        self.text += &body;
        writeln!(self.text, "    yield {}", yields.join(", ")).unwrap();
        self.has.insert(Has::Loop);
        // one of the values that it began with is read again
        if self.r.below(2) == 0 {
            let v = self.compute(&first, 0, "");
            self.has.insert(Has::FirstReadAfterLoop);
            all.push(v);
        }
        all.extend(results);
    }
}

fn random(seed: u64) -> (String, BTreeSet<Has>) {
    let mut w = Writer { r: Random(seed), n: 0, text: TOP.to_string(), has: BTreeSet::new() };
    let mut all = vec![];
    for i in 0..3 {
        let v = V { name: format!("x{i}"), by: Some((format!("core:ld{i}"), 0)), shape: i, split: false, memory: 0 };
        w.line(0, &format!("ld{i}"), &format!("load x{i} ← ext"), std::slice::from_ref(&v), &[]);
        all.push(v);
    }
    for _ in 0..2 + w.r.below(4) {
        if w.r.below(2) == 0 {
            w.looped(&mut all);
        } else {
            let v = w.compute(&all, 0, "");
            all.push(v);
        }
    }
    let last = w.r.one(&all.iter().filter(|v| v.memory == 0).cloned().collect::<Vec<_>>());
    writeln!(w.text, "  return {}", last.name).unwrap();
    (w.text, w.has)
}

fn peaks(text: &str) -> Vec<Peak> {
    let s = SystemFile::parse("x", text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(s.to_string(), text);
    let r = verify_file(&s).unwrap();
    assert_eq!(r.violations, [], "{text}");
    r.peaks
}

/// The bytes on both cores of `chip`, or on one core for `l1`.
fn room(ty: &Type, split: bool) -> u64 {
    let axes = ty.axes.iter().map(|a| match a.size {
        Size::Exact(n) if a.name.as_str() == "h" && split => n as u64 / 2,
        Size::Exact(n) => n as u64,
        _ => panic!("{ty}"),
    });
    let bytes = 4 * axes.product::<u64>();
    if ty.memory.as_ref().is_some_and(|m| m.as_str() == "l1") { bytes.next_multiple_of(96) } else { 2 * bytes }
}

/// For every memory the most bytes at one line. Looks at all lines for every line.
fn counted(s: &System) -> BTreeMap<String, u64> {
    let lines: Vec<_> = s.program.instrs.iter().map(|p| &p.instr).collect();
    let mut most = BTreeMap::new();
    for now in 0..lines.len() {
        let mut here: BTreeMap<String, u64> = BTreeMap::new();
        let place = |ty: &Type| ty.memory.as_ref().map_or("dram".to_string(), |m| m.to_string());
        for (made, v) in lines.iter().enumerate().flat_map(|(i, l)| l.outs().map(move |o| (i, o))) {
            let last = lines.iter().rposition(|l| l.op.inputs().contains(&&v.name)).unwrap_or(made);
            if made <= now && (now <= last || s.returns == v.name) {
                *here.entry(place(&v.ty)).or_default() += room(&v.ty, v.ty.axes.iter().any(|a| !a.split.is_empty()));
            }
        }
        for x in lines[now].op.written_axes() {
            let ty = &lines.iter().flat_map(|l| l.outs()).find(|o| o.name == x.value).unwrap().ty;
            if x.axes.iter().zip(&ty.axes).any(|(r, a)| r.split != a.split) {
                *here.entry(place(ty)).or_default() += room(ty, true);
            }
        }
        for (m, n) in here {
            let most: &mut u64 = most.entry(m).or_default();
            *most = n.max(*most);
        }
    }
    most
}

fn bytes(all: &[Peak]) -> BTreeMap<String, u64> {
    all.iter().filter(|p| p.bytes > 0).map(|p| (p.memory.to_string(), p.bytes)).collect()
}

/// A program with loops needs what it needs without them.
fn as_without_loops(text: &str) -> (BTreeMap<String, u64>, System) {
    let flat = System::parse("x", text).unwrap().unroll().unwrap();
    let (a, b) = (peaks(text), peaks(&flat.to_string()));
    let but_for_the_line = |all: &[Peak]| all.iter().map(|p| Peak { line: 0, at: p.round.clone(), ..p.clone() }).collect::<Vec<_>>();
    assert_eq!(but_for_the_line(&a), but_for_the_line(&b), "{text}");
    for p in &a {
        assert_eq!(p.values.iter().map(|v| v.bytes()).sum::<u64>(), p.bytes, "{text}");
        let line = text.lines().nth(p.line - 1).unwrap().trim_start();
        assert!(line.starts_with(&format!("{}: ", p.at)), "{} is not '{line}'", p.at);
    }
    (bytes(&a), flat)
}

/// The same for one with the topology above, which is also counted here.
fn right(text: &str) -> BTreeMap<String, u64> {
    let (all, flat) = as_without_loops(text);
    assert_eq!(all, counted(&flat), "{text}");
    all
}

#[test]
fn programs_made_at_random() {
    let (mut has, mut different) = (BTreeMap::<Has, usize>::new(), BTreeSet::new());
    for seed in 0..600 {
        let (text, h) = random(seed);
        h.into_iter().for_each(|h| *has.entry(h).or_default() += 1);
        different.insert(right(&text));
    }
    assert!(has.len() == 5 && has.values().all(|n| *n > 50) && different.len() > 100, "{has:?} {}", different.len());
}

#[test]
fn samples() {
    let need = |name: &str| as_without_loops(&common::text(&format!("memory/{name}.system.moonlet"))).0.into_values().collect::<Vec<_>>();
    // counted by hand: dram, scratch and dram, l1, l2
    assert_eq!(need("product"), [4 * (262144 + 32768), 262144 + 131072 + 32768]);
    assert_eq!(need("layers"), [2 * (6 + 5) * 64 * 4, (3 + 3 + 1) * 64 * 4, 2 * 3 * 64 * 4]);
}

/// The most values in `dram` at once, each with 256 bytes on two cores.
fn dram(program: &str) -> u64 {
    let text = format!("{TOP}{program}");
    right(&text)["dram"] / 512
}

#[test]
fn what_a_loop_needs() {
    let ld = "  core:ld1: load a ← ext → a : {h:64} f32 ^\n";
    let two = "  core:ld1: load a ← ext → a : {h:64} f32 ^\n  core:ld2: load b ← ext → b : {h:64} f32 ^\n";
    let lp = "  core:lp1: loop l:3 carry c@l=a → r : {h:64} f32 ^  after(core:ld1)\n    core:e1@l: silu c@l[h] → d@l : {h:64} f32 ^\n    yield d@l\n";
    // what goes into a round and what comes out
    assert_eq!(dram(&format!("{ld}{lp}  return r\n")), 2);
    // the first value is read again after the loop
    assert_eq!(dram(&format!("{ld}{lp}  core:e2: add r[h], a[h] → y : {{h:64}} f32 ^  after(core:lp1, core:ld1)\n  return y\n")), 3);
    // every round reads a value from around the loop
    let mul = lp.replace("after(core:ld1)", "after(core:ld1, core:ld2)").replace("silu c@l[h]", "mul c@l[h], b[h]");
    assert_eq!(dram(&format!("{two}{mul}  return r\n")), 3);
    // values of the body that are never there together
    let chain = lp.replace("    yield d@l", "    core:e3@l: silu d@l[h] → e@l : {h:64} f32 ^  after(core:e1@l)\n    core:e4@l: silu e@l[h] → f@l : {h:64} f32 ^  after(core:e3@l)\n    yield f@l");
    assert_eq!(dram(&format!("{ld}{chain}  return r\n")), 2);
}
