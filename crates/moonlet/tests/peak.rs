//! When most of a memory is used (ME4): programs made at random, counted here once more in the plainest way.

mod common;

use moonlet::verify::{verify_file, Peak};
use moonlet::ops::Kind;
use moonlet::{Placed, Size, SystemFile, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
    /// The loops whose rounds make pieces of `h` and of `o`, the outermost first.
    rounds: [Vec<String>; 2],
    memory: usize,
}

impl V {
    fn same_type(&self, o: &V) -> bool {
        (self.shape, self.split, &self.rounds, self.memory) == (o.shape, o.split, &o.rounds, o.memory)
    }
    fn ty(&self) -> String {
        let axes: Vec<_> = SHAPES[self.shape].iter().map(|a| match *a {
            "h" => format!("h:64{}", self.digits(0, self.split)),
            _ => format!("o:10{}", self.digits(1, false)),
        }).collect();
        let same = if self.split { "" } else if self.rounds.iter().all(Vec::is_empty) { " ^" } else { " ^core" };
        format!("{{{}}} f32{same}{}", axes.join(", "), MEMORIES[self.memory])
    }
    fn digits(&self, axis: usize, split: bool) -> String {
        let all: Vec<&str> = split.then_some("core").into_iter().chain(self.rounds[axis].iter().map(|r| r.as_str())).collect();
        match &all[..] {
            [] => String::new(),
            [one] => format!("/{one}"),
            _ => format!("/({})", all.join("·")),
        }
    }
    fn read(&self, split: bool) -> String {
        let axes: Vec<_> = SHAPES[self.shape].iter().map(|a| if *a == "h" { format!("h{}", self.digits(0, split)) } else { format!("o{}", self.digits(1, false)) }).collect();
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
    Pieces,
    PiecesInLoop,
    PiecesOfPieces,
    PiecesAndCarry,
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
        let cut = !x.split && x.shape != 1 && x.rounds[0].is_empty() && self.r.below(4) == 0;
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
                let others: Vec<V> = all.iter().filter(|y| y.memory == x.memory && (y.split == split || y.shape == 1) && (!split || x.shape != 1) && y.rounds == x.rounds).cloned().collect();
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
        if depth > 0 && end.is_empty() {
            self.has.insert(Has::Pieces);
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
        if self.r.below(3) == 0 {
            self.has.insert(Has::PiecesInLoop);
            self.pieces(&mut inside, 1, &end);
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
        reads.extend(read_in(&body, all, &yields));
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

/// Those of `all` that the lines of a body name.
fn read_in(body: &str, all: &[V], yields: &[String]) -> Vec<V> {
    let words: BTreeSet<&str> = body.split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.').chain(yields.iter().map(|y| y.as_str())).collect();
    all.iter().filter(|v| words.contains(v.name.as_str())).cloned().collect()
}

impl Writer {
    /// A loop that goes through the pieces of an axis.
    fn pieces(&mut self, all: &mut Vec<V>, depth: usize, end: &str) {
        self.n += 1;
        let (k, axis) = (self.n, self.r.below(2));
        // o:10 is cut only once, and 64 is enough for three loops
        let can = |v: &V| v.shape != 1 - axis && if axis == 0 { v.rounds[0].len() < 2 } else { v.rounds[1].is_empty() };
        let of: Vec<V> = all.iter().filter(|v| can(v)).cloned().collect();
        if of.is_empty() {
            return;
        }
        let (i, rounds) = (format!("i{k}"), self.r.one([[2, 4], [2, 5]][axis].as_slice()));
        let x = self.r.one(&of);
        if x.rounds.iter().any(|r| !r.is_empty()) {
            self.has.insert(Has::PiecesOfPieces);
        }
        let before = std::mem::take(&mut self.text);
        let mut p = V { name: format!("p{k}{end}"), by: Some((format!("core:q{k}{end}"), depth + 1)), ..x.clone() };
        p.rounds[axis].push(i.clone());
        let read = V { name: x.name.clone(), ..p.clone() }.read(p.split);
        self.line(depth + 1, &format!("q{k}{end}"), &format!("silu {read}"), std::slice::from_ref(&p), &[]);
        let mut inside: Vec<V> = all.iter().chain([&p, &p, &p]).cloned().collect();
        let carried = (self.r.below(2) == 0).then(|| {
            self.has.insert(Has::PiecesAndCarry);
            let first = self.r.one(all);
            (V { name: format!("c{k}{end}"), by: None, ..first.clone() }, first)
        });
        inside.extend(carried.iter().flat_map(|(c, _)| [c.clone(), c.clone()]));
        for _ in 0..self.r.below(5) {
            let v = self.compute(&inside, depth + 1, end);
            inside.extend([v.clone(), v]);
        }
        if depth < 2 && self.r.below(3) == 0 {
            self.pieces(&mut inside, depth + 1, end);
        }
        let mut yields: Vec<V> = vec![];
        if let Some((c, _)) = &carried {
            yields.push(self.r.one(&inside.iter().filter(|v| v.same_type(c)).cloned().collect::<Vec<_>>()));
        }
        let made: Vec<V> = inside.iter().filter(|v| v.rounds[axis].last() == Some(&i)).cloned().collect();
        for _ in 0..1 + self.r.below(2) {
            yields.push(self.r.one(&made));
        }
        let names: Vec<String> = yields.iter().map(|y| y.name.clone()).collect();
        let body = std::mem::replace(&mut self.text, before);
        let mut reads: Vec<V> = carried.iter().map(|(_, f)| f.clone()).collect();
        reads.extend(read_in(&body, all, &names));
        let results: Vec<V> = yields.into_iter().enumerate().map(|(n, mut v)| {
            if v.rounds[axis].last() == Some(&i) {
                v.rounds[axis].pop();
            }
            V { name: format!("r{k}{end}.n{n}"), by: Some((format!("core:lp{k}{end}"), depth)), ..v }
        }).collect();
        let carry = carried.iter().map(|(c, f)| format!(" carry {}={}", c.name, f.name)).collect::<String>();
        self.line(depth, &format!("lp{k}{end}"), &format!("loop {i}:{rounds}{carry}"), &results, &reads);
        self.text += &body;
        writeln!(self.text, "{}yield {}", "  ".repeat(depth + 2), names.join(", ")).unwrap();
        all.extend(results);
    }
}

fn random(seed: u64) -> (String, BTreeSet<Has>) {
    let mut w = Writer { r: Random(seed), n: 0, text: TOP.to_string(), has: BTreeSet::new() };
    let mut all = vec![];
    for i in 0..3 {
        let v = V { name: format!("x{i}"), by: Some((format!("core:ld{i}"), 0)), shape: i, split: false, rounds: [vec![], vec![]], memory: 0 };
        w.line(0, &format!("ld{i}"), &format!("load x{i} ← ext"), std::slice::from_ref(&v), &[]);
        all.push(v);
    }
    for _ in 0..2 + w.r.below(4) {
        match w.r.below(3) {
            0 => w.looped(&mut all),
            1 => w.pieces(&mut all, 0, ""),
            _ => {
                let v = w.compute(&all, 0, "");
                all.push(v);
            }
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

/// A line as it is done in one round. Every value has a number, and its place is in the memory of that name.
#[derive(Default)]
struct Done {
    reads: Vec<usize>,
    makes: Vec<usize>,
    /// What is there only during this line.
    parts: Vec<(String, u64)>,
}

/// Every round of every loop, line by line. What a rule says about loops is written as something that a line makes or reads.
#[derive(Default)]
struct Plain {
    done: Vec<Done>,
    places: Vec<(String, u64)>,
    rounds: HashMap<String, usize>,
}

impl Plain {
    /// The memory and the bytes on both cores of `chip`, or on one core for `l1`, if `splits` are the splits of the axes.
    fn room(&self, ty: &Type, splits: &[&[moonlet::Digit]]) -> (String, u64) {
        let mut cells = 1;
        for (a, split) in ty.axes.iter().zip(splits) {
            let (Size::Exact(n) | Size::Padded { to: n, .. }) = a.size else { panic!("{ty}") };
            let parts: usize = split.iter().map(|d| self.rounds.get(d.level.as_str()).copied().unwrap_or(2)).product();
            assert_eq!(n % parts, 0);
            cells *= n / parts;
        }
        let bytes = 4 * cells as u64;
        let memory = ty.memory.as_ref().map_or("dram", |m| m.as_str()).to_string();
        let bytes = if memory == "l1" { bytes.next_multiple_of(96) } else { 2 * bytes };
        (memory, bytes)
    }

    fn place(&mut self, ty: &Type) -> usize {
        let room = self.room(ty, &ty.axes.iter().map(|a| &a.split[..]).collect::<Vec<_>>());
        self.places.push(room);
        self.places.len() - 1
    }

    fn lines(&mut self, lines: &[Placed], see: &mut HashMap<ValueName, (usize, Type)>) {
        for i in lines.iter().map(|p| &p.instr) {
            let Kind::Loop { rounds, carry } = i.op.kind() else {
                let mut one = Done { reads: i.op.inputs().iter().map(|v| see[*v].0).collect(), ..Done::default() };
                for x in i.op.written_axes() {
                    let ty = &see[&x.value].1;
                    if x.axes.iter().zip(&ty.axes).any(|(r, a)| r.split != a.split) {
                        one.parts.push(self.room(ty, &x.axes.iter().map(|r| &r.split[..]).collect::<Vec<_>>()));
                    }
                }
                for o in i.outs() {
                    one.makes.push(self.place(&o.ty));
                    see.insert(o.name.clone(), (one.makes[one.makes.len() - 1], o.ty.clone()));
                }
                self.done.push(one);
                continue;
            };
            let begin = self.done.len();
            let outside = see.clone();
            let joined: Vec<_> = i.outs().skip(carry.len()).map(|o| (o.name.clone(), (self.place(&o.ty), o.ty.clone()))).collect();
            self.rounds.insert(rounds.name.to_string(), rounds.count);
            let body = &i.bodies[0];
            let mut now: Vec<_> = carry.iter().map(|c| see[&c.first].clone()).collect();
            for _ in 0..rounds.count {
                let mut inside = outside.clone();
                inside.extend(carry.iter().map(|c| c.name.clone()).zip(now));
                self.lines(&body.lines, &mut inside);
                let all: Vec<_> = body.yields.iter().map(|y| inside[y].clone()).collect();
                self.done.last_mut().unwrap().reads.extend(all.iter().map(|v| v.0));
                now = all[..carry.len()].to_vec();
            }
            self.done[begin].makes.extend(joined.iter().map(|(_, v)| v.0));
            // the whole text of the body, so also what loops inside of it read
            let made = |v: &ValueName| body.lines.iter().any(|p| p.instr.outs().any(|o| o.name == *v)) || carry.iter().any(|c| c.name == *v);
            let around = body.lines.iter().flat_map(|p| p.instr.reads()).chain(&body.yields).filter(|v| !made(v)).map(|v| outside[v].0);
            let last = self.done.last_mut().unwrap();
            last.reads.extend(around.chain(joined.iter().map(|(_, v)| v.0)));
            see.extend(i.outs().map(|o| o.name.clone()).zip(now));
            see.extend(joined);
        }
    }
}

/// For every memory the most bytes at one line. The file has no loops over layers.
fn counted(s: &SystemFile) -> BTreeMap<String, u64> {
    let (mut p, mut see) = (Plain::default(), HashMap::new());
    p.lines(&s.sections[0].program.instrs, &mut see);
    let returned = s.sections[0].returns.iter().map(|v| see[v].0);
    p.done.last_mut().unwrap().reads.extend(returned);
    // from the line that makes a value to the last one that reads it
    let mut there: Vec<(usize, usize)> = vec![(0, 0); p.places.len()];
    for (k, l) in p.done.iter().enumerate() {
        l.makes.iter().for_each(|v| there[*v] = (k, k));
        l.reads.iter().for_each(|v| there[*v].1 = k);
    }
    let mut most = BTreeMap::new();
    for now in 0..p.done.len() {
        let mut here: BTreeMap<String, u64> = BTreeMap::new();
        for ((memory, bytes), &(made, last)) in p.places.iter().zip(&there) {
            if made <= now && now <= last {
                *here.entry(memory.clone()).or_default() += bytes;
            }
        }
        p.done[now].parts.iter().for_each(|(m, b)| *here.entry(m.clone()).or_default() += b);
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

/// A program with loops over layers needs what it needs without them.
fn as_without_loops(text: &str) -> (BTreeMap<String, u64>, SystemFile) {
    let flat = SystemFile::parse("x", text).unwrap().unroll_layers().unwrap();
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
    assert!(has.len() == 9 && has.values().all(|n| *n > 50) && different.len() > 100, "{has:?} {}", different.len());
}

#[test]
fn samples() {
    let need = |name: &str| as_without_loops(&common::text(&format!("memory/{name}.system.moonlet"))).0.into_values().collect::<Vec<_>>();
    // counted by hand: dram, scratch and dram, l1, l2
    assert_eq!(need("product"), [4 * (262144 + 32768), 262144 + 131072 + 32768]);
    // x and W, and the result of the loop on every core; in a round a piece of x, of the sum, and what the copy reads of x
    assert_eq!(need("rounds"), [4 * (524288 / 4 + 1048576 / 4 + 524288 + 131072), 1048576 / 4 + 131072 / 4 + 131072]);
    // both sums at the all_reduce; W.l1 and a piece of 8 rows of x and of the sum; both pieces of 64 rows and a piece of 8 of the sum
    assert_eq!(need("two-memories"), [2 * 4 * 256 * 64 * 4, (16 * 64 + 8 * 16 + 8 * 64) * 4, 4 * (64 * 16 + 64 * 64 + 8 * 64) * 4]);
    assert_eq!(need("layers"), [2 * (6 + 5) * 64 * 4, (3 + 3 + 1) * 64 * 4, 2 * 3 * 64 * 4]);
}

/// The most values in `dram` at once, each with 256 bytes on two cores.
fn dram(program: &str) -> u64 {
    let text = format!("{TOP}{program}");
    right(&text)["dram"] / 512
}

/// In `dram`, counted in pieces of 32 cells on two cores.
#[test]
fn what_a_loop_over_pieces_needs() {
    let ld = "  core:ld1: load a ← ext → a : {h:64} f32 ^\n";
    let line = |body: &str| format!("{ld}  core:lp1: loop i:2 → r : {{h:64}} f32 ^  after(core:ld1)\n{body}");
    let e1 = "    core:e1: silu a[h/i] → p : {h:64/i} f32 ^core\n";
    let halves = |text: &str| right(&format!("{TOP}{text}"))["dram"] / 256;
    // a, the place of r, the half of a that is read, and p
    assert_eq!(halves(&line(&format!("{e1}    yield p\n  return r\n"))), 6);
    // p is still there at the end of the round, together with q and s
    let more = "    core:e2: silu p[h/i] → q : {h:64/i} f32 ^core  after(core:e1)\n    core:e3: silu q[h/i] → s : {h:64/i} f32 ^core  after(core:e2)\n";
    assert_eq!(halves(&line(&format!("{e1}{more}    yield p\n  return r\n"))), 7);
    assert_eq!(halves(&line(&format!("{e1}{more}    yield s\n  return r\n"))), 6);
    // a carried value is there until it is read, and the next one until the end of the round
    let scan = format!("{ld}  core:lp1: loop i:2 carry s=a → t : {{h:64}} f32 ^, r : {{h:64}} f32 ^  after(core:ld1)\n    core:e1: silu s[h] → u : {{h:64}} f32 ^\n    core:e2: silu u[h] → v : {{h:64}} f32 ^  after(core:e1)\n    core:e3: mul a[h/i], a[h/i] → p : {{h:64/i}} f32 ^core\n    yield v, p\n  return r\n");
    // a, r, v, the half of a twice, and p
    assert_eq!(halves(&scan), 9);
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
