//! The verifier: programs without mistakes, and rules and corner cases that the ones in `mistakes` do not cover.

mod common;

use common::{rows, system, valid};
use moonlet::{Instr, Placed, System};
use moonlet::verify::{Expected, Rule, SystemFinding, SystemReport};
use std::collections::BTreeSet;
use test_case::test_case;

fn rules(f: &[SystemFinding]) -> BTreeSet<String> {
    f.iter().map(|f| f.rule.to_string()).collect()
}

#[test]
fn valid_has_no_violation() {
    let rows = rows("valid.tsv");
    assert_eq!(rows.len(), 28);
    for r in &rows {
        let got = valid(&r["name"]).verify().unwrap();
        assert_eq!(got.violations, [], "{}", r["name"]);
        // all stages stay among the devices of their groups
        assert!(got.notes.iter().all(|n| n.rule != Rule::L10), "{}", r["name"]);
    }
}

/// Instructions of `chip` on a node of two chips. The value of the last line is returned.
fn chip(text: &str) -> SystemReport {
    let lines: Vec<_> = text.lines().map(|l| format!("chip:{l}")).collect();
    let last: Placed = lines.last().unwrap().parse().unwrap();
    system(valid("hidden-chip").topology, &lines, &last.instr.out.name.to_string()).verify().unwrap()
}

/// The first inputs come from loads; the last line is the one to look at. That its value is returned as it is does not matter here.
fn hits(text: &str) -> (Vec<String>, Vec<String>) {
    let r = chip(text);
    let code = |f: &[SystemFinding]| f.iter().filter(|f| !matches!(f.rule, Rule::RT1 | Rule::RT2 | Rule::RT4 | Rule::LD2)).map(|f| f.rule.to_string()).collect();
    (code(&r.violations), code(&r.notes))
}

/// Rules without a case in `mistakes`: the output must equal the input.
#[test_case("OP2", "e1: rmsnorm x[tok, hidden] over=hidden eps=1e-5 → y : {tok:4} f64 ^  after(chip:ld1)"; "rmsnorm loses an axis")]
#[test_case("OP2", "e1: softmax x[tok, hidden] over=hidden → y : {tok:4, hidden:4/chip} f64  after(chip:ld1)"; "softmax splits an axis")]
#[test_case("OP2", "e1: rotate_half x[tok, hidden] axis=hidden → y : {hidden:4, tok:4} f64 ^  after(chip:ld1)"; "rotate_half changes the order of axes")]
#[test_case("RN2", "e1: rename x[tok, hidden] tok→t → y : {t:4/chip, hidden:4} f64  after(chip:ld1)"; "rename splits an axis")]
#[test_case("RA2", "ld2: load s ← ext → s : {tok:4} f64 ^\ne1: rmsnorm_apply x[tok, hidden/chip], s[tok] over=hidden eps=1e-5 → y : {tok:4, hidden:4} f64 ^  after(chip:ld1, chip:ld2)"; "rmsnorm_apply joins an axis")]
fn output_must_equal_input(rule: &str, lines: &str) {
    let x = if rule == "RA2" { "{tok:4, hidden:4/chip} f64" } else { "{tok:4, hidden:4} f64 ^" };
    assert_eq!(hits(&format!("ld1: load x ← ext → x : {x}\n{lines}\n")).0, [rule]);
}

/// An odd size is PM3. Whether the axis can be used at all comes first.
#[test_case("{tok:4, h:5} f64 ^", "h", &["PM3"]; "an odd size")]
#[test_case("{tok:4, h:6} f64 ^", "h", &[]; "an even size")]
#[test_case("{tok:4, h:5} f64 ^", "tok", &[]; "another axis is odd")]
fn halves_need_an_even_size(ty: &str, axis: &str, rules: &[&str]) {
    assert_eq!(hits(&format!("ld1: load x ← ext → x : {ty}\ne1: rotate_half x[tok, h] axis={axis} → y : {ty}  after(chip:ld1)\n")).0, rules);
}

/// The halves would be those of the padded axis.
#[test]
fn padding_to_an_even_size_does_not_help() {
    let (v, _) = hits("ld1: load x ← ext → x : {tok:4, h:5} f64 ^\npd1: pad x axis=h 5→6 → x.pd : {tok:4, h:5▹6} f64 ^  after(chip:ld1)\ne1: rotate_half x.pd[tok, h] axis=h → y : {tok:4, h:5▹6} f64 ^  after(chip:pd1)\n");
    assert_eq!(v, ["OP1"]);
}

/// `linear` says which operands can be partial sums, and together with which others. What is arithmetically wrong is O3.
/// `x` and `p` are partial sums, `w` is whole and `s` is split.
#[test_case("mul x[tok], w[tok]", "+chip", &[]; "a partial sum times a whole value")]
#[test_case("add x[tok], p[tok]", "+chip", &[]; "two partial sums added")]
// under neither reading does it become whole
#[test_case("mul x[tok], w[tok]", "^", &["OP2"]; "a product that becomes whole")]
#[test_case("add x[tok], w[tok]", "+chip", &["O3"]; "a whole value added to a partial sum")]
#[test_case("mul x[tok], p[tok]", "+chip", &["O3"]; "two partial sums multiplied")]
#[test_case("mul x[tok], s[tok/chip]", "+chip", &["OP1", "O3"]; "a partial sum times a piece")]
#[test_case("silu x[tok]", "+chip", &["O3", "OP2"]; "a function that is not linear")]
fn partial_sums_that_are_read(op: &str, tail: &str, violations: &[&str]) {
    let head = "ld1: load x ← ext → x : {tok:4} f64 +chip\nld2: load w ← ext → w : {tok:4} f64 ^\nld3: load p ← ext → p : {tok:4} f64 +chip\nld4: load s ← ext → s : {tok:4/chip} f64\n";
    let (v, n) = hits(&format!("{head}e1: {op} → y : {{tok:4}} f64 {tail}  after(chip:ld1, chip:ld2, chip:ld3, chip:ld4)\n"));
    assert_eq!((v, n.iter().any(|n| n == "O3")), (violations.iter().map(|v| v.to_string()).collect(), false));
}

/// Cutting a whole axis so that one digit splits two axes is N1.
#[test]
fn cutting_twice_by_one_digit() {
    let (v, n) = hits("ld1: load x ← ext → x : {tok:4, h:4/chip} f64\ne1: silu x[tok/chip, h/chip] → y : {tok:4, h:4/chip} f64  after(chip:ld1)\n");
    assert_eq!((v, n), (vec!["N1".to_string(), "OP2".to_string()], vec!["LD3".to_string()]));
}

/// Outside the core form the state is only noted, not checked, but the rules on names and the topology still apply.
#[test]
fn forms_outside_spec_are_only_noted() {
    let lines = [
        "chip:ld1: load x ← ext at=chip:0 → x.w : {h:4} f64 @chip:0".to_string(),
        "nvswitch:sc1: scatter x.w group=chip root=0 axis=h order=[0 1] → x : {h:4/chip} f64  after(chip:ld1)".to_string(),
    ];
    let r = system(valid("hidden-chip").topology, &lines, "x").verify().unwrap();
    assert_eq!((r.violations, r.notes.iter().filter(|n| n.rule == Rule::Outside).count()), (vec![], 2));
    let (v, n) = hits("ld1: load k ← ext → k : {tok, h:4} f64 ^\ne1: rename k[tok, h] {tok → t:tok ≤ tok} → y : {t, h:4} f64 ^  after(chip:ld1)\n");
    assert_eq!((v, n.iter().all(|r| r == "outside")), (vec![], true));
}

/// Eight chips as 4 · 2 devices, and a partial sum over the digits `partial`. The groups of each stage are given.
fn staged(partial: &str, rest: &str, stages: &[Vec<Vec<usize>>]) -> Vec<(String, String)> {
    let t = "topology\n  level chip device\n  level node = chip × 8  pcie bw=64\n\nprogram\n  split chip = chip.a:4 × chip.b:2\n";
    let split = partial.replace(" +", "·").replace('+', "");
    let split = if split.contains('·') { format!("({split})") } else { split };
    let mut text = format!("{t}  chip:ld1: load x ← ext → x : {{t:3, h:8/{split}}} f64{rest}\n  chip:m1: matmul x[t, h/{split}], x[t, h/{split}] contract=h → y0 : {{t:3}} f64 {partial}{rest}  after(chip:ld1)\n");
    for (k, sets) in stages.iter().enumerate() {
        // the first group is written in number order, and all others in the same way; `order` says how they add
        let mut places: Vec<usize> = (0..sets[0].len()).collect();
        places.sort_by_key(|p| sets[0][*p]);
        let order = (0..places.len()).map(|p| places.iter().position(|q| *q == p).unwrap().to_string()).collect::<Vec<_>>().join(" ");
        let sets: Vec<Vec<usize>> = sets.iter().map(|s| places.iter().map(|p| s[*p]).collect()).collect();
        let groups: String = sets.iter().map(|s| format!("{{{}}}", s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "))).collect();
        let tail = if k + 1 == stages.len() { "^".to_string() } else { format!("{partial}{rest}") };
        let after = if k == 0 { "chip:m1".to_string() } else { format!("pcie:ar{k}") };
        text += &format!("  pcie:ar{}: all_reduce y{k} group=chip[{groups}] op=sum order=[{order}] → y{} : {{t:3}} f64 {tail}  after({after})\n", k + 1, k + 1);
    }
    let s = System::parse("staged", &format!("{text}  return y{}\n", stages.len())).unwrap_or_else(|e| panic!("{e}\n{text}"));
    s.verify().unwrap().violations.iter().map(|v| (v.rule.to_string(), v.detail.clone())).collect()
}

/// Numbers that are made from a seed.
struct Below(u64);

impl Below {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    /// Of very different sizes, so that the order of a sum shows.
    fn number(&mut self) -> f64 {
        let n = 1.0 + self.next() as f64 / (1u64 << 31) as f64;
        n * 2f64.powi(self.below(60) as i32) * if self.below(2) == 0 { 1.0 } else { -1.0 }
    }
    fn shuffle(&mut self, all: &mut [usize]) {
        (1..all.len()).rev().for_each(|i| all.swap(i, self.below(i + 1)));
    }
    /// One to three stages over 8 devices.
    fn stages(&mut self) -> Vec<Vec<Vec<usize>>> {
        let one = |r: &mut Below| {
            let mut all: Vec<usize> = (0..8).collect();
            // half of the time any order, otherwise neighbours in one of the binary digits
            let step = [1, 2, 4][r.below(3)];
            if r.below(2) == 0 { r.shuffle(&mut all) } else { all.sort_by_key(|d| (d & !step, d & step)) }
            all.chunks([2, 2, 4, 8][r.below(4)]).map(<[_]>::to_vec).collect()
        };
        (0..1 + self.below(3)).map(|_| one(self)).collect()
    }
}

/// What every device has after the stages, if it adds what the devices of its set have, in their order.
fn after<T: Copy>(stages: &[Vec<Vec<usize>>], mut have: Vec<T>, add: impl Fn(T, T) -> T) -> Vec<T> {
    for sets in stages {
        let old = have.clone();
        sets.iter().for_each(|s| s.iter().for_each(|d| have[*d] = s.iter().map(|e| old[*e]).reduce(&add).unwrap()));
    }
    have
}

/// Which part of the sum the devices have at the start: device d has part d / per % parts.
const PARTIAL: [(&str, &str, usize, usize); 3] = [("+chip.a", " ^chip.b", 2, 4), ("+chip.b", " ^chip.a", 1, 2), ("+chip.a +chip.b", "", 1, 8)];

/// Whether every device has every part once at the end.
fn whole(stages: &[Vec<Vec<usize>>], per: usize, parts: usize) -> bool {
    // a number in which every part has a place of its own
    let one = |k: usize| 1000u128.pow(k as u32);
    after(stages, (0..8).map(|d| one(d / per % parts)).collect(), |a, b| a + b).iter().all(|h| *h == (0..parts).map(one).sum())
}

/// Stages have the whole sum exactly if every device has it at the end, which is computed here with numbers.
#[test]
fn stages_are_right_if_the_sum_is() {
    let mut r = Below(7);
    for (partial, rest, per, parts) in PARTIAL {
        let (mut good, mut bad) = (0, 0);
        for _ in 0..600 {
            let stages = r.stages();
            let found = staged(partial, rest, &stages);
            let rule = if rest.is_empty() { "AR5" } else { "L9" };
            assert!(found.iter().all(|(r, _)| r == rule) && found.len() < 2, "{partial}: {stages:?}: {found:?}");
            let right = whole(&stages, per, parts);
            assert_eq!(found.iter().all(|(_, why)| why.contains("in the same order")), right, "{partial}: {stages:?}: {found:?}");
            *if right { &mut good } else { &mut bad } += 1;
        }
        assert!(good > 5 && bad > 300, "{partial}: {good} right, {bad} wrong");
    }
}

/// Of stages with the whole sum, those are accepted that give all devices the same bits for all numbers. If they are refused, there are
/// numbers that show it.
#[test]
fn stages_are_accepted_if_the_bits_are_the_same() {
    let mut r = Below(11);
    for (partial, rest, per, parts) in PARTIAL {
        let (mut same, mut other) = (0, 0);
        while same + other < 200 {
            let mut stages = r.stages();
            if !whole(&stages, per, parts) {
                continue;
            }
            // the order within a set changes nothing about who adds what
            if r.below(3) > 0 {
                stages.iter_mut().flatten().for_each(|s| r.shuffle(s));
            }
            let differs = (0..300).any(|_| {
                let numbers: Vec<f64> = (0..parts).map(|_| r.number()).collect();
                let have = after(&stages, (0..8).map(|d| numbers[d / per % parts]).collect(), |a, b| a + b);
                have.iter().any(|h| h.to_bits() != have[0].to_bits())
            });
            let found = staged(partial, rest, &stages);
            assert_eq!(!found.is_empty(), differs, "{partial}: {stages:?}: {found:?}");
            *if differs { &mut other } else { &mut same } += 1;
        }
        // with two parts, a + b is b + a
        assert!(same > 20 && (other > 20) == (parts > 2), "{partial}: {same} the same, {other} not");
    }
}

/// Devices that do not hold a value have no part of it.
#[test]
fn stages_with_an_owner() {
    let own = " @chip.b:0";
    let end = |groups: &str| {
        let t = "topology\n  level chip device\n  level node = chip × 8  pcie bw=64\n\nprogram\n  split chip = chip.a:4 × chip.b:2\n";
        let text = format!("{t}  chip:ld1: load x ← ext → x : {{t:3, h:8/chip.a}} f64{own}\n  chip:m1: matmul x[t, h/chip.a], x[t, h/chip.a] contract=h → y.p : {{t:3}} f64 +chip.a{own}  after(chip:ld1)\n  pcie:ar1: all_reduce y.p group=chip[{groups}] op=sum order=[0 1 2 3] → y : {{t:3}} f64 ^chip.a{own}  after(chip:m1)\n  return y\n");
        rules(&System::parse("owner", &text).unwrap().verify().unwrap().violations)
    };
    assert_eq!(end("{0 2 4 6}{1 3 5 7}"), BTreeSet::new());
    assert_eq!(end("{0 3 4 7}{1 2 5 6}"), BTreeSet::from(["L9".to_string()]));
}

/// `all_gather` is accepted exactly if every cell gets the place that the type of the result gives it. The cells are gathered here with
/// numbers: over one digit or several, with other levels in the split, and with padding.
#[test]
fn gathers_are_right_if_the_cells_are() {
    // outermost first: count, and how far one step goes in the device number. Together 24 devices
    let digits = [("node", 2, 12), ("chip.a", 3, 4), ("chip.b", 4, 1)];
    let mut seed = 11u64;
    let mut below = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    let (mut good, mut bad, mut padded) = ([0; 3], [0; 3], 0);
    for _ in 0..3000 {
        let mut split = digits.to_vec();
        (1..3).rev().for_each(|i| split.swap(i, below(i + 1)));
        split.truncate(1 + below(3));
        // the last digits of one level are gathered
        let level = |d: &(&str, usize, usize)| d.0.split('.').next().unwrap().to_string();
        let group = level(split.last().unwrap());
        if split.iter().skip_while(|d| level(d) != group).any(|d| level(d) != group) {
            continue; // AG3
        }
        let (rest, hit): (Vec<_>, Vec<_>) = split.iter().copied().partition(|d| level(d) != group);
        let count = |ds: &[(&str, usize, usize)]| ds.iter().map(|d| d.1).product::<usize>();
        let (n, pieces) = (count(&hit), count(&split));
        let size = pieces * (1 + below(2)) - below(2).min(pieces - 1);
        let to = size.div_ceil(pieces) * pieces;
        // the devices of the group of device 0, by number
        let mut members: Vec<usize> = (0..24).filter(|d| digits.iter().all(|x| hit.contains(x) || d / x.2 % x.1 == 0)).collect();
        members.sort_unstable();
        let mut order: Vec<usize> = (0..n).collect();
        match below(3) {
            0 => (1..n).rev().for_each(|i| order.swap(i, below(i + 1))),
            1 => order.sort_by_key(|k| hit.iter().fold(0, |p, x| p * x.1 + members[*k] / x.2 % x.1)),
            _ => {}
        }
        // a device has the cells of its piece, before and after
        let cells = |d: usize, ds: &[(&str, usize, usize)]| {
            let (piece, width) = (ds.iter().fold(0, |p, x| p * x.1 + d / x.2 % x.1), to / count(ds));
            (piece * width..(piece + 1) * width).collect::<Vec<_>>()
        };
        let got: Vec<usize> = order.iter().flat_map(|k| cells(members[*k], &split)).collect();
        let right = got == cells(members[0], &rest);

        let name = |ds: &[(&str, usize, usize)]| match ds {
            [] => String::new(),
            [d] => format!("/{}", d.0),
            _ => format!("/({})", ds.iter().map(|d| d.0).collect::<Vec<_>>().join("·")),
        };
        let written = if to == size { size.to_string() } else { format!("{size}▹{to}") };
        let marks = |ds: &[(&str, usize, usize)]| match ds {
            [] => " ^".to_string(),
            _ => ["node", "chip.a", "chip.b"].iter().filter(|d| ds.iter().all(|x| x.0 != **d)).map(|d| format!(" ^{d}")).collect(),
        };
        let named = if hit.len() == 1 { hit[0].0 } else { &group };
        let link = if group == "chip" { "pcie" } else { "ib" };
        let mut text = "topology\n  level chip device\n  level node = chip × 12  pcie bw=64\n  level pod = node × 2  ib bw=9\n\nprogram\n  split chip = chip.a:3 × chip.b:4\n".to_string();
        let last = if to == size {
            text += &format!("  chip:ld1: load x ← ext → x : {{h:{size}{}}} f64{}\n", name(&split), marks(&split));
            ("x", "chip:ld1")
        } else {
            text += &format!("  chip:ld1: load x ← ext → x : {{h:{size}}} f64 ^\n  chip:pd1: pad x axis=h {size}→{to} → x.pd : {{h:{written}{}}} f64{}  after(chip:ld1)\n", name(&split), marks(&split));
            ("x.pd", "chip:pd1")
        };
        let order = order.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" ");
        text += &format!("  {link}:ag1: all_gather {} group={named} axis=h order=[{order}] → y : {{h:{written}{}}} f64{}  after({})\n  return y\n", last.0, name(&rest), marks(&rest), last.1);
        let s = System::parse("gather", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let found = rules(&s.verify().unwrap().violations);
        assert_eq!(found, if right { BTreeSet::new() } else { BTreeSet::from(["AG5".to_string()]) }, "{text}");
        let kind = if hit.len() == 1 { 0 } else if hit[0].0 == "chip.a" { 1 } else { 2 };
        if right { good[kind] += 1 } else { bad[kind] += 1 }
        padded += (to > size) as usize;
    }
    assert!(good.iter().chain(&bad).all(|n| *n > 50) && padded > 500, "{good:?} {bad:?} {padded}");
}

/// For generators: the types of the inputs alone give the output state.
#[test]
fn transfer_derives_the_output() {
    let i: Instr = "m1: matmul x[tok, h/chip], W[h/chip, f] contract=h → y : {} f64".parse().unwrap();
    let ty = |s: &str| format!("ld1: load x ← ext → x : {s}").parse::<Instr>().unwrap().out.ty;
    // x is whole but is read cut
    let t = i.op.infer_result(&[&ty("{tok:8, h:4} f64 ^chip @node:0"), &ty("{h:4/chip, f:16} f64")]);
    assert_eq!((t.broken, t.open), (vec![], vec![]));
    let Some(Expected::Exact(s)) = t.expected else { panic!() };
    assert_eq!(s.to_string(), "{tok:8, f:16} f64 +chip @node:0");
}
