//! The verifier: every sample of `corpus` gets the verdict of its class, plus rules and corner cases the samples do not cover.

mod common;

use common::{rows, sample, system, valid};
use moonlet::verify::*;
use moonlet::*;
use std::collections::{BTreeMap, BTreeSet};

fn rules(f: &[SystemFinding]) -> BTreeSet<String> {
    f.iter().map(|f| f.rule.to_string()).collect()
}

#[test]
fn valid_has_no_violation() {
    let rows = rows("valid.tsv");
    assert_eq!(rows.len(), 20);
    for r in &rows {
        let got = verify_system(&valid(&r["name"])).unwrap();
        assert_eq!(got.violations, [], "{}", r["name"]);
        // the second stage of a ring of 4 joins devices that are not next to each other
        let through: Vec<_> = got.notes.iter().filter(|n| n.rule == Rule::L10).map(|n| n.detail.as_str()).collect();
        let want: &[&str] = if r["name"] == "stage-ring" { &["wire links do not join the group {0 2} of chip among themselves: what it sends goes through other devices"] } else { &[] };
        assert_eq!(through, want, "{}", r["name"]);
    }
}

/// T and L: the rule is reported as broken. V: nothing is. U: nothing is, but there is a note that the base does not have.
#[test]
fn invalid_falls_in_its_class() {
    let (mut wrong, mut seen, mut unreadable) = (vec![], BTreeMap::new(), vec![]);
    for r in rows("invalid.tsv") {
        let (name, rule, class) = (&r["name"], &r["rule"], &r["class"]);
        *seen.entry(class.clone()).or_insert(0) += 1;
        // the rules of SPEC 3.5 are those that need the topology
        assert_eq!(class == "L", rule.starts_with('L') && rule[1..].parse::<u8>().is_ok(), "{name}");
        let (v, notes) = match sample(&format!("invalid/{name}")) {
            Ok(s) => {
                let got = verify_system(&s).unwrap();
                let base = verify_system(&valid(&r["base"])).unwrap().notes;
                let new: Vec<_> = got.notes.into_iter().filter(|n| base.iter().all(|b| (b.rule, &b.at) != (n.rule, &n.at))).collect();
                (rules(&got.violations), rules(&new))
            }
            Err(e) => {
                unreadable.push(name.clone());
                (BTreeSet::from([e.rule.unwrap().to_string()]), BTreeSet::new())
            }
        };
        let ok = match class.as_str() {
            "T" | "L" => v.contains(rule),
            "V" => v.is_empty(),
            "U" => v.is_empty() && notes.contains(rule),
            _ => panic!("{class}"),
        };
        if !ok {
            wrong.push(format!("{name} ({class} {rule}): {v:?}, notes {notes:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(seen, BTreeMap::from([("T".into(), 70), ("L".into(), 10), ("V".into(), 5), ("U".into(), 5)]));
    assert_eq!(unreadable, ["f1-brace", "f1-wait-tail", "f2-op", "ag4-no-order", "ar3-op"]);
}

/// Instructions of `chip` on a node of two chips. The value of the last line is returned.
fn chip(text: &str) -> SystemReport {
    let lines: Vec<_> = text.lines().map(|l| format!("chip:{l}")).collect();
    let last: Placed = lines.last().unwrap().parse().unwrap();
    verify_system(&system(valid("hidden-chip").topology, &lines, &last.instr.out.name.to_string())).unwrap()
}

/// The first inputs come from loads; the last line is the one to look at.
fn hits(text: &str) -> (Vec<String>, Vec<String>) {
    let r = chip(text);
    let code = |f: &[SystemFinding]| f.iter().filter(|f| !matches!(f.rule, Rule::RT1 | Rule::RT2 | Rule::N5 | Rule::LD2)).map(|f| f.rule.to_string()).collect();
    (code(&r.violations), code(&r.notes))
}

/// Rules without a sample in the corpus: the output must equal the input.
#[test]
fn output_must_equal_input() {
    for (rule, line) in [
        ("NM2", "e1: rmsnorm x[tok, hidden] over=hidden eps=1e-5 → y : {tok:4} f64 ^  after(chip:ld1)"),
        ("NM2", "e1: softmax x[tok, hidden] over=hidden → y : {tok:4, hidden:4/chip} f64  after(chip:ld1)"),
        ("PM2", "e1: rotate_half x[tok, hidden] axis=hidden → y : {hidden:4, tok:4} f64 ^  after(chip:ld1)"),
        ("RN2", "e1: rename x[tok, hidden] tok→t → y : {t:4/chip, hidden:4} f64  after(chip:ld1)"),
    ] {
        assert_eq!(hits(&format!("ld1: load x ← ext → x : {{tok:4, hidden:4}} f64 ^\n{line}\n")).0, [rule], "{line}");
    }
    let two = "ld1: load x ← ext → x : {tok:4, h:4/chip} f64\nld2: load s ← ext → s : {tok:4} f64 ^\n";
    assert_eq!(hits(&format!("{two}e1: rmsnorm_apply x[tok, h/chip], s[tok] over=h n=4 eps=1e-5 → y : {{tok:4, h:4}} f64 ^  after(chip:ld1, chip:ld2)\n")).0, ["RA2"]);
}

/// An odd size is PM3. Whether the axis can be used at all comes first.
#[test]
fn halves_need_an_even_size() {
    let rotate = |size: &str, axis: &str| hits(&format!("ld1: load x ← ext → x : {{tok:4, h:{size}}} f64 ^\n{axis} → y : {{tok:4, h:{size}}} f64 ^  after(chip:ld1)\n")).0;
    let none: Vec<String> = vec![];
    assert_eq!(rotate("5", "e1: rotate_half x[tok, h] axis=h"), ["PM3"]);
    assert_eq!(rotate("6", "e1: rotate_half x[tok, h] axis=h"), none);
    assert_eq!(rotate("5", "e1: rotate_half x[tok, h] axis=tok"), none);
    // padding to an even size does not help: the halves would be those of the padded axis
    let (v, _) = hits("ld1: load x ← ext → x : {tok:4, h:5} f64 ^\npd1: pad x axis=h 5→6 value=0 → x.pd : {tok:4, h:5▹6{0}} f64 ^  after(chip:ld1)\ne1: rotate_half x.pd[tok, h] axis=h → y : {tok:4, h:5▹6{0}} f64 ^  after(chip:pd1)\n");
    assert_eq!(v, ["PM1"]);
}

/// SPEC 6.4: multiplying a partial sum, or adding two equal kinds, is not called a violation. What is arithmetically wrong is O3.
#[test]
fn partial_through_linear_ops_is_open() {
    let head = "ld1: load x ← ext → x : {tok:4} f64 +chip\nld2: load w ← ext → w : {tok:4} f64 ^\nld3: load p ← ext → p : {tok:4} f64 +chip\nld4: load s ← ext → s : {tok:4/chip} f64\n";
    let run = |op: &str, tail: &str| hits(&format!("{head}e1: {op} → y : {{tok:4}} f64 {tail}  after(chip:ld1, chip:ld2, chip:ld3, chip:ld4)\n"));
    let none: Vec<String> = vec![];
    assert_eq!(run("mul x[tok], w[tok]", "+chip"), (none.clone(), vec!["O3".to_string()]));
    assert_eq!(run("add x[tok], p[tok]", "+chip"), (none.clone(), vec!["O3".to_string()]));
    // under neither reading does it become whole
    assert_eq!(run("mul x[tok], w[tok]", "^").0, ["EW2"]);
    assert_eq!(run("add x[tok], w[tok]", "+chip").0, ["O3"]);
    assert_eq!(run("mul x[tok], p[tok]", "+chip").0, ["O3"]);
    assert_eq!(run("mul x[tok], s[tok/chip]", "+chip").0, ["EW1", "O3"]);
    assert_eq!(run("silu x[tok]", "+chip").0, ["O3", "AP1"]);
}

/// SPEC 6.5: the value of padding that is thrown away is undecided; if it is summed, it must be 0.
#[test]
fn pad_value_matters_only_when_summed() {
    let head = "ld1: load x ← ext → x : {tok:4, h:4} f64 ^\nld2: load W ← ext → W : {h2:6, f:2} f64 ^\npd1: pad x axis=h 4→6 value=1 → x.pd : {tok:4, h:4▹6{1}} f64 ^  after(chip:ld1)\n";
    let (v, n) = hits(&format!("{head}tr1: trim x.pd axis=h → y : {{tok:4, h:4}} f64 ^  after(chip:pd1)\n"));
    assert_eq!((v, n), (vec![], vec!["PD4".to_string()]));
    let (v, n) = hits(&format!(
        "{head}e1: rename x.pd[tok, h] h→k → r : {{tok:4, k:4▹6{{1}}}} f64 ^  after(chip:pd1)\ne2: silu r[tok, k] → q : {{tok:4, k:4▹6{{1}}}} f64 ^  after(chip:e1)\nm1: matmul q[tok, k], q[tok, k] contract=k → y : {{tok:4}} f64 ^  after(chip:e2)\n"
    ));
    assert_eq!((v, n), (vec!["PD4".to_string()], vec![]));
}

/// Cutting a whole axis so that one digit splits two axes is N1.
#[test]
fn cutting_twice_by_one_digit() {
    let (v, n) = hits("ld1: load x ← ext → x : {tok:4, h:4/chip} f64\ne1: silu x[tok/chip, h/chip] → y : {tok:4, h:4/chip} f64  after(chip:ld1)\n");
    assert_eq!((v, n), (vec!["N1".to_string(), "AP1".to_string()], vec!["LD3".to_string()]));
}

/// Outside the core form the state is only noted, not checked, but the rules on names and the topology still apply.
#[test]
fn forms_outside_spec_are_only_noted() {
    let lines = [
        "chip:ld1: load x ← ext at=chip:0 → x.w : {h:4} f64 @chip:0".to_string(),
        "nvswitch:sc1: scatter x.w group=chip root=0 axis=h order=[0 1] → x : {h:4/chip} f64  after(chip:ld1)".to_string(),
    ];
    let r = verify_system(&system(valid("hidden-chip").topology, &lines, "x")).unwrap();
    assert_eq!((r.violations, r.notes.iter().filter(|n| n.rule == Rule::Outside).count()), (vec![], 2));
    let (v, n) = hits("ld1: load k ← ext → k : {tok, h:4} f64 ^\ne1: rename k[tok, h] {tok → t:tok ≤ tok} → y : {t, h:4} f64 ^  after(chip:ld1)\n");
    assert_eq!((v, n.iter().all(|r| r == "outside")), (vec![], true));
}

/// The result does not depend on the order in which a program lists its instructions.
#[test]
fn order_of_instructions_does_not_matter() {
    let key = |s: &System| {
        let r = verify_system(s).unwrap();
        let k = |f: &[SystemFinding]| f.iter().map(|f| (f.rule, f.at.clone())).collect::<BTreeSet<_>>();
        (k(&r.violations), k(&r.notes))
    };
    for r in rows("invalid.tsv") {
        // skip rules whose place is by definition the 'second' line, or one point of a cycle
        if ["F3", "F4", "F6", "N2"].contains(&r["rule"].as_str()) {
            continue;
        }
        let Ok(mut s) = sample(&format!("invalid/{}", r["name"])) else { continue };
        let before = key(&s);
        s.program.instrs.reverse();
        assert_eq!(before, key(&s), "{}", r["name"]);
    }
}

/// Eight chips as 4 · 2 devices, and a partial sum over the digits `partial`. The groups of each stage are given.
fn staged(partial: &str, rest: &str, stages: &[Vec<Vec<usize>>]) -> BTreeSet<String> {
    let t = "topology\n  level chip device\n  level node = chip × 8  pcie bw=64\n\nprogram\n  split chip = chip⟨4⟩ × chip⟨2⟩\n";
    let split = partial.replace(" +", "·").replace('+', "");
    let split = if split.contains('·') { format!("({split})") } else { split };
    let mut text = format!("{t}  chip:ld1: load x ← ext → x : {{t:3, h:8/{split}}} f64{rest}\n  chip:m1: matmul x[t, h/{split}], x[t, h/{split}] contract=h → y0 : {{t:3}} f64 {partial}{rest}  after(chip:ld1)\n");
    for (k, sets) in stages.iter().enumerate() {
        let groups: String = sets.iter().map(|s| format!("{{{}}}", s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "))).collect();
        let tail = if k + 1 == stages.len() { "^".to_string() } else { format!("{partial}{rest}") };
        let after = if k == 0 { "chip:m1".to_string() } else { format!("pcie:ar{k}") };
        text += &format!("  pcie:ar{}: all_reduce y{k} group=chip[{groups}] op=sum → y{} : {{t:3}} f64 {tail}  after({after})\n", k + 1, k + 1);
    }
    let s = System::parse("staged", &format!("{text}  return y{}\n", stages.len())).unwrap_or_else(|e| panic!("{e}\n{text}"));
    rules(&verify_system(&s).unwrap().violations)
}

/// Stages are accepted exactly if every device has the whole sum at the end, which is computed here with numbers.
#[test]
fn stages_are_right_if_the_sum_is() {
    // at the start, device d has part d / per % parts of the sum
    let cases = [("+chip⟨4⟩", " ^chip⟨2⟩", 2, 4), ("+chip⟨2⟩", " ^chip⟨4⟩", 1, 2), ("+chip⟨4⟩ +chip⟨2⟩", "", 1, 8)];
    let mut seed = 7u64;
    let mut below = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for (partial, rest, per, parts) in cases {
        let (mut good, mut bad) = (0, 0);
        for _ in 0..600 {
            let stages: Vec<Vec<Vec<usize>>> = (0..1 + below(3))
                .map(|_| {
                    let mut all: Vec<usize> = (0..8).collect();
                    // half of the time any order, otherwise neighbours in one of the binary digits
                    let step = [1, 2, 4][below(3)];
                    if below(2) == 0 { (1..8).rev().for_each(|i| all.swap(i, below(i + 1))) } else { all.sort_by_key(|d| (d & !step, d & step)) }
                    all.chunks([2, 2, 4, 8][below(4)]).map(<[_]>::to_vec).collect()
                })
                .collect();
            // a number in which every part has a place of its own
            let one = |k: usize| 1000u128.pow(k as u32);
            let mut have: Vec<u128> = (0..8).map(|d| one(d / per % parts)).collect();
            for sets in &stages {
                let old = have.clone();
                sets.iter().for_each(|s| s.iter().for_each(|d| have[*d] = s.iter().map(|e| old[*e]).sum()));
            }
            let right = have.iter().all(|h| *h == (0..parts).map(one).sum());
            let found = staged(partial, rest, &stages);
            let rule = if rest.is_empty() { "AR5" } else { "L9" };
            assert_eq!(found, if right { BTreeSet::new() } else { BTreeSet::from([rule.to_string()]) }, "{partial}: {stages:?}");
            *if right { &mut good } else { &mut bad } += 1;
        }
        assert!(good > 5 && bad > 300, "{partial}: {good} right, {bad} wrong");
    }
}

/// Devices that do not hold a value have no part of it.
#[test]
fn stages_with_an_owner() {
    let own = " @chip⟨2⟩:0";
    let end = |groups: &str| {
        let t = "topology\n  level chip device\n  level node = chip × 8  pcie bw=64\n\nprogram\n  split chip = chip⟨4⟩ × chip⟨2⟩\n";
        let text = format!("{t}  chip:ld1: load x ← ext → x : {{t:3, h:8/chip⟨4⟩}} f64{own}\n  chip:m1: matmul x[t, h/chip⟨4⟩], x[t, h/chip⟨4⟩] contract=h → y.p : {{t:3}} f64 +chip⟨4⟩{own}  after(chip:ld1)\n  pcie:ar1: all_reduce y.p group=chip[{groups}] op=sum → y : {{t:3}} f64 ^{own}  after(chip:m1)\n  return y\n");
        rules(&verify_system(&System::parse("owner", &text).unwrap()).unwrap().violations)
    };
    assert_eq!(end("{0 2 4 6}{1 3 5 7}"), BTreeSet::new());
    assert_eq!(end("{0 3 4 7}{1 2 5 6}"), BTreeSet::from(["L9".to_string()]));
}

/// `all_gather` is accepted exactly if every cell gets the place that the type of the result gives it. The cells are gathered here with
/// numbers: over one digit or several, with other levels in the split, and with padding.
#[test]
fn gathers_are_right_if_the_cells_are() {
    // outermost first: count, and how far one step goes in the device number. Together 24 devices
    let digits = [("node", 2, 12), ("chip⟨3⟩", 3, 4), ("chip⟨4⟩", 4, 1)];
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
        let level = |d: &(&str, usize, usize)| d.0.split('⟨').next().unwrap().to_string();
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
        let written = if to == size { size.to_string() } else { format!("{size}▹{to}{{0}}") };
        let marks = if rest.is_empty() { " ^" } else { "" };
        let link = if group == "chip" { "pcie" } else { "ib" };
        let mut text = "topology\n  level chip device\n  level node = chip × 12  pcie bw=64\n  level pod = node × 2  ib bw=9\n\nprogram\n  split chip = chip⟨3⟩ × chip⟨4⟩\n".to_string();
        let last = if to == size {
            text += &format!("  chip:ld1: load x ← ext → x : {{h:{size}{}}} f64\n", name(&split));
            ("x", "chip:ld1")
        } else {
            text += &format!("  chip:ld1: load x ← ext → x : {{h:{size}}} f64 ^\n  chip:pd1: pad x axis=h {size}→{to} value=0 → x.pd : {{h:{written}{}}} f64  after(chip:ld1)\n", name(&split));
            ("x.pd", "chip:pd1")
        };
        let order = order.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" ");
        text += &format!("  {link}:ag1: all_gather {} group={group} axis=h order=[{order}] → y : {{h:{written}{}}} f64{marks}  after({})\n  return y\n", last.0, name(&rest), last.1);
        let s = System::parse("gather", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let found = rules(&verify_system(&s).unwrap().violations);
        assert_eq!(found, if right { BTreeSet::new() } else { BTreeSet::from(["AG5".to_string()]) }, "{text}");
        let kind = if hit.len() == 1 { 0 } else if hit[0].0 == "chip⟨3⟩" { 1 } else { 2 };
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
    let t = transfer(&i.op, &[&ty("{tok:8, h:4} f64 ^ @node:0"), &ty("{h:4/chip, f:16} f64")]);
    assert_eq!((t.broken, t.open), (vec![], vec![]));
    let Some(Expected::Exact(s)) = t.expected else { panic!() };
    assert_eq!(s.to_string(), "{tok:8, f:16} f64 +chip @node:0");
}
