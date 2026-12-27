//! `moonlet same` with two systems: equal systems pass, wrong ones that the verifier accepts do not, and what proves nothing is not a success.

mod common;

use common::*;
use moonlet::{ops, System};
use moonlet_runtime::{npy, standard_codec, whole_shape, Format, Tensor};
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

struct Answer {
    code: i32,
    out: String,
    err: String,
}

impl Answer {
    /// All of standard output.
    fn json(&self) -> &str {
        self.out.trim_end()
    }

    #[track_caller]
    fn is(&self, code: i32, result: &str) {
        assert!(self.code == code && self.json().starts_with(&format!("{{\"result\": \"{result}\"")) && self.json().lines().count() == 1, "{}: {}{}", self.code, self.out, self.err);
    }
}

/// The ids of a `lookup` are random numbers of rows. The table is split in one of the two systems.
#[test]
fn random_ids() {
    let one = "topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {tok:4} i32 ^
  chip:ld2: load E ← ext → E : {vocab:16, hidden:4} f64 ^
  chip:ld3: load W_lm ← ext → W_lm : {hidden:4, vocab:16} f64 ^
  chip:e1: lookup E[vocab, hidden], ids[tok] axis=vocab → embed : {tok:4, hidden:4} f64 ^  after(chip:ld1, chip:ld2)
  chip:m1: matmul embed[tok, hidden], W_lm[hidden, vocab] contract=hidden → lm_head : {tok:4, vocab:16} f64 ^  after(chip:e1, chip:ld3)
  return lm_head
";
    compare("ids", one, VOCAB, &["--random", "1,2,3"]).is(0, "looks equal");
    // the table split in another order
    let other = VOCAB.replace("vocab:16/(chip·node), hidden:4}", "vocab:16/(node·chip), hidden:4}").replace("lookup E[vocab/(chip·node)", "lookup E[vocab/(node·chip)");
    compare("ids-order", one, &other, &["--random", "1,2,3"]).is(0, "looks equal");
    let wrong = one.replace("ids[tok] axis=vocab → embed :", "ids[tok] axis=vocab → e :").replace("  chip:m1: matmul", "  chip:e2: silu e[tok, hidden] → embed : {tok:4, hidden:4} f64 ^  after(chip:e1)\n  chip:m1: matmul").replace("after(chip:e1, chip:ld3)", "after(chip:e2, chip:ld3)");
    compare("ids-wrong", one, &wrong, &["--random", "1"]).is(1, "different");
    // ids that no input is: the first fraction stops the run
    let computed = one.replace("  chip:e1: lookup E[vocab, hidden], ids[tok]", "  chip:s1: silu ids[tok] → j : {tok:4} i32 ^  after(chip:ld1)\n  chip:e1: lookup E[vocab, hidden], j[tok]").replace("after(chip:ld1, chip:ld2)", "after(chip:ld2, chip:s1)");
    let a = compare("ids-computed", &computed, &computed, &["--random", "1"]);
    a.is(1, "not compared");
    assert!(a.err.contains("chip:s1: the cell [0] is") && a.err.contains("which `i32` cannot hold"), "{}", a.err);
}

/// The ids go to another program, and only the changed file reads a table with them.
#[test]
fn random_ids_of_one_side() {
    let file = |line: &str| {
        format!(
            "topology
  level chip device
  level node = chip × 1  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load ids ← ext → ids : {{tok:4}} i32 ^

program train on chip[0]
  pcie:mv1: move ids from=prep → ids : {{tok:4}} i32 ^  after(prep/cpu:ld1)
  chip:ld1: load E ← ext → E : {{row:3, hidden:4}} f64 ^
  chip:ld2: load W ← ext → W : {{tok:4, hidden:4}} f64 ^
  chip:e1: {line} → y : {{tok:4, hidden:4}} f64 ^  after(pcie:mv1, chip:ld1, chip:ld2)
  return y
"
        )
    };
    let lookup = file("lookup E[row, hidden], ids[tok] axis=row");
    compare("ids-move", &lookup, &lookup, &["--random", "1,2"]).is(0, "looks equal");
    // here the reference only computes with them, but the changed file must be able to run
    let product = file("mul W[tok, hidden], n[tok]").replace("  chip:e1:", "  chip:c1: convert ids[tok] → n : {tok:4} f64 ^  after(pcie:mv1)\n  chip:e1:").replace("after(pcie:mv1, chip:ld1", "after(chip:c1, chip:ld1");
    compare("ids-changed", &product, &lookup, &["--random", "1,2"]).is(1, "different");
    compare("ids-reference", &lookup, &product, &["--random", "1,2"]).is(1, "different");
}

/// Runs `moonlet same --json` on two plans. Nothing may be left in the folder for temporary files.
fn compare(name: &str, reference: &str, changed: &str, more: &[&str]) -> Answer {
    let dir = folder(&format!("compare-{name}"));
    let (a, b, tmp) = (dir.join("a.system.moonlet"), dir.join("b.system.moonlet"), dir.join("tmp"));
    std::fs::write(&a, reference).unwrap();
    std::fs::write(&b, changed).unwrap();
    std::fs::create_dir(&tmp).unwrap();
    let o = Command::new(MOONLET).args(["same", s(&a), s(&b), "--json"]).args(more).env("TMPDIR", &tmp).output().unwrap();
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0);
    std::fs::remove_dir_all(&dir).unwrap();
    Answer { code: o.status.code().unwrap(), out: String::from_utf8(o.stdout).unwrap(), err: String::from_utf8(o.stderr).unwrap() }
}

/// y = x · W on a single chip, with the sizes of a case.
fn undivided(case: &str) -> String {
    let system = System::parse(case, &system(case)).unwrap();
    let load = |name: &str| {
        let is = |p: &&moonlet::Placed| matches!(p.instr.op.kind(), ops::Kind::Load { source, .. } if source.to_string() == name);
        let ty = &system.program.instrs.iter().find(is).unwrap().instr.out.ty;
        ty.axes.iter().zip(whole_shape(ty).unwrap()).map(|(a, n)| (a.name.to_string(), n)).collect::<Vec<_>>()
    };
    let (x, w) = (load("x"), load("W"));
    let ((i, a), (k, b), (j, c)) = (&x[0], &x[1], &w[1]);
    format!(
        "topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{{i}:{a}, {k}:{b}}} f64 ^
  chip:ld2: load W ← ext → W : {{{k}:{b}, {j}:{c}}} f64 ^
  chip:m1: matmul x[{i}, {k}], W[{k}, {j}] contract={k} → {} : {{{i}:{a}, {j}:{c}}} f64 ^  after(chip:ld1, chip:ld2)
  return {0}
",
        system.returns[0]
    )
}

#[test]
fn every_way_to_split_gives_the_same_values() {
    for name in PRODUCTS {
        let a = compare(name, &undivided(name), &system(name), &["--random", "1,2"]);
        a.is(0, "looks equal");
        assert!(a.json().contains("\"seeds\": [1, 2]") && a.json().contains("\"first_different\": null"), "{}", a.out);
    }
    // hidden split against ffn split
    compare("hidden-ffn", &system("hidden-chip"), &system("ffn-chip"), &["--random", "3"]).is(0, "looks equal");
    // a program of its own for the CPU, and W split over ffn instead of hidden
    let other = PREP_TRAIN
        .replace("x : {tok:8, hidden:4/chip} f64  after(prep", "x : {tok:8, hidden:4} f64 ^  after(prep")
        .replace("W : {hidden:4/chip, ffn:16} f64", "W : {hidden:4, ffn:16/chip} f64")
        .replace("x[tok, hidden/chip], W[hidden/chip, ffn]", "x[tok, hidden], W[hidden, ffn/chip]")
        .replace("y.p : {tok:8, ffn:16} f64 +chip", "y.p : {tok:8, ffn:16/chip} f64")
        .replace("all_reduce y.p group=chip op=sum order=[0 1]", "all_gather y.p group=chip axis=ffn order=[0 1]");
    assert_ne!(other, PREP_TRAIN);
    compare("sections", PREP_TRAIN, &other, &["--random", "4"]).is(0, "looks equal");
}

/// y = x · V · W with `a` split. V2 has the type of V; what is made of it is not used.
const TWO: &str = include_str!("../../../examples/two-products.system.moonlet");

/// `TWO` with these changes.
fn two(changes: &[(&str, &str)]) -> String {
    canonical(&changes.iter().fold(TWO.to_string(), |t, (a, b)| (assert!(t.contains(a), "{a}"), t.replace(a, b)).1))
}

/// The first product with `b` split instead of `a`.
const SPLIT_OTHERWISE: [(&str, &str); 4] = [
    ("V : {a:4/chip, b:6} f64", "V : {a:4, b:6/chip} f64"),
    ("x : {tok:8, a:4/chip} f64", "x : {tok:8, a:4} f64 ^"),
    ("x[tok, a/chip], V[a/chip, b] contract=a → u.p : {tok:8, b:6} f64 +chip", "x[tok, a], V[a, b/chip] contract=a → u.p : {tok:8, b:6/chip} f64"),
    ("all_reduce u.p group=chip op=sum order=[0 1]", "all_gather u.p group=chip axis=b order=[0 1]"),
];
const STALE: (&str, &str) = ("matmul u[tok, b], W[b, c] contract=b → y : {tok:8, c:5} f64 ^  after(chip:ld4, nvswitch:ar1)", "matmul v[tok, b], W[b, c] contract=b → y : {tok:8, c:5} f64 ^  after(chip:ld4, nvswitch:ar2)");

/// All of these pass `moonlet check`, because the types are right.
#[test_case(&[("V[a/chip, b] contract=a → u.p : {tok:8, b:6} f64 +chip  after(chip:ld1, chip:ld2)", "V2[a/chip, b] contract=a → u.p : {tok:8, b:6} f64 +chip  after(chip:ld1, chip:ld3)")], "u.p"; "another matrix of the same type")]
#[test_case(&[("all_reduce u.p group=chip op=sum order=[0 1] → u : {tok:8, b:6} f64 ^  after(chip:m1)", "all_reduce v.p group=chip op=sum order=[0 1] → u : {tok:8, b:6} f64 ^  after(chip:m2)")], "u"; "the sum of something else")]
#[test_case(&[STALE], "y"; "another value of the same type")]
#[test_case(&[&SPLIT_OTHERWISE[..], &[STALE]].concat(), "y"; "the same but split in another way")]
fn wrong_programs_that_the_verifier_accepts_are_different(changes: &[(&str, &str)], first: &str) {
    let changed = two(changes);
    let file = folder(&this_test()).join("changed.system.moonlet");
    // this also shows that the text is in canonical form
    std::fs::write(&file, &changed).unwrap();
    let check = Command::new(MOONLET).args(["check", s(&file)]).output().unwrap();
    assert!(check.status.success(), "{}", String::from_utf8_lossy(&check.stdout));
    let a = compare(&this_test(), TWO, &changed, &["--random", "1,2"]);
    a.is(1, "different");
    assert!(a.json().contains(&format!("\"first_different\": {{\"value\": \"{first}\"")), "{}", a.out);
}

/// Each returned value is compared, and the answer is about the one that is furthest off.
#[test_case(&[], 0, "looks equal", ["y: looks equal", "u: looks equal", "v: looks equal"]; "all")]
#[test_case(&[STALE], 1, "different", ["y: different", "u: looks equal", "v: looks equal"]; "only the first")]
#[test_case(&[("matmul x[tok, a/chip], V2[a/chip, b]", "matmul x[tok, a/chip], V[a/chip, b]"), ("f64 +chip  after(chip:ld1, chip:ld3)", "f64 +chip  after(chip:ld1, chip:ld2)")], 1, "different", ["y: looks equal", "u: looks equal", "v: different"]; "only the last")]
fn several_results(changes: &[(&str, &str)], code: i32, result: &str, want: [&str; 3]) {
    let returned = ("  return y\n", "  return y, u, v\n");
    let a = compare(&this_test(), &two(&[returned]), &two(&[changes, &[returned]].concat()), &["--random", "1"]);
    a.is(code, result);
    assert_eq!(a.err.lines().filter(|l| l.starts_with(&format!("together: {result}, "))).count(), 1, "{}", a.err);
    let found: Vec<_> = a.err.lines().filter_map(|l| l.strip_prefix("seed 1: ")).collect();
    assert_eq!(found, want);
    if let Some(wrong) = want.iter().find_map(|w| w.strip_suffix(": different")) {
        assert!(a.json().contains(&format!("\"value\": \"{wrong}\"")), "{}", a.out);
    }
}

/// Without the mistake, the other way to split is right.
#[test]
fn another_way_to_split_is_the_same() {
    compare("right", TWO, &two(&SPLIT_OTHERWISE), &["--random", "1,2"]).is(0, "looks equal");
}

/// The instruction lines in the order that the reader asks for.
fn canonical(text: &str) -> String {
    let (topology, program) = text.split_once("\nprogram\n").unwrap();
    let topology = moonlet::Topology::parse("test", &topology.lines().skip(1).map(|l| format!("{}\n", l.trim())).collect::<String>()).unwrap();
    let (lines, returns) = program.trim_end().rsplit_once("\n  return ").unwrap();
    let instrs = lines.lines().map(|l| l.trim().parse().unwrap()).collect();
    System::new(topology, moonlet::Program { splits: vec![], instrs }, returns.split(", ").map(|v| v.parse().unwrap()).collect()).to_string()
}

/// The CPU sends another value of the same type to the chips.
#[test]
fn a_wrong_move_between_programs_is_different() {
    let two = PREP_TRAIN
        .replace("  cpu:m1: ", "  cpu:ld3: load Q ← ext → Q : {feat:6, hidden:4} f64 ^\n  cpu:m1: ")
        .replace("\nprogram train", "  cpu:m2: matmul raw[tok, feat], Q[feat, hidden] contract=feat → q : {tok:8, hidden:4} f64 ^  after(cpu:ld1, cpu:ld3)\n\nprogram train");
    let wrong = two.replace("move x from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m1)", "move q from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m2)");
    assert_ne!(two, wrong);
    let a = compare("move", &two, &wrong, &["--random", "1"]);
    a.is(1, "different");
    assert!(a.json().contains("\"first_different\": {\"value\": \"train/x\", \"reference_by\": \"train/pcie:mv1\""), "{}", a.out);
}

fn hidden_chip(changes: &[(&str, &str)]) -> String {
    changes.iter().fold(system("hidden-chip"), |t, (a, b)| (assert!(t.contains(a), "{a}"), t.replace(a, b)).1)
}

#[test_case(&hidden_chip(&[("tok:8", "tok:4")]), "the input x is {tok:8, hidden:4} f64 in the reference and {tok:4, hidden:4} f64 in the changed file; the result is y : {tok:8, ffn:16} f64 in the reference and y : {tok:4, ffn:16} f64"; "another size")]
#[test_case(&hidden_chip(&[("ffn", "out")]), "the input W is {hidden:4, ffn:16} f64 in the reference and {hidden:4, out:16} f64"; "another name of an axis")]
#[test_case(&hidden_chip(&[("→ y :", "→ z :"), ("return y", "return z")]), "the result is y : {tok:8, ffn:16} f64 in the reference and z : {tok:8, ffn:16} f64"; "another name of the result")]
#[test_case(&hidden_chip(&[("load x ← ext → x", "load X ← ext → X"), ("matmul x[", "matmul X[")]), "the input x : {tok:8, hidden:4} f64 is only in the reference; the input X : {tok:8, hidden:4} f64 is only in the changed file"; "another name of an input")]
#[test_case(&hidden_chip(&[(" f64", " f32")]), "the input W is {hidden:4, ffn:16} f64 in the reference and {hidden:4, ffn:16} f32"; "another element type")]
#[test_case(&hidden_chip(&[("return y", "return y.p")]), "system.moonlet has 1 violation; the first is RT4"; "a partial sum is returned")]
#[test_case(&hidden_chip(&[(" ^  after(chip:m1)", " +chip  after(chip:m1)")]), "violations"; "a system with a mistake")]
#[test_case("nonsense\n", "b.system.moonlet: "; "text that cannot be read")]
#[test_case(&unknown_at_the_end(), "the changed file did not run: device 0: 1 instruction cannot run"; "an instruction that no backend has")]
fn systems_that_cannot_be_compared_are_not_run(changed: &str, why: &str) {
    let a = compare(&this_test(), &system("hidden-chip"), changed, &["--random", "1"]);
    a.is(1, "not compared");
    assert!(a.json().contains(why), "{}", a.out);
}

/// A folder with the inputs `x` and `W`. The functions `x` and `w` give the number of every cell.
fn given(name: &str, x: impl Fn(usize) -> f64, w: impl Fn(usize) -> f64) -> PathBuf {
    let dir = folder(&format!("compare-inputs-{name}"));
    npy::write(&dir.join("x.npy"), &Tensor::new(vec![8, 4], (0..32).map(x).collect()), &Format::f64()).unwrap();
    npy::write(&dir.join("W.npy"), &Tensor::new(vec![4, 16], (0..64).map(w).collect()), &Format::f64()).unwrap();
    dir
}

/// Two ways to split the same product.
fn run(name: &str, dir: &Path) -> Answer {
    compare(name, &system("hidden-chip"), &system("ffn-chip"), &["--inputs", s(dir)])
}

fn some(k: usize) -> f64 {
    k as f64 - 7.0
}

#[test_case(|_| 0.0, some, "every cell of the result is 0"; "zeros")]
#[test_case(|_| 1.0, |_| 1.0, "every cell of the result is 4"; "ones")]
#[test_case(|k| if k == 5 { f64::NAN } else { some(k) }, some, "both results have NaN at the same place, [1, 0]"; "one cell is NaN")]
#[test_case(|k| if k < 4 { 1e200 } else { 1e-200 }, |k| if k == 0 { 1e200 } else { 1.0 }, "both results have inf at the same place, [0, 0]"; "too large for the format")]
fn inputs_that_prove_nothing_are_not_a_success(x: fn(usize) -> f64, w: fn(usize) -> f64, why: &str) {
    let answer = run(&this_test(), &given(&this_test(), x, w));
    answer.is(1, "nothing proven");
    assert!(answer.json().contains(why), "{}", answer.out);
}

#[test]
fn inputs_from_a_folder() {
    run("numbers", &given("numbers", some, some)).is(0, "looks equal");
    // said, but no reason to refuse
    let answer = run("constant", &given("constant", |_| 1.0, some));
    answer.is(0, "looks equal");
    assert!(answer.json().contains("\"notes\": [\"every cell of the input x is 1, so cells taken from the wrong place would not show\"]"), "{}", answer.out);
    // an input is missing
    let dir = given("missing", some, some);
    std::fs::remove_file(dir.join("W.npy")).unwrap();
    let answer = run("missing", &dir);
    answer.is(1, "not compared");
    assert!(answer.json().contains("W.npy: No such file"), "{}", answer.out);
}

/// Without `--json` the same text is on standard output, and there is no JSON.
#[test]
fn the_text_is_for_people() {
    let dir = folder("compare-text");
    let [a, b] = ["hidden-chip", "ffn-chip"].map(|case| {
        let file = dir.join(format!("{case}.system.moonlet"));
        std::fs::write(&file, system(case)).unwrap();
        s(&file).to_string()
    });
    let (code, out, err) = moonlet(&["same", &a, &b, "--random", "1,2"]);
    assert!(code == 0 && err.is_empty() && !out.contains('{') && out.lines().last().unwrap().starts_with("together: looks equal, furthest off with seed "), "{out}{err}");
    let (_, json, text) = moonlet(&["same", &a, &b, "--random", "1,2", "--json"]);
    assert!(text == out && json.starts_with('{') && json.lines().count() == 1, "{json}{text}");
    // one set of inputs says it all in its own lines
    assert!(!moonlet(&["same", &a, &b, "--random", "1"]).1.contains("together"));
}

#[test]
fn a_file_compared_with_itself() {
    let a = system("hidden-chip");
    let answer = compare("itself", &a, &a, &["--random", "1"]);
    answer.is(0, "looks equal");
    assert!(answer.json().contains("\"same_bits\": true") && answer.json().contains("the two files are the same text"), "{}", answer.out);
}

#[test]
fn the_tolerance_can_be_chosen() {
    let (a, b) = (system("hidden-chip"), system("ffn-chip"));
    // rounding differs between the two, so equal numbers are too much to ask
    let answer = compare("strict", &a, &b, &["--random", "1", "--tolerance", "0"]);
    answer.is(1, "different");
    assert!(answer.json().contains("\"allowed\": 0.0"), "{}", answer.out);
}

#[test_case(&["--random", "1", "--tolerance", "1"]; "a tolerance of 1")]
#[test_case(&["--random", "1", "--tolerance", "-1"]; "a negative tolerance")]
#[test_case(&["--random", "x"]; "a seed that is not a number")]
#[test_case(&["--random", "1,1"]; "the same seed twice")]
#[test_case(&[]; "no inputs")]
#[test_case(&["--random", "1", "--inputs", "x"]; "two kinds of inputs")]
fn wrong_use_is_an_error(args: &[&str]) {
    let answer = compare(&this_test(), &system("hidden-chip"), &system("ffn-chip"), args);
    assert!(answer.code == 2 && answer.out.is_empty() && !answer.err.is_empty(), "{}{}", answer.out, answer.err);
}

/// The number that a norm adds is a part of what it computes, whether it is divided or not.
#[test_case("1e-5", "1e-5", "looks equal"; "1e-5 in both")]
#[test_case("1e-6", "1e-6", "looks equal"; "1e-6 in both")]
#[test_case("0.1", "0.1", "looks equal"; "a tenth in both")]
#[test_case("1e-5", "0.00001", "looks equal"; "one number in two forms")]
#[test_case("1e-5", "1e-6", "different"; "small numbers")]
#[test_case("1e-6", "0.1", "different"; "numbers far apart")]
fn another_eps_is_different(a: &str, b: &str, result: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests/systems");
    let divided = std::fs::read_to_string(dir.join("norm.system.moonlet")).unwrap();
    let whole = "topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:6} f32 ^
  chip:ld2: load w ← ext → w : {hidden:6} f32 ^
  chip:e1: rmsnorm x[tok, hidden] over=hidden eps=1e-5 → xn : {tok:8, hidden:6} f32 ^  after(chip:ld1)
  chip:e2: mul xn[tok, hidden], w[hidden] → norm : {tok:8, hidden:6} f32 ^  after(chip:e1, chip:ld2)
  return norm
";
    let with = |text: &str, eps: &str| (assert!(text.contains("eps=1e-5")), text.replace("eps=1e-5", &format!("eps={eps}"))).1;
    let name = |k: usize| format!("{}-{k}", this_test());
    compare(&name(1), &with(whole, a), &with(&divided, b), &["--random", "1,2"]).is((result != "looks equal") as i32, result);
    compare(&name(2), &with(whole, a), &with(whole, b), &["--random", "1"]).is((result != "looks equal") as i32, result);
}

/// Weights that are half a percent off, behind an instruction that only moves the `bf16` cells of an input. All that is computed is
/// `f64`, so there is no room for that.
#[test_case("{a:8, h:4}", "rename x[a, h] a→t"; "rename")]
#[test_case("{a:4, b:2, h:4}", "flatten x[a, b, h] a,b→t"; "flatten")]
fn moving_few_digits_leaves_no_room_for_mistakes(x: &str, line: &str) {
    let system = |sum: &str| {
        format!(
            "topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {x} bf16 ^
  chip:ld2: load W ← ext → W : {{h:4, o:3}} f64 ^
  chip:ld3: load off ← ext → off : {{h:4, o:3}} f64 ^
  chip:e1: {line} → x.t : {{t:8, h:4}} bf16 ^  after(chip:ld1)
  chip:e2: convert x.t[t, h] → x.f : {{t:8, h:4}} f64 ^  after(chip:e1)
  chip:a1: add W[h, o], {sum}[h, o] → V : {{h:4, o:3}} f64 ^  after(chip:ld2, chip:ld3)
  chip:m1: matmul x.f[t, h], V[h, o] contract=h → y : {{t:8, o:3}} f64 ^  after(chip:e2, chip:a1)
  return y
"
        )
    };
    let dir = folder(&format!("compare-inputs-{}", this_test()));
    let write = |name: &str, shape: &[usize], cell: &dyn Fn(usize) -> f64| {
        npy::write(&dir.join(name), &Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(cell).collect()), &Format::f64()).unwrap();
    };
    write("W.npy", &[4, 3], &some);
    write("off.npy", &[4, 3], &|k| 1.01 * some(k));
    let ty: moonlet::Type = format!("{x} bf16").parse().unwrap();
    let cells = Tensor::new(whole_shape(&ty).unwrap(), (0..32).map(some).collect());
    npy::write(&dir.join("x.npy"), &cells, &Format::new(&ty, standard_codec(&*ty.elem.dtype).unwrap())).unwrap();
    compare(&this_test(), &system("W"), &system("off"), &["--inputs", s(&dir)]).is(1, "different");
}

/// `check` reads another form of a number, and says how the line should be.
#[test]
fn check_shows_the_canonical_form_of_a_number() {
    let dir = folder("compare-canonical");
    let file = dir.join("a.system.moonlet");
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests/systems/norm.system.moonlet")).unwrap();
    let check = |text: &str| {
        std::fs::write(&file, text).unwrap();
        let o = Command::new(MOONLET).args(["check", s(&file), s(&file)]).output().unwrap();
        (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap())
    };
    assert_eq!(check(&text).0, 0);
    let (code, out) = check(&text.replace("eps=1e-5", "eps=0.00001"));
    assert!(code == 1 && out.contains("prints back differently: the canonical form of this line is `") && out.contains("eps=1e-5 → ") && out.ends_with("2 files: 0 violations, 0 notes, 2 printed back differently\n"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What the compiler makes from every way to divide two products computes the same as the undivided program.
#[test_case(4, "h"; "the first sum")]
#[test_case(4, "k"; "the second sum")]
#[test_case(4, "o"; "an axis of the result")]
#[test_case(4, "x.t"; "one input")]
#[test_case(8, "(k:2 · o)"; "a reduction over one part of the chips and a gather over the other one")]
fn compiled_systems_compute_the_same(chips: usize, lines: &str) {
    let dir = folder(&format!("compiled-{}", this_test()));
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("f.logical.moonlet", "f(x : {t:8, h:4}, a : {h, k:8}, b : {k, o:16}):\n  y = x *[h] a *[k] b\n  return y\n");
    let compile = |chips: usize, lines: &str| {
        write("g.topo.moonlet", &format!("level chip device\nlevel node = chip × {chips}  nvswitch bw=900\n"));
        write("p.place.moonlet", &format!("place f on G:\n{lines}"));
        let (code, system, err) = compiles(&dir.join("p.place.moonlet"), &[]);
        assert_eq!(code, 0, "{lines}{err}");
        system
    };
    let whole = compile(4, "");
    assert!(!whole.contains("nvswitch:"));
    let system = compile(chips, &format!("  chip: {lines}\n"));
    assert!(system.contains("nvswitch:"), "{system}");
    compare(&this_test(), &whole, &system, &["--random", "1,2"]).is(0, "looks equal");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The two orders give other last digits, and the note says why. Nothing is said if all bits are equal, or if two devices add.
#[test_case("[[0 1] [2 3]]", "f64" => (false, vec!["nvswitch:ar1 has order=[0 1 2 3] in the reference and order=[[0 1] [2 3]] in the changed file, so the last digits can differ".to_string()]); "another order")]
#[test_case("any", "f64" => (true, vec![]); "no promise, and the same is done")]
#[test_case("[[0 1] [2 3]]", "f32" => (true, vec![]); "rounded once at the end")]
fn the_order_of_a_sum(order: &str, ty: &str) -> (bool, Vec<String>) {
    let text = |order: &str| format!(r#"topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{tok:8, h:16/chip}} {ty}
  chip:ld2: load w ← ext → w : {{h:16/chip, o:8}} {ty}
  chip:m1: matmul x[tok, h/chip], w[h/chip, o] contract=h → y.p : {{tok:8, o:8}} {ty} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order={order} → y : {{tok:8, o:8}} {ty} ^  after(chip:m1)
  return y
"#);
    let a = compare(&this_test(), &text("[0 1 2 3]"), &text(order), &["--random", "1"]);
    assert_eq!(a.code, 0, "{}", a.out);
    (a.json().contains("\"same_bits\": true"), a.err.lines().filter_map(|l| l.strip_prefix("note: ")).map(String::from).collect())
}
