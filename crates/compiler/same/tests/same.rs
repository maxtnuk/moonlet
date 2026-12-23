//! What the compiler makes is the same as the model, and a changed file is not, or still is.

use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_compile::{Context, Ir, Pipeline, Placement};
use moonlet_logical::Flat;
use moonlet_same::{same, Answer, Unclear};
use std::path::{Path, PathBuf};
use test_case::test_case;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../compile/tests/systems")
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn flat(text: &str) -> Flat {
    moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap().0
}

/// The model, its function, and what the compiler makes with a placement of the compiler's tests.
fn compiled(place: &str, change: impl Fn(String) -> String, loops: bool) -> (Flat, String, System) {
    let place = Placement::parse(&read(&folder().join(format!("{place}.place.moonlet")))).unwrap();
    let uses = place.uses.clone().unwrap();
    let model = flat(&change(read(&folder().join(uses.logical.file))));
    let topology = moonlet::Topology::parse("t", &read(&folder().join(uses.topology.file))).unwrap();
    let function = place.function.to_string();
    let cx = Context { loops, ..Context::new(place, topology) };
    let Ir::System(s) = Pipeline::standard().run(&cx, model.clone(), None).unwrap().ir else { unreachable!() };
    (model, function, s)
}

fn answer(model: &Flat, function: &str, system: &str) -> Result<Answer, Unclear> {
    let system = System::parse("changed", system).unwrap_or_else(|e| panic!("{e}\n{system}"));
    let broken = moonlet::verify::verify_system(&system).unwrap().violations;
    assert!(broken.is_empty(), "this is for what check does not find: {broken:?}");
    same(model, function, &system, &Instructions::standard())
}

#[test_case("digits"; "a sum over two levels")]
#[test_case("digits-back"; "pieces that are gathered in two steps")]
#[test_case("stages"; "a sum in stages")]
#[test_case("padded"; "padding")]
#[test_case("norm"; "an instruction in parts")]
#[test_case("layers-ffn"; "layers")]
#[test_case("layers-heads"; "heads")]
#[test_case("pipeline"; "layers on different nodes")]
fn what_the_compiler_makes(place: &str) {
    for loops in [false, true] {
        let (model, f, s) = compiled(place, |m| m, loops);
        assert_eq!(same(&model, &f, &s, &Instructions::standard()), Ok(Answer::Same), "{s}");
    }
}

/// `check` accepts all of them.
#[test_case("pipeline", "matmul probs@1[tok, kv, g, t], v@1[t, kv, hd]", "matmul probs@1[tok, kv, g, t], k@1[t, kv, hd]", "chip:e13@1, chip:e12@1", "chip:e13@1, chip:e11@1", "chip:m5@1", "it reads k@1 here and v@1 in the model"; "k for v")]
#[test_case("layers-ffn", "mul xn@2[tok, hidden], w1@2[hidden]", "mul xn@2[tok, hidden], w1@1[hidden]", "chip:e1@2, chip:ld1@2", "chip:e1@2, chip:ld1@1", "chip:e2@2", "it reads w1@1 here and w1@2 in the model"; "the weights of another layer")]
#[test_case("norm", "n=6 eps=1e-5", "n=6 eps=1e-6", "", "", "chip:e2", "it has over=hidden, eps=1e-6 here and over=hidden, eps=1e-5 in the model"; "another eps")]
#[test_case("layers-ffn", "softmax scores@0[tok, kv, g, t] over=t", "softmax scores@0[tok, kv, g, t] over=tok", "", "", "chip:e13@0", "it has over=tok here and over=t in the model"; "another axis")]
#[test_case("pipeline", "add embed[tok, hidden], o_proj@0[tok, hidden]", "add xn@0[tok, hidden], o_proj@0[tok, hidden]", "after(nvswitch:ar1, chip:m6@0)", "after(chip:e1@0, chip:m6@0)", "chip:e14@0", "it reads xn@0 here and embed in the model"; "another residual")]
#[test_case("layers-ffn", "silu gate_proj@1", "silu up_proj@1", "after(chip:m7@1)", "after(chip:m8@1)", "chip:e17@1", "it reads up_proj@1 here and gate_proj@1 in the model"; "gate and up")]
fn what_check_does_not_find(place: &str, a: &str, b: &str, after: &str, to: &str, at: &str, why: &str) {
    let (model, f, s) = compiled(place, |m| m, false);
    let old = s.to_string();
    assert!(old.contains(a) && old.contains(after), "{old}");
    // the line that is changed, and what it waits for
    let new: String = old.lines().map(|l| if l.contains(a) { l.replace(a, b).replace(after, to) } else { l.to_string() } + "\n").collect();
    let Ok(Answer::Different(d)) = answer(&model, &f, &new) else { panic!("not found") };
    assert_eq!(d.at.unwrap().to_string(), at);
    assert!(d.problem.message.contains(why), "{}", d.problem.message);
    assert!(d.problem.pos.byte().is_some());
}

const PRODUCT: &str = "f(x : {tok:8, h:4}, w : {h, o:4}):\n  return silu(x *[h] w)\n";

fn over_o(lines: &str) -> String {
    format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\n{lines}  return y\n")
}

const LOADS: &str = "program\n  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, o:4/chip} f32\n  chip:m1: matmul x[tok, h], w[h, o/chip] contract=h → a : {tok:8, o:4/chip} f32  after(chip:ld1, chip:ld2)\n";

/// Whoever changes a file can communicate elsewhere.
#[test_case("  chip:e1: silu a[tok, o/chip] → b : {tok:8, o:4/chip} f32  after(chip:m1)\n  nvswitch:ag1: all_gather b group=chip axis=o order=[0 1] → y : {tok:8, o:4} f32 ^  after(chip:e1)\n"; "after silu")]
#[test_case("  nvswitch:ag1: all_gather a group=chip axis=o order=[0 1] → b : {tok:8, o:4} f32 ^  after(chip:m1)\n  chip:e1: silu b[tok, o] → y : {tok:8, o:4} f32 ^  after(nvswitch:ag1)\n"; "before silu")]
fn communication_in_another_place(lines: &str) {
    assert_eq!(answer(&flat(PRODUCT), "f", &over_o(&format!("{LOADS}{lines}"))), Ok(Answer::Same));
}

#[test]
fn a_result_in_pieces() {
    let lines = format!("{LOADS}  chip:e1: silu a[tok, o/chip] → y : {{tok:8, o:4/chip}} f32  after(chip:m1)\n");
    let Ok(Answer::Different(d)) = answer(&flat(PRODUCT), "f", &over_o(&lines)) else { panic!("it is not whole") };
    assert!(d.at.is_none() && d.problem.message.ends_with("{tok:8, o:4/chip} f32, which is not whole"), "{}", d.problem.message);
}

/// Several computations in one: its definition does not say what it computes, so the answer is not "different".
#[test]
fn an_instruction_that_the_model_does_not_have() {
    let lines = "op both x{*, over}, w{*, over} → {*} whole over\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, o:4} f32 ^\n  chip:b1: both x[tok, h], w[h, o] over=h → y : {tok:8, o:4} f32 ^  after(chip:ld1, chip:ld2)\n";
    let e = answer(&flat(PRODUCT), "f", &over_o(lines)).unwrap_err();
    assert!(matches!(&e, Unclear::Unknown { at, what } if at == "chip:b1" && what.contains("what both computes")), "{e}");
}

#[test]
fn many_layers() {
    let (model, f, s) = compiled("layers-ffn", |m| m.replace("layer:3", "layer:32"), false);
    assert!(s.program.instrs.len() > 1000);
    assert_eq!(same(&model, &f, &s, &Instructions::standard()), Ok(Answer::Same));
}
