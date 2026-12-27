//! Values in a memory that the topology names (SPEC-PROVISIONAL 5). The files are those of `corpus/memory`.

use super::*;
use test_case::test_case;

#[test_case("product"; "a product in the memory of each device")]
#[test_case("layers"; "two memories one behind the other, padding on the way, and a loop")]
#[test_case("two-memories"; "a loop for each of two memories, and a last round that is shorter")]
#[test_case("rounds"; "a product in rounds, each with a piece of the input")]
fn right(base: &str) {
    nothing_found(&format!("memory/{base}"));
}

/// What brings a value out of the memory where it was computed, as it is in the file and without it.
const OUT: &str = "product.p : {tok:64, o:512} f32 +core  after(core:m1)";

#[test_case("product", "ME1", &[("+core in scratch", "+core in l3")], "`l3` must be a memory of the topology, which has `dram`, `scratch`"; "a memory that is not there")]
#[test_case("product", "ME1", &[(OUT, "product.p : {tok:64, o:512} f32 +core in dram  after(core:m1)")], "`dram` is the default memory, so `in dram` must be left out"; "the default memory by its name")]
#[test_case("product", "ME1", &[("  memory scratch", "  memory l2 of core  cache size=1MiB  from dram\n  memory scratch"), ("+core in scratch", "+core in l2")], "the hardware decides what is in `l2`, a `cache`"; "a cache")]
#[test_case("product", "ME2", &[(OUT, "product.p : {tok:64, o:512} f32 +core in scratch  after(core:m1)")], "`product.s` and `product.p` are both in `scratch`"; "a copy within one memory")]
#[test_case("product", "ME2", &[(OUT, "product.p : {tok:64, o:512} f32 ^  after(core:m1)")], "gives `{tok:64, o:512} f32 +core`, but the line says"; "a copy that would finish a sum")]
#[test_case("product", "ME2", &[("x.s : {tok:64, h:512/core}", "x.s : {h:512/core, tok:64}")], "gives `{tok:64, h:512/core} f32 in scratch`"; "a copy with the axes in another order")]
#[test_case("product", "DT5", &[("W.s : {h:512/core, o:512} f32", "W.s : {h:512/core, o:512} bf16")], "only `convert` changes the element type"; "a copy that rounds")]
#[test_case("layers", "ME2", &[("/core, h:64} f32 in l2", "/core, h:64} f32")], "`copy` can bring a value only into a memory that the topology joins with `from`, but `x.l2` is in `dram` and `x.l1` in `l1`"; "a copy over a memory in between")]
#[test_case("layers", "ME2", &[("/core, h:64} f32 in l2", "/core, h:64} f32 in l1"), ("copy x.l2[tok/core, h] → x.l1", "silu x.l2[tok/core, h] → x.l1")], "`pad` can bring a value only"; "padding over a memory in between")]
#[test_case("layers", "ME2", &[("core:cp1: copy", "core:cp1: silu")], "only `copy`, `pad` and `trim` bring a value into another memory, but what `silu` reads and writes is in `l1 · l2`"; "another instruction crosses")]
#[test_case("product", "ME3", &[("W.s[h/core, o] contract", "W[h/core, o] contract")], "`matmul` reads `W`, which is in `dram`, but the topology says: `compute matmul, mul, add in scratch`"; "an operand is in the wrong memory")]
#[test_case("product", "ME3", &[("f32 +core in scratch", "f32 +core")], "`matmul` writes `product.s` to `dram`"; "a result is in the wrong memory")]
#[test_case("product", "ME5", &[("x : {tok:64, h:512/core} f32", "x : {tok:64, h:512/core} f32 in scratch")], "`load` reads and writes only the default memory, but `x` is in `scratch`"; "a load")]
#[test_case("product", "ME5", &[("all_reduce product.p", "all_reduce product.s")], "`all_reduce` reads and writes only the default memory, but `product.s` is in `scratch`"; "communication reads")]
#[test_case("product", "ME5", &[("product : {tok:64, o:512} f32 ^", "product : {tok:64, o:512} f32 ^ in scratch")], "but `product` is in `scratch`"; "communication writes")]
#[test_case("product", "ME5", &[("return product", "return product.s")], "the returned value must be in the default memory, but `product.s` is in `scratch`"; "the result")]
#[test_case("layers", "LP4", &[("carry h@l=x.l1", "carry h@l=x.l2")], "one type from the first round to the result"; "a loop carries a value from another memory")]
#[test_case("layers", "LP4", &[("carry h@l=x.l1 → r@2 : {tok:5▹6/core, h:64} f32 in l1", "carry h@l=x.l1 → r@2 : {tok:5▹6/core, h:64} f32 in l2")], "but `r@l "; "a loop yields a value in another memory than its result")]
#[test_case("layers", "LP1", &[("loop l:3", "loop l1:3")], "of levels, of memories"; "a loop has the name of a memory")]
fn breaks_a_rule(base: &str, rule: &str, edits: &[(&str, &str)], why: &str) {
    let found = found(&format!("memory/{base}"), rule, edits);
    assert!(found.iter().any(|f| f.rule.to_string() == rule && f.detail.contains(why)), "{}", shown(&found));
}

/// Nobody writes the name of the default memory.
#[test]
fn help_to_copy_into_the_default_memory() {
    let all = found("memory/product", "ME3", &[("mul, add in scratch", "mul, add in dram")]);
    assert!(all.iter().any(|f| f.help.as_deref() == Some("copy it first: `copy x.s[tok, h/core] → x.s.s : {tok:64, h:512/core} f32`")), "{}", shown(&all));
}

/// The line where most is needed, and the round of the loop.
#[test_case("product", "ME4", "size=512KiB", "size=415KiB", "core:m1 (line 13): `scratch` holds 415 KiB, but this line needs 416 KiB there: `W.s` 256 KiB, `product.s` 128 KiB, `x.s` 32 KiB; only values are counted"; "a line of the program")]
#[test_case("layers", "ME4", "size=64KiB align=64", "size=1KiB align=64", "core:e1@l (line 17): `l1` holds 1 KiB, but `core:e1@0` needs 1792 bytes there: `x.l1` 768 bytes, `r@0` 768 bytes, `w@0.l1` 256 bytes; only values are counted"; "a line of a loop")]
fn too_much_at_once(base: &str, rule: &str, old: &str, new: &str, said: &str) {
    let all = found(&format!("memory/{base}"), rule, &[(old, new)]);
    assert_eq!(all.iter().map(|f| f.to_string()).collect::<Vec<_>>(), [format!("{rule}  {said}")]);
}

/// The default memory is still where communication and the result must be, also if somebody writes its name.
#[test]
fn one_mistake_is_said_once() {
    let edits = [("product.p : {tok:64, o:512} f32 +core", "product.p : {tok:64, o:512} f32 +core in dram"), ("o:512} f32 ^", "o:512} f32 ^ in dram")];
    assert_eq!(rules(&found("memory/product", "ME1", &edits)), ["ME1".to_string()].into());
}

/// Without `memory` lines there is only one memory, and nowhere to copy to.
#[test]
fn a_topology_without_memory() {
    let lines = [("  memory dram of chip  dram size=16GiB\n  memory scratch of core  scratchpad size=512KiB  from dram bw=32\n  compute matmul, mul, add in scratch\n", "")];
    let found = found("memory/product", "ME2", &lines);
    assert_eq!(rules(&found), ["ME1", "ME2"].map(String::from).into());
    assert!(found.iter().any(|f| f.detail.contains("the topology has no memory lines")), "{}", shown(&found));
}

/// A line that says nothing about the memory of an instruction lets it work in every one.
#[test]
fn instructions_that_no_line_names() {
    let text = changed("memory/product", &[("  compute matmul, mul, add in scratch\n", "")]);
    assert_eq!(System::parse("x", &text).unwrap().verify().unwrap().violations, []);
}

/// A program that added an instruction to its table knows it, though no file defines it.
#[test]
fn an_instruction_that_a_program_added() {
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  memory dram of chip  dram size=1KiB\n  compute gated in dram\n\nop gated x{*} → {*}\n\nprogram\n  \
                chip:ld1: load x ← ext → x : {h:4} f32 ^\n  chip:g1: gated x[h] → y : {h:4} f32 ^  after(chip:ld1)\n  return y\n";
    let mut s = System::parse("x", text).unwrap();
    s.ops.clear();
    assert_eq!(s.verify().unwrap().notes, []);
}

/// A line of another program can define it, so this is only noted.
#[test_case("compute matmull, mul", Some("no instruction `matmull` is known here, so this line says nothing about it; did you mean `matmul`?"); "a mistake in writing")]
#[test_case("compute gated, mul", Some("no instruction `gated` is known here, so this line says nothing about it"); "nothing like it")]
#[test_case("compute mul, silu", None; "one that the program does not use")]
fn names_in_a_compute_line(line: &str, said: Option<&str>) {
    let text = changed("memory/product", &[("compute matmul, mul", line)]);
    let r = System::parse("x", &text).unwrap().verify().unwrap();
    assert_eq!(r.violations, []);
    assert_eq!(r.notes.iter().map(|n| (n.line, n.detail.as_str())).collect::<Vec<_>>(), said.map(|s| (6, s)).into_iter().collect::<Vec<_>>());
    let defined = text.replace("\nprogram", "\nop gated x{*} → {*}\nop matmull x{*} → {*}\n\nprogram");
    assert_eq!(System::parse("x", &defined).unwrap().verify().unwrap().notes, []);
}

#[test_case("compute matmul, mul, add in scratch", "compute matmul,mul, add in scratch", "canonical form of this line is"; "spacing of a compute line")]
#[test_case("size=512KiB", "size=0.5MiB", "a whole number of 1 or more"; "a fraction")]
#[test_case("size=16GiB", "size=16384MiB", "canonical form of this line is `memory dram of chip  dram size=16GiB`"; "a size in another unit")]
#[test_case("f32 +core in scratch", "f32 in scratch +core", "expected end of line"; "the memory before the marks")]
#[test_case("f32 +core in scratch", "f32 +core in", "found"; "no name")]
fn cannot_be_read(old: &str, new: &str, why: &str) {
    let e = System::parse("x", &changed("memory/product", &[(old, new)])).unwrap_err().to_string();
    assert!(e.contains(why), "{e}");
}
