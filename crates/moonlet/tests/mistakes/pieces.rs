//! Loops that go through the pieces of an axis (SPEC-PROVISIONAL 4). The files are those of `corpus/pieces`.

use super::*;
use test_case::test_case;

#[test_case("joined"; "the pieces of an axis one after the other")]
#[test_case("summed"; "a sum over the rounds")]
#[test_case("nested"; "loops inside of a loop, over pieces of what a device holds")]
#[test_case("padded"; "the last round is shorter")]
#[test_case("scan"; "a state goes from round to round, and every round makes a piece with it")]
fn right(base: &str) {
    nothing_found(&format!("pieces/{base}"));
}

/// What a round of `joined` makes, and what the loop makes of it.
const PIECE: &str = "product.i : {tok:256/i, o:512} f32 +core";
const WHOLE: &str = "product.p : {tok:256, o:512} f32 +core";
/// The line of `joined` after the loop.
const AFTER: &str = "product : {tok:256, o:512} f32 ^";

// ---------------- where the name of a loop can stand ----------------

#[test_case("joined", "LP2", &[(AFTER, "product : {tok:256/i, o:512} f32")], "`/i` names a loop"; "a piece after the loop")]
#[test_case("joined", "LP2", &[(AFTER, "product : {tok:256, o:512} f32 +i")], "`+i` names a loop"; "a part of a sum after the loop")]
#[test_case("joined", "LP2", &[(WHOLE, "product.p : {tok:256/i, o:512} f32 +core")], "`/i` names a loop"; "the result is still a piece")]
#[test_case("joined", "LP2", &[(PIECE, "product.i : {tok:256/i, o:512} f32 ^i +core")], "whose rounds are not devices"; "the same in every round")]
#[test_case("joined", "LP2", &[(PIECE, "product.i : {tok:256/i, o:512} f32 +core @i:0")], "whose rounds are not devices"; "a round is an owner")]
#[test_case("summed", "LP2", &[("+core +i\n    yield product.i", "+core +i\n    noc:ar2: all_reduce product.i group=i op=sum order=[0 1 2 3] → q : {tok:256, o:512} f32 +core  after(core:m1)\n    yield q")], "whose rounds are not devices"; "rounds communicate")]
#[test_case("joined", "L1", &[(PIECE, "product.i : {tok:256/k, o:512} f32 +core")], "`k` must be a level"; "a name that is nowhere")]
#[test_case("joined", "LP2", &[("x[tok/i,", "x[tok/i.a,"), ("tok:256/i,", "tok:256/i.a,")], "a loop has only one digit"; "a part of the rounds")]
#[test_case("summed", "L2", &[("loop i:4", "loop i:3")], "512 must divide by `core · i`"; "pieces of different lengths that no result shows")]
#[test_case("joined", "L2", &[("loop i:4", "loop i:3")], "256 must divide by `i`, which has 3 parts"; "pieces of different lengths")]
#[test_case("nested", "N1", &[("matmul x[tok/(core·i), h/j]", "matmul x[tok/(core·i), h/i]")], "i"; "one round cuts two axes")]
// ---------------- what becomes of a yielded value ----------------
#[test_case("joined", "LP3", &[("x[tok/i,", "x[tok,"), (PIECE, "product.i : {tok:256, o:512} f32 +core")], "only the last one would remain"; "every round makes the whole")]
#[test_case("summed", "LP3", &[("+core +i", "+core")], "only the last one would remain"; "a sum over the rounds is forgotten")]
#[test_case("joined", "LP3", &[(WHOLE, "product.p : {tok:256, o:512} f32 ^")], "the rounds of `i` make `{tok:256, o:512} f32 +core"; "a loop does not reduce over devices")]
#[test_case("joined", "LP3", &[(WHOLE, "product.p : {tok:128, o:512} f32 +core")], "the rounds of `i` make"; "the result is shorter than its pieces")]
#[test_case("summed", "LP3", &[(WHOLE, "product.p : {tok:256, o:512} f64 +core")], "but the loop says `product.p : {tok:256, o:512} f64 +core`"; "the result has another element type")]
#[test_case("joined", "LP3", &[("o:512} f32\n", "o:510▹512} f32\n"), (PIECE, "product.i : {tok:256/i, o:510▹512} f32 +core"), (WHOLE, "product.p : {tok:256, o:509▹512} f32 +core")], "the rounds of `i` make"; "the result has other padding")]
#[test_case("nested", "LP3", &[("matmul x[tok/(core·i)", "matmul x[tok/(i·core)"), ("product.j : {tok:256/(core·i)", "product.j : {tok:256/(i·core)"), ("twice.i : {tok:256/(core·i)", "twice.i : {tok:256/(i·core)")], "`/i` must be the last digit"; "the pieces of a round are not next to each other")]
#[test_case("joined", "LP3", &[("noc bw=64\n", "noc bw=64\n  memory dram of chip  dram size=16GiB\n  memory scratch of core  scratchpad size=1MiB  from dram bw=32\n"), (WHOLE, "product.p : {tok:256, o:512} f32 +core in scratch")], "must be in the memory of `product.i`"; "the result is in another memory")]
#[test_case("joined", "LP3", &[("loop i:4", "loop i:1..4")], "must begin at 0"; "some of the pieces")]
#[test_case("joined", "LP4", &[("yield product.i", "yield product.i, x")], "yields 2 and has 1 result"; "more is yielded than there are results")]
// ---------------- rounds that overlap ----------------
#[test_case("joined", "LP8", &[("loop i:4", "loop i:4 ahead=1")], "nothing in this loop communicates"; "there is nothing to hide")]
#[test_case("joined", "LP8", &[("loop i:4", "loop i:4 ahead=4"), (PIECE, "q : {tok:256/i, o:512} f32 +core\n    noc:ar2: all_reduce q group=core op=sum order=[0 1] → product.i : {tok:256/i, o:512} f32 ^  after(core:m1)"), (WHOLE, "product.p : {tok:256, o:512} f32 ^")], "after the first one, the loop has only 3 rounds"; "more rounds than there are")]
// ---------------- the pieces are those of one value ----------------
#[test_case("joined", "LP7", &[("loop i:4 →", "loop i:4 carry a=x → x4 : {tok:256, h:512/core} f32,"), ("matmul x[", "matmul a["),
    ("    yield product.i", "    core:e1: silu a[tok, h/core] → b : {tok:256, h:512/core} f32\n    yield b, product.i")], "another piece of `a`, but `a` is another value"; "a piece of what the loop carries")]
#[test_case("joined", "LP7", &[("    core:m1: matmul x[tok/i, h/core]", "    core:ld3@i: load w@i ← ext → w@i : {tok:256, h:512/core} f32\n    core:m1: matmul w@i[tok/i, h/core]"), ("o:512} f32 +core\n    yield", "o:512} f32 +core  after(core:ld3@i)\n    yield")], "another piece of `w@i`, but `w@i` is another value"; "a piece of another input in every round")]
#[test_case("scan", "LP7", &[("s[h] → y.i : {t:8/i, h:4} f32 ^", "s.p[h/i] → y.i : {t:8, h:3▹4/i} f32 ^  after(chip:pd1)"), ("mul x[t/i, h]", "mul x[t, h/i]"), ("    chip:e1:", "    chip:pd1: pad s axis=h 3→4 → s.p : {h:3▹4/i} f32 ^\n    chip:e1:"), ("loop i:8", "loop i:4")], "another piece of `s`, but"; "padding cuts a carried value")]
#[test_case("scan", "LP7", &[("silu s[h] → s.n : {h:4} f32 ^", "silu s[h] → s.n : {h:4} f32 ^\n    chip:e5: matmul s.n[h/i], s.n[h/i] contract=h → n : {} f32 ^ +i  after(chip:e2)"), ("f32 ^, y :", "f32 ^, m : {} f32 ^, y :"), ("yield s.n, y.i", "yield s.n, n, y.i"), ("loop i:8", "loop i:4")], "another piece of `s.n`"; "a sum of pieces of what is made from a carried value")]
#[test_case("scan", "LP7", &[("    chip:e1: mul x[t/i, h]", "    chip:ld3: load x@i ← ext → x@i : {t:8/i, h:4} f32 ^\n    chip:e1: mul x@i[t/i, h]"), ("y.i : {t:8/i, h:4} f32 ^", "y.i : {t:8/i, h:4} f32 ^  after(chip:ld3)")], "another piece of `x@i`"; "only a piece of another input is loaded in every round")]
#[test_case("scan", "LP7", &[("mul x[t/i, h], s[h]", "silu x[t/i, h]"), ("y.i : {t:8/i, h:4} f32 ^\n", "z.i : {t:8/i, h:4} f32 ^\n    nvlink:sc1: scatter z.i group=chip root=0 axis=h order=[0 1] → c : {t:8, h:4/chip} f32  after(chip:e1)\n    chip:e5: silu c[t/i, h/chip] → y.i : {t:8/i, h:4/chip} f32  after(nvlink:sc1)\n"), ("y : {t:8, h:4} f32 ^", "y : {t:8, h:4/chip} f32")], "another piece of `c`"; "a value whose type hides that it is a piece")]
// ---------------- the other rules see the digit ----------------
#[test_case("summed", "OP2", &[("+core +i", "+i")], "f32 +core +i`, but the line says"; "a product that is a sum over both")]
#[test_case("summed", "O3", &[("+core +i\n    yield product.i", "+core +i\n    core:e1: silu product.i[tok, o] → q : {tok:256, o:512} f32 +core +i  after(core:m1)\n    yield q")], "must be reduced before it is read"; "a function of a part of a sum")]
#[test_case("joined", "OP1", &[("+core\n    yield product.i", "+core\n    core:e1: softmax product.i[tok/i, o] over=tok → q : {tok:256/i, o:512} f32 +core  after(core:m1)\n    yield q")], "neither split nor padded"; "softmax along the pieces")]
#[test_case("nested", "AG3", &[("    yield twice.i", "    noc:ag2: all_gather twice.i group=core axis=tok order=[0 1 2 3] → g : {tok:256/i, o:512} f32 ^  after(core:lp3)\n    yield g")], ""; "devices join pieces that are not next to each other")]
#[test_case("nested", "O2", &[("matmul x[tok/(core·i)", "matmul x[tok/i")], ""; "a round cuts a value as if it were not split")]
#[test_case("summed", "O2", &[("noc bw=64\n", "noc bw=64\n  level board = chip × 2  pcie bw=32\n"), ("matmul x[tok, h/(core·i)], W[h/(core·i), o]", "matmul x[tok, h/(core·chip·i)], W[h/(core·chip·i), o]"), ("h:512/core} f32\n", "h:512/core} f32 ^chip\n"), ("o:512} f32\n", "o:512} f32 ^chip\n"), ("o:512} f32 +core  after", "o:512} f32 ^chip +core  after")], ""; "a level cuts what is split, together with a loop")]
#[test_case("joined", "OP2", &[(PIECE, "product.i : {tok:256/i, o:512} f32 ^")], "gives `{tok:256/i, o:512} f32 +core`"; "a part of a sum is marked as the whole")]
fn breaks_a_rule(base: &str, rule: &str, edits: &[(&str, &str)], why: &str) {
    let found = found(&format!("pieces/{base}"), rule, edits);
    assert!(found.iter().any(|f| f.rule.to_string() == rule && f.detail.contains(why)), "{}", shown(&found));
}

/// What changes from round to round is read whole, or cut by another loop.
#[test_case("scan", &[("s[h] → s.n : {h:4} f32 ^", "s[h] → s.n : {h:4} f32 ^\n    chip:lp2: loop j:2 → s.d : {h:4} f32 ^\n      chip:e5: mul s[h/j], s[h/j] → s.j : {h:4/j} f32 ^\n      yield s.j"), ("yield s.n,", "yield s.d,"), ("    chip:e2: silu s[h] → s.n : {h:4} f32 ^\n", "")]; "an inner loop cuts it")]
#[test_case("scan", &[("y : {t:8, h:4} f32 ^", "y : {h:4} f32 ^"), ("    chip:e1: mul x[t/i, h], s[h] → y.i : {t:8/i, h:4} f32 ^", "    chip:e0: matmul x[t/i, h], x[t/i, h] contract=t → q : {h:4} f32 ^ +i\n    chip:e1: mul q[h], s[h] → y.i : {h:4} f32 ^ +i  after(chip:e0)"), ("mul y[t, h], s8[h] → z : {t:8, h:4}", "mul y[h], s8[h] → z : {h:4}")]; "it is multiplied with a part of a sum")]
#[test_case("scan", &[("y.i : {t:8/i, h:4} f32 ^", "z.i : {t:8/i, h:4} f32 ^"), ("    chip:e2: silu s[h]", "    chip:e4: silu z.i[t/i, h] → y.i : {t:8/i, h:4} f32 ^  after(chip:e1)\n    chip:e2: silu s[h]")]; "a piece made with it is read")]
#[test_case("joined", &[("  core:ld1: load x ← ext → x : {tok:256, h:512/core} f32\n", ""), ("after(core:ld1, core:ld2)", "after(core:ld2)"), ("    core:m1:", "    core:ld1: load x ← ext → x : {tok:256/i, h:512/core} f32\n    core:m1:"),
    ("o:512} f32 +core\n    yield", "o:512} f32 +core  after(core:ld1)\n    yield")]; "every round loads its piece of one input")]
fn values_of_one_round(base: &str, edits: &[(&str, &str)]) {
    let r = System::parse("x", &changed(&format!("pieces/{base}"), edits)).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
    assert_eq!(shown(&r.violations), "");
}

/// How many cells an axis is padded to when loops and devices split it. The loops are `i` and, inside of it, `j`.
#[test_case(250, 252, "/i", 4, 1, None; "as little as possible")]
#[test_case(250, 256, "/i", 4, 1, None; "rounds of 64")]
#[test_case(250, 332, "/i", 4, 1, None; "one cell in the last round")]
#[test_case(249, 332, "/i", 4, 1, Some("`i` has more rounds than `tok:249▹332/i` needs: one fewer would still have room for 249 cells"); "none in the last round")]
#[test_case(240, 320, "/(i·core)", 4, 1, Some("`i` has"); "devices share a round, and none is in the last one")]
#[test_case(100, 128, "/(core·i)", 2, 1, None; "one core has only padding")]
#[test_case(100, 192, "/(core·i)", 3, 1, Some("room for 128 cells"); "a round more than every core needs")]
#[test_case(100, 128, "/(i·j)", 2, 8, None; "the last outer round leaves inner rounds empty")]
#[test_case(10, 64, "/(i·j)", 1, 8, Some("`j` has more rounds than `tok:10▹64/(i·j)` needs: one fewer would still have room for 56 cells"); "inner rounds that are always empty")]
fn padding_for_rounds(actual: usize, to: usize, split: &str, i: usize, j: usize, why: Option<&str>) {
    let ty = format!("{{tok:{actual}▹{to}{split}, h:4}} f32{}", if split.contains("core") { "" } else { " ^" });
    let text = format!(
        "topology\n  level core device\n  level chip = core × 4  noc bw=64\n\nprogram\n  core:ld1: load x ← ext → x : {{tok:{actual}, h:4}} f32 ^\n  \
         core:lp1: loop i:{i} carry a=x → y : {{tok:{actual}, h:4}} f32 ^  after(core:ld1)\n    core:lp2: loop j:{j} carry b=x → z : {{tok:{actual}, h:4}} f32 ^\n      \
         core:pd1: pad x axis=tok {actual}→{to} → p : {ty}\n      yield b\n    yield a\n  return y\n"
    );
    let found = System::parse("x", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap().violations;
    assert_eq!(rules(&found), why.map(|_| "L3".to_string()).into_iter().collect(), "{}", shown(&found));
    assert!(why.is_none_or(|w| found[0].detail.contains(w)), "{}", shown(&found));
}

/// After the first two lines, `t` has the padding for 8 pieces, although only the 2 nodes still divide it. `pad` answers only for its own axis.
#[test_case("h", "5→8", "t:6▹8/node, h:5▹8/chip", None; "another axis has padding already")]
#[test_case("h", "5→12", "t:6▹8/node, h:5▹12/chip", Some("the padded size of `h:5▹12/chip` must be 8"); "its own axis has too much")]
fn padding_of_another_axis(axis: &str, sizes: &str, ty: &str, why: Option<&str>) {
    let text = format!(
        "topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:6, h:5}} f32 ^\n  \
         chip:pd1: pad x axis=t 6→8 → a : {{t:6▹8/(node·chip), h:5}} f32  after(chip:ld1)\n  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1 2 3] → b : {{t:6▹8/node, h:5}} f32 ^chip  after(chip:pd1)\n  \
         chip:pd2: pad b axis={axis} {sizes} → c : {{{ty}}} f32  after(nvswitch:ag1)\n  return c\n"
    );
    let found = System::parse("x", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap().violations;
    assert_eq!(rules(&found), why.map(|_| "L3".to_string()).into_iter().collect(), "{}", shown(&found));
    assert!(why.is_none_or(|w| found[0].detail.contains(w)), "{}", shown(&found));
}

/// Devices add the parts of one piece after the other, and the rounds put the sums together.
#[test]
fn communication_in_every_round() {
    let text = changed("pieces/joined", &[
        (WHOLE, "product : {tok:256, o:512} f32 ^"),
        ("    yield product.i", "    noc:ar1: all_reduce product.i group=core op=sum order=[0 1 2 3] → q : {tok:256/i, o:512} f32 ^  after(core:m1)\n    yield q"),
        ("  noc:ar1: all_reduce product.p group=core op=sum order=[0 1 2 3] → product : {tok:256, o:512} f32 ^  after(core:lp1)\n", ""),
    ]);
    let r = System::parse("x", &text).unwrap_or_else(|e| panic!("{e}")).verify().unwrap();
    assert_eq!((shown(&r.violations), shown(&r.notes)), (String::new(), String::new()));
}

/// The reader counts one result for each carried value, but a program can also be built.
#[test]
fn more_is_carried_than_yielded() {
    let mut s = System::parse("x", &changed("loops/nested", &[])).unwrap();
    let lp = &mut s.program.instrs.iter_mut().find(|p| !p.instr.bodies.is_empty()).unwrap().instr;
    lp.more.clear();
    lp.bodies[0].yields.pop();
    let found = s.verify().unwrap().violations;
    assert!(found.iter().any(|f| f.detail.contains("it carries 2, yields 1 and has 1 result")), "{}", shown(&found));
}

/// One round is in the memory of a core: 256 KiB for a piece of W, 128 KiB for one of the sum, and 32 KiB for one of x.
#[test_case("415KiB", Some("`scratch` holds 415 KiB, but this line needs 416 KiB there: `W.s` 256 KiB, `product.s` 128 KiB, `x.s` 32 KiB"); "too small for a round")]
#[test_case("416KiB", None; "large enough for a round")]
fn a_memory_with_a_size(size: &str, why: Option<&str>) {
    let r = System::parse("x", &changed("memory/rounds", &[("512KiB", size)])).unwrap().verify().unwrap();
    assert_eq!(r.violations.len(), usize::from(why.is_some()), "{}", shown(&r.violations));
    assert!(why.is_none_or(|w| r.violations[0].rule.to_string() == "ME4" && r.violations[0].detail.contains(w)), "{}", shown(&r.violations));
}

#[test]
fn pieces_are_not_written_out() {
    let e = System::parse("x", &changed("pieces/nested", &[])).unwrap().unroll().unwrap_err();
    assert!(e.to_string().starts_with("the rounds of `core:lp1` make pieces"), "{e}");
}

#[test_case("loop i:4", "loop i:..64", 8, "the number of rounds of `i` must be a number"; "a number that only the start tells")]
#[test_case("loop i:4", "loop i:4 carry ", 8, ""; "carry without a value")]
fn cannot_be_read(old: &str, new: &str, line: usize, why: &str) {
    let e = System::parse("x", &changed("pieces/joined", &[(old, new)])).unwrap_err();
    assert!(e.line == line && e.to_string().contains(why), "{e}");
}
