//! What the output of a compute instruction must be, and which axes it can use.

use super::*;
use test_case::test_case;

#[test_case("hidden-chip", "LD1", &[change("chip:ld1", "load x ←", "load W ←")]; "load reads an input with another name")]
#[test_case("hidden-chip", "LD2", &[change("chip:ld1", "hidden:4/chip} f64", "hidden:4} f64 +chip")]; "load gives a partial sum")]
#[test_case("hidden-chip", "OP1", &[change("chip:m1", "contract=hidden", "contract=tok")]; "matmul contracts an axis that one input does not have")]
#[test_case("hidden-chip", "OP1", &[change("chip:m1", "contract=hidden", "contract=hidden,hidden")]; "matmul contracts an axis twice")]
#[test_case("hidden-ffn-rack3", "OP1", &[
    delete("chip:pd1"),
    change("chip:m1", "x.pd[", "x["),
    change("chip:m1", "chip:pd1", "chip:ld1"),
]; "matmul contracts an axis that is padded on one side only")]
#[test_case("hidden-chip", "OP2", &[change("chip:m1", "+chip", "^")]; "a partial sum is marked as whole")]
#[test_case("hidden-chip", "OP2", &[
    line("chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y : {tok:8, ffn:16} f64 ^  after(chip:ld1, chip:ld2)"),
    delete("nvswitch:ar1"),
]; "a partial sum is marked as whole and the all_reduce is missing")]
#[test_case("ffn-chip-3", "OP2", &[change("chip:m1", "▹18/chip} f64", "▹18} f64 ^")]; "matmul loses the split of an axis")]
#[test_case("ops-kv-g", "OP1", &[
    change("chip:e7", "k0[tok, kv/(node·chip⟨4⟩), hd]", "k0[tok, kv, hd]"),
]; "add reads two values that are split differently")]
#[test_case("ops-kv-g", "OP2", &[change("chip:e2", "n : {tok:4, hidden:4}", "n : {hidden:4}")]; "mul loses an axis")]
#[test_case("ops-kv-g", "OP2", &[change("chip:e10", "b : {tok:4,", "b : {tok:4, t:4,")]; "silu gains an axis")]
// it would normalise within each piece only
#[test_case("ops-kv-g", "OP1", &[change("chip:e9", "over=t", "over=kv")]; "softmax over a split axis")]
#[test_case("ops-pad-kv", "OP1", &[change("chip:e9", "over=t", "over=kv")]; "softmax over a split and padded axis")]
#[test_case("ops-kv-g", "OP1", &[change("chip:e3", "axis=hd", "axis=kv")]; "rotate_half of a split axis")]
#[test_case("ops-kv-g", "PM3", &[everywhere("hd:2", "hd:3")]; "rotate_half of an axis with an odd size")]
#[test_case("ops-kv-g", "RN1", &[change("chip:e8", "tok→t", "tok→hd")]; "rename to an axis that exists")]
#[test_case("every-second", "SL1", &[change("chip:e2", "index=0", "index=2")]; "select an entry that does not exist")]
#[test_case("every-second", "OP2", &[change("chip:e2", "z.s : {j:4/chip, hidden:4}", "z.s : {j:4/chip, r:2, hidden:4}")]; "select keeps the axis")]
#[test_case("vocab-digits-n2c2", "LK1", &[change("chip:e1", "axis=vocab", "axis=tok")]; "lookup along an axis that the table does not have")]
#[test_case("vocab-digits-n2c2", "LK2", &[change("chip:e1", "+node +chip", "^node +chip")]; "lookup in a split table gives no partial sum")]
#[test_case("vocab-digits-n2c2", "LK3", &[change("chip:ld1", "i32", "f64")]; "ids that are not whole numbers")]
#[test_case("cache-kv", "UD1", &[change("chip:e1", "axis=ctx", "axis=tok")]; "update along an axis that the table does not have")]
#[test_case("cache-kv", "UD2", &[change("chip:e1", "{ctx:6/node, kv:4/chip, hd:2} f64", "{ctx:6, kv:4/chip, hd:2} f64 ^node")]; "update puts the rows of all devices together")]
#[test_case("cache-kv", "UD3", &[change("chip:ld2", "i32", "f64")]; "numbers of rows to write that are not whole")]
#[test_case("position", "PO1", &[change("chip:e1", "i32", "i64")]; "position in another element type")]
#[test_case("position", "PO1", &[change("chip:e1", "axis=tok", "axis=h")]; "position of another axis than the result has")]
#[test_case("position", "PO1", &[change("chip:e1", "{tok:7▹8/chip} i32", "{tok:7} i32 +chip")]; "position is no partial sum")]
#[test_case("norm-pad", "OP2", &[change("chip:e1", "+node", "^node")]; "sumsq over a split axis gives no partial sum")]
#[test_case("norm-pad", "RA1", &[
    change("chip:e2", "xn.ss[tok]", "x[tok, hidden]"),
    change("chip:e2", "ib:ar2", "chip:ld1"),
]; "rmsnorm_apply reads a value of another shape as the sum of squares")]
#[test_case("heads", "UF1", &[change("chip:e1", "head:2,hd:4", "head:2,hd:5")]; "unflatten into sizes with another product")]
#[test_case("heads", "UF2", &[change("chip:e1", "hd:4/chip} f64", "hd:4} f64 ^chip")]; "unflatten loses the split of an axis")]
#[test_case("heads", "FL1", &[change("chip:e3", "head,hd→hidden", "head,hd→tok")]; "flatten to an axis that exists")]
#[test_case("heads", "FL2", &[change("chip:e3", "/(node·chip)}", "/(chip·node)}")]; "flatten gives the levels in another order")]
#[test_case("cut-join", "CT1", &[change("chip:e2", "from=7", "from=8")]; "cut past the end of the axis")]
#[test_case("cut-join", "CT2", &[change("chip:e2", "{tok:8/chip, comb:3}", "{tok:8/chip, comb:4}")]; "cut gives more cells than the line takes")]
#[test_case("cut-join", "JN1", &[change("chip:e3", "→at", "→tok")]; "join to an axis that exists")]
#[test_case("cut-join", "JN2", &[change("chip:e3", "at:14", "at:15"), change("nvswitch:ag1", "at:14", "at:15")]; "join gives more cells than the operands have")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
