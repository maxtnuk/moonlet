//! How an instruction, or `return`, reads its inputs.

use super::*;
use test_case::test_case;

#[test_case("hidden-chip", "O1", &[
    change("chip:m1", "x[tok, hidden/chip]", "x[hidden/chip, tok]"),
]; "the axes are in another order than where the value is made")]
#[test_case("ops-kv-g", "O2", &[change("chip:e3", "g/chip⟨2⟩, hd]", "g, hd]")]; "a split value is read as if it were whole")]
#[test_case("ops-kv-g", "O3", &[
    change("chip:e12", "o[tok", "o.c1[tok"),
    change("chip:e12", "ib:ar2", "nvswitch:ar1"),
]; "a value is read before it is reduced over node")]
#[test_case("norm-pad", "O3", &[
    change("chip:e2", "xn.ss[tok]", "xn.ss.c1[tok]"),
    change("chip:e2", "ib:ar2", "nvswitch:ar1"),
]; "a sum of squares is read before it is fully reduced")]
#[test_case("pp-node2", "O4", &[change("chip:e1@2", "@node:1", "@node:0")]; "the receiving side names the wrong owner")]
#[test_case("pp-node2", "O4", &[
    delete("ib:sd1@1"),
    change("chip:e1@2", "r@1.to1[", "r@1["),
    change("chip:e1@2", "ib:sd1@1", "chip:e10@1"),
    change("chip:e10@2", "r@1.to1[", "r@1["),
    change("chip:e10@2", "ib:sd1@1", "chip:e10@1"),
]; "the send between two layers is missing")]
#[test_case("hidden-chip", "RT4", &[program("return y", "return y.p")]; "a partial sum is returned")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
