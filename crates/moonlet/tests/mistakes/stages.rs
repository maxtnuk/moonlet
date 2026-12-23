//! A sum over one level in several stages: `group=chip[{0 1}{2 3}]`.

use super::*;
use test_case::test_case;

// it adds the same parts twice
#[test_case("stage-2", "AR4", &[change("pcie:ar2", "group=chip[{0 2}{1 3}]", "group=chip")]; "the next all_reduce is not a stage")]
#[test_case("stage-2", "AR4", &[
    add("pcie:ar3: all_reduce y.p1 group=chip op=sum order=[0 1 2 3] → z : {tok:4, ffn:4} f64 ^  after(nvlink:ar1)"),
]; "an all_reduce that is not a stage reads the value between stages too")]
#[test_case("stage-2", "AR5", &[
    change("nvlink:ar1", "→ y.p1 :", "→ y :"),
    change("nvlink:ar1", "+chip", "^"),
    delete("pcie:ar2"),
]; "the second stage is missing")]
#[test_case("stage-2", "AR5", &[change("pcie:ar2", "{0 2}{1 3}", "{0 2}{0 2}{1 3}")]; "a stage has two devices twice")]
#[test_case("stage-2", "AR5", &[change("pcie:ar2", "{0 2}{1 3}", "{0 1}{2 3}")]; "the second stage has the groups of the first")]
#[test_case("stage-2", "AR6", &[change("nvlink:ar1", "order=[0 1]", "order=[0 1 2]")]; "an order for three devices in groups of two")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
