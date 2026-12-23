//! The text of a line, the names of instructions and values, and `after` (SPEC 1.1, 3.1).

use super::*;
use test_case::test_case;

#[test_case("hidden-chip", "F1", &[change("chip:m1", "ffn:16}", "ffn:16")]; "the closing brace of a type is missing")]
#[test_case("hidden-chip", "F1", &[change("nvswitch:ar1", "chip:m1)", "chip:m1@)")]; "after has a tail that is not in the grammar")]
#[test_case("hidden-chip", "F2", &[change("chip:m1", "matmul", "matmull")]; "unknown instruction")]
fn cannot_be_read(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).cannot_be_read(rule);
}

#[test_case("hidden-chip", "F3", &[
    change("chip:ld2", "ld2:", "ld1:"),
    change("chip:m1", ", chip:ld2", ""),
]; "two instructions of a binary have the same name")]
#[test_case("hidden-chip", "F4", &[
    add("nvswitch:ar2: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)"),
]; "two instructions make the same value")]
#[test_case("hidden-chip", "F5", &[
    change("nvswitch:ar1", "after(chip:m1)", "after(chip:m1, chip:m2)"),
]; "after names an instruction that does not exist")]
#[test_case("hidden-chip", "F6", &[change("chip:m1", "chip:ld2)", "chip:ld2, nvswitch:ar1)")]; "after forms a cycle")]
#[test_case("hidden-chip", "F7", &[delete("chip:ld1"), change("chip:m1", "chip:ld1, ", "")]; "a load is missing")]
#[test_case("hidden-chip", "F8", &[change("nvswitch:ar1", "  after(chip:m1)", "")]; "after is missing")]
#[test_case("ops-kv-g", "F8", &[change("chip:m3", ", chip:e8)", ")")]; "one of two entries of after is missing")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
