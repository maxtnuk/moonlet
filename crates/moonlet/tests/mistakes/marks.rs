//! Sizes and marks in a type: `/chip`, `^chip`, `▹18{0}`.

use super::*;
use test_case::test_case;

#[test_case("hidden-chip", "N1", &[change("chip:ld1", "tok:8,", "tok:8/chip,")]; "one level splits two axes")]
#[test_case("ops-kv-g", "N1", &[change("chip:ld4", "(node·chip⟨4⟩)", "(chip·chip⟨4⟩)")]; "a level and a digit of it split one axis")]
#[test_case("hidden-chip", "N2", &[change("nvswitch:ar1", "ffn:16", "ffn:12")]; "an axis has another size on another line")]
#[test_case("ffn-chip-3", "N3", &[everywhere("▹18", "▹15"), everywhere("→18", "→15")]; "the padded size is smaller than the actual size")]
#[test_case("ops-kv-g", "N4", &[change("chip:m2", "^chip⟨2⟩", "^chip⟨4⟩")]; "a digit that splits an axis is marked as replicated")]
#[test_case("ffn-chip-3", "N6", &[change("chip:m1", "▹18{0}", "▹18{1}")]; "the padding value changes along the way")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
