//! What may be a mistake or not (SPEC 6): the verifier only notes it.

use super::*;
use test_case::test_case;

#[test_case("ops-kv-g", "N5", &[change("chip:m2", " ^chip⟨2⟩", "")]; "the mark of a replicated digit is missing")]
#[test_case("ops-kv-g", "LD3", &[
    change("chip:ld3", "kv:8/(node·chip⟨4⟩), g:2/chip⟨2⟩, hd:2} f64", "kv:8, g:2, hd:2} f64 ^"),
]; "a weight is loaded whole and cut where it is read")]
#[test_case("ffn-chip-3", "RT2", &[
    change("chip:m1", "y.s :", "y :"),
    delete("nvswitch:ag1"),
    delete("chip:tr1"),
]; "the returned value is not gathered, and padded")]
#[test_case("ffn-chip-3", "RT2", &[change("nvswitch:ag1", "→ y.g", "→ y"), delete("chip:tr1")]; "the returned value is still padded")]
#[test_case("hidden-chip", "RT1", &[
    add("chip:m2: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → z.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)"),
]; "nothing reads a partial sum")]
fn is_only_noted(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).only_notes(rule);
}
