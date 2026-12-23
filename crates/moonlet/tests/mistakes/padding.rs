//! `pad`, `trim`, and the value of padded cells.

use super::*;
use test_case::test_case;

#[test_case("ffn-chip-3", "PD1", &[
    add("chip:pd2: pad W.pd axis=ffn 16→18 value=0 → W.pd2 : {hidden:4, ffn:16▹18{0}/chip} f64  after(chip:pd1)"),
    change("chip:m1", "W.pd[", "W.pd2["),
    change("chip:m1", "chip:pd1", "chip:pd2"),
]; "pad of an axis that is padded already")]
#[test_case("ffn-chip-3", "PD2", &[change("chip:pd1", "16→18", "16→21")]; "the fields of pad and the type give different sizes")]
// the results do not show it
#[test_case("ffn-chip-3", "PD3", &[change("chip:pd1", "value=0", "value=1")]; "another value than the type says, in cells that are trimmed")]
// the other side multiplies it by 0, so the results do not show it
#[test_case("hidden-ffn-rack3", "PD3", &[change("chip:pd1", "value=0", "value=1")]; "another value than the type says, on one side of a contraction")]
// the results are wrong
#[test_case("hidden-ffn-rack3", "PD3", &[
    change("chip:pd1", "value=0", "value=1"),
    change("chip:pd3", "value=0", "value=1"),
]; "another value than the type says, on both sides of a contraction")]
#[test_case("hidden-ffn-rack3", "PD4", &[
    change("chip:pd1", "value=0", "value=1"),
    change("chip:pd1", "▹6{0}", "▹6{1}"),
    change("chip:pd3", "value=0", "value=1"),
    change("chip:pd3", "▹6{0}", "▹6{1}"),
]; "the type says the value too, but it does not vanish in a sum")]
#[test_case("ffn-chip-3", "PD5", &[
    change("chip:pd1", "hidden:4,", "hidden:4/chip,"),
    change("chip:m1", "W.pd[hidden,", "W.pd[hidden/chip,"),
    change("chip:m1", "x[tok, hidden]", "x[tok, hidden/chip]"),
]; "pad splits an axis that it does not pad")]
#[test_case("ffn-chip-3", "TR1", &[
    line("chip:tr1: trim y.s axis=ffn → y.g : {tok:8, ffn:16/chip} f64  after(chip:m1)"),
    line("nvswitch:ag1: all_gather y.g group=chip axis=ffn order=[0 1 2] → y : {tok:8, ffn:16} f64 ^  after(chip:tr1)"),
]; "trim before the pieces are gathered")]
#[test_case("ffn-chip-3", "TR2", &[change("chip:tr1", "ffn:16}", "ffn:16▹18{0}}")]; "the type is still padded after trim")]
// axes with an upper bound
#[test_case("tok-bound", "N2", &[change("chip:tr1", "tok:..10,", "tok:10,")]; "a size in the place of an upper bound")]
#[test_case("tok-bound", "N3", &[everywhere("→×4", "→×1"), everywhere("▹×4", "▹×1")]; "a multiple of 1, which adds nothing")]
#[test_case("tok-bound", "PD1", &[change("chip:pd1", "..10→", "..12→")]; "pad says another upper bound than the value has")]
#[test_case("tok-bound", "PD2", &[change("chip:pd1", "→×4", "→×8")]; "pad and the type give different multiples")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
