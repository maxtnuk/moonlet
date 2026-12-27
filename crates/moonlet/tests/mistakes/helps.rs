//! What is said to write instead, where that is certain. What is said about the mistake itself is in the other files.

use super::*;
use test_case::test_case;

#[test_case("valid/ffn-chip-3", "L6", &[("[0 1 2]", "[0 1]")] => "write `order=[0 1 2]`"; "order leaves out a device")]
#[test_case("valid/ffn-digits", "AG5", &[("[0 2 4 1 3 5]", "[0 1 2 3 4 5]")] => "write `order=[0 2 4 1 3 5]`"; "the order of the digits is not that of the split line")]
#[test_case("valid/ffn-chip-3", "AG4", &[("[0 1 2]", "[0 1 1]")] => "write `order=[0 1 2]`"; "a device twice")]
#[test_case("valid/hidden-chip", "AR6", &[("[0 1]", "[0 0]")] => "write `order=[0 1]`, or the same numbers in the order in which the parts are to be added"; "a summand twice")]
#[test_case("valid/ffn-chip-node", "AG3", &[("  ib:ag1: all_gather y.s group=node axis=ffn order=[0 1] → y.c1 : {tok:8, ffn:16/chip} f64 ^node", "  nvswitch:ag1: all_gather y.s group=chip axis=ffn order=[0 1] → y.c1 : {tok:8, ffn:16/node} f64 ^chip"), ("ib:ag1)", "nvswitch:ag1)")] => "gather over `node` first"; "the outer digit first")]
#[test_case("valid/ffn-chip-3", "AG1", &[("group=chip axis=ffn", "group=chip axis=ffm")] => "did you mean `axis=ffn`?"; "a name like that of the axis")]
#[test_case("valid/ffn-chip-3", "AG1", &[("group=chip axis=ffn", "group=chip axis=tok")] => "did you mean `axis=ffn`?"; "another axis")]
#[test_case("valid/ffn-chip-node", "AG1", &[("group=chip axis=ffn", "group=node axis=ffn")] => "did you mean `group=chip`?"; "another level")]
#[test_case("valid/hidden-ffn-rack3", "AR1", &[("y.c1 group=node", "y.c1 group=chip")] => "did you mean `group=node`?"; "the parts are on another level")]
#[test_case("valid/hidden-chip", "AR1", &[("contract=hidden → y.p : {tok:8, ffn:16} f64 +chip", "contract=hidden → y.p : {tok:8, ffn:16} f64 ^")] => ""; "no parts at all")]
#[test_case("valid/hidden-chip", "OP1", &[("contract=hidden", "contract=hiden")] => "did you mean `contract=hidden`?"; "a name like that of the axis to sum over")]
#[test_case("valid/hidden-chip", "OP1", &[("contract=hidden", "contract=tokk")] => ""; "a name like that of an axis that only one input has")]
#[test_case("valid/vocab-kv-g", "OP1", &[("contract=kv,g", "contract=kv,gg")] => ""; "one of two axes")]
#[test_case("valid/ffn-chip-3", "PD1", &[("pad W axis=ffn", "pad W axis=ffm")] => "did you mean `axis=ffn`?"; "a name like that of the axis to pad")]
#[test_case("valid/ffn-chip-3", "TR1", &[("trim y.g axis=ffn", "trim y.g axis=ffm")] => "did you mean `axis=ffn`?"; "a name like that of the axis to trim")]
#[test_case("valid/ffn-chip-3", "TR1", &[("trim y.g axis=ffn", "trim y.g axis=tok")] => ""; "an axis that is not padded")]
#[test_case("valid/ffn-chip-3", "L3", &[("▹18", "▹21"), ("→18", "→21")] => "write `16→18`, and `ffn:16▹18/chip` in the result"; "padding further than needed")]
#[test_case("valid/vocab-kv-g", "LK1", &[("axis=vocab →", "axis=vocap →")] => "did you mean `axis=vocab`?"; "a name like that of the axis to look up")]
#[test_case("valid/hidden-chip", "L5", &[("nvswitch:ar1", "chip:ar1")] => "write `nvswitch:ar1` in place of `chip:ar1`"; "a sum on a device")]
#[test_case("valid/ffn-chip-node", "L5", &[("ib:ag1: all", "nvswitch:ag1: all"), ("after(ib:ag1)", "after(nvswitch:ag1)")] => "write `ib:ag1` in place of `nvswitch:ag1`, also in each `after` that names it"; "a link of another level, and a line that waits for it")]
#[test_case("valid/hidden-chip", "L5", &[("chip:ld1: load", "nvswitch:ld2: load")] => ""; "the right name is of another line")]
#[test_case("valid/hidden-chip", "O3", &[("  return y", "  chip:e1: sqrt y.p[tok, ffn] → r : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)\n  return r")] => "read `y`, the whole sum, in place of `y.p`"; "a part of a sum that another line adds up")]
#[test_case("valid/hidden-chip", "O3", &[("  return y", "  chip:e1: sqrt y.p[tok, ffn] → r : {tok:8, ffn:16} f64 ^  after(chip:m1)\n  return r")] => "read `y`, the whole sum, in place of `y.p`, and write `after(nvswitch:ar1)`"; "it does not wait for the sum")]
#[test_case("valid/hidden-chip", "O3", &[("  return y", "  chip:e1: sqrt x[tok, hidden/chip] → q : {tok:8, hidden:4/chip} f64  after(chip:ld1, chip:m1)\n  chip:e2: sqrt y.p[tok, ffn] → r : {tok:8, ffn:16} f64 ^  after(chip:e1)\n  return q, r")] => "read `y`, the whole sum, in place of `y.p`, and write `after(chip:e1, nvswitch:ar1)`"; "it waits for the parts through another line")]
#[test_case("valid/hidden-chip", "F3", &[("  return y", "  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)\n  return y")] => "leave out this line: it is the same as that one"; "one line twice")]
#[test_case("valid/hidden-chip", "F3", &[("chip:ld2: load", "chip:ld1: load")] => ""; "one name for two lines")]
#[test_case("memory/rounds", "LP3", &[("product.p : {tok:256, o:512} f32 +core  after", "product.p : {tok:256/core, o:512} f32  after")] => "in ``core:lp1` (line 12)`, write `product.p : {tok:256, o:512} f32 +core`"; "the rounds make something else")]
#[test_case("loops/entries", "LP4", &[("carry s=b.in → y : {h:8/chip} f64", "carry s=b.in → y : {h:8} f64 ^chip")] => "write `y : {h:8/chip} f64 @node:1`"; "the result of a loop has another type than what it begins with")]
#[test_case("memory/rounds", "LP3", &[("product.p : {tok:256, o:512} f32 +core  after", "product.p : {tok:256, o:512} f32 +core @chip:0  after")] => ""; "the result is on other devices than what the rounds make")]
#[test_case("loops/entries", "LP4", &[("carry s=b.in", "carry s=z"), ("  chip:lp1:", "  chip:ld5: load z ← ext → z : {h:8/chip} f32 @node:1\n  chip:lp1:"), ("after(ib:sd1)", "after(chip:ld5)")] => ""; "what a loop begins with is of another type than its rounds")]
#[test_case("memory/product", "ME5", &[("x : {tok:64, h:512/core} f32", "x : {tok:64, h:512/core} f32 in scratch")] => "write the result to the default memory, and copy it after that"; "a load into another memory")]
#[test_case("memory/product", "ME5", &[("all_reduce product.p", "all_reduce product.s")] => "copy `product.s` to the default memory before, and read that"; "communication reads another memory")]
#[test_case("valid/hidden-ffn-rack3", "O3", &[("  return y", "  chip:e1: sqrt y.p[tok, ffn/pod] → r : {tok:8, ffn:16▹18/pod} f64 ^node ^chip  after(chip:m1)\n  return r")] => "nothing adds up `y.p`, so add the lines `nvswitch:ar2: all_reduce y.p group=chip op=sum order=[0 1 2] → y.p.chip : {tok:8, ffn:16▹18/pod} f64 +node ^chip  after(chip:m1)` and `ib:ar1: all_reduce y.p.chip group=node op=sum order=[0 1] → y.p.sum : {tok:8, ffn:16▹18/pod} f64 ^node ^chip  after(nvswitch:ar2)` before it. Then read `y.p.sum` in place of `y.p` here, and write `after(ib:ar1)`"; "only a part of the sum is there")]
#[test_case("valid/hidden-ffn-rack3", "AR1", &[("y.p group=chip", "y.p group=pod")] => ""; "parts on two other levels")]
fn is_written(file: &str, rule: &str, edits: &[(&str, &str)]) -> String {
    let found = found(file, rule, edits);
    let f = found.iter().find(|f| f.rule.to_string() == rule).unwrap();
    f.help.clone().unwrap_or_default()
}
