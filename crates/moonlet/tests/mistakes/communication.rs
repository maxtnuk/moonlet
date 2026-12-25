//! `all_reduce`, `all_gather`, `all_to_all` and `send`. For a sum in stages, see `stages.rs`.

use super::*;
use test_case::test_case;

#[test_case("hidden-chip", "AR3", &[change("nvswitch:ar1", "op=sum", "op=max")]; "all_reduce of a partial sum with max")]
#[test_case("ffn-chip-3", "AG4", &[change("nvswitch:ag1", " order=[0 1 2]", "")]; "all_gather without order")]
fn cannot_be_read(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).cannot_be_read(rule);
}

#[test_case("hidden-chip", "AR1", &[
    change("nvswitch:ar1", "→ y :", "→ y.c1 :"),
    add("nvswitch:ar2: all_reduce y.c1 group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)"),
]; "all_reduce of a value that is whole already")]
#[test_case("ops-kv-g", "AR2", &[change("nvswitch:ar1", "group=chip", "group=node")]; "all_reduce over another level than the one that disappears")]
#[test_case("ffn-chip-3", "AG1", &[change("nvswitch:ag1", "axis=ffn", "axis=tok")]; "all_gather of an axis that is not split")]
#[test_case("ffn-chip-node", "AG2", &[change("nvswitch:ag2", "ffn:16} f64 ^", "ffn:16/chip} f64")]; "the axis is still split after all_gather")]
#[test_case("ffn-chip-node", "AG3", &[
    line("nvswitch:ag2: all_gather y.s group=chip axis=ffn order=[0 1] → y.c1 : {tok:8, ffn:16/node} f64 ^chip  after(chip:m1)"),
    line("ib:ag1: all_gather y.c1 group=node axis=ffn order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ag2)"),
]; "all_gather of the most significant digit first")]
#[test_case("ffn-chip-3", "AG4", &[change("nvswitch:ag1", "[0 1 2]", "[0 1 1]")]; "order has a device twice")]
#[test_case("ffn-chip-3", "AG5", &[change("nvswitch:ag1", "[0 1 2]", "[2 1 0]")]; "order puts the pieces together in reverse")]
#[test_case("ffn-digits", "AG5", &[
    change("nvswitch:ag1", "[0 2 4 1 3 5]", "[0 1 2 3 4 5]"),
]; "order goes by number, but the split line has the digits in another order")]
#[test_case("ffn-chip-node", "AA1", &[
    line("ib:ag1: all_to_all y.s group=node from=tok to=ffn order=[0 1] → y.c1 : {tok:8/node, ffn:16/chip} f64  after(chip:m1)"),
]; "all_to_all from an axis that is not split")]
#[test_case("ffn-chip-node", "AA2", &[
    line("ib:ag1: all_to_all y.s group=node from=ffn to=tok order=[0 1] → y.c1 : {tok:8, ffn:16/chip} f64 ^node  after(chip:m1)"),
]; "after all_to_all the other axis is not split")]
#[test_case("ffn-chip-node", "AA3", &[
    line("nvswitch:ag2: all_to_all y.s group=chip from=ffn to=tok order=[0 1] → y : {tok:8/chip, ffn:16/node} f64  after(chip:m1)"),
]; "all_to_all of the most significant digit first")]
#[test_case("ffn-chip-node", "AA4", &[
    line("ib:ag1: all_to_all y.s group=node from=ffn to=tok order=[0 0] → y.c1 : {tok:8/node, ffn:16/chip} f64  after(chip:m1)"),
]; "order of all_to_all has a device twice")]
#[test_case("ffn-chip-node", "AA5", &[
    line("ib:ag1: all_to_all y.s group=node from=ffn to=tok order=[1 0] → y.c1 : {tok:8/node, ffn:16/chip} f64  after(chip:m1)"),
]; "order of all_to_all is the reverse")]
#[test_case("pp-node2", "SD1", &[change("ib:sd1@1", "from=0 to=1", "from=1 to=0")]; "from and to are the reverse of the owners")]
#[test_case("pp-node2", "SD2", &[change("ib:sd1@1", "hidden:4}", "hidden:4/chip}")]; "send changes the shape")]
#[test_case("pp-node2", "SD3", &[change("ib:sd1@1", "to=1", "to=0"), change("ib:sd1@1", "@node:1", "@node:0")]; "send to the sender itself")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).breaks(rule);
}
