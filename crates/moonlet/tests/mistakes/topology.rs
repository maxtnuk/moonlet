//! What does not fit the topology: the program alone looks right (SPEC 3.5).

use super::*;
use test_case::test_case;

// all lines agree with each other
#[test_case("hidden-chip", "L1", &[
    everywhere("/chip", "/tile"),
    everywhere("+chip", "+tile"),
    everywhere("group=chip", "group=tile"),
]; "a level that does not exist")]
// the program is that of the base
#[test_case("hidden-chip", "L2", &[topology("chip × 2", "chip × 3")]; "another number of chips, which does not divide the axis")]
// still a multiple of 3; the results do not show it
#[test_case("ffn-chip-3", "L3", &[everywhere("▹18", "▹21"), everywhere("→18", "→21")]; "padding further than needed")]
#[test_case("tok-bound", "L2", &[topology("chip × 4", "chip × 3"), change("nvswitch:ag1", "[0 1 2 3]", "[0 1 2]")]; "a multiple of 4 on 3 chips, whatever the size is")]
#[test_case("tok-bound", "L3", &[everywhere("→×4", "→×8"), everywhere("▹×4", "▹×8")]; "a larger multiple than needed")]
#[test_case("pp-node2", "L4", &[everywhere("@node:1", "@node:2"), everywhere("to=1", "to=2")]; "an owner that does not exist")]
#[test_case("ops-kv-g", "L5", &[
    delete("nvswitch:ar1"),
    add("ib:ar1: all_reduce o.p group=chip op=sum order=[0 1 2 3 4 5 6 7] → o.c1 : {tok:4, hidden:4} f64 +node ^chip.a ^chip.b  after(chip:m5)"),
    change("ib:ar2", "nvswitch:ar1", "ib:ar1"),
]; "a sum over chips on the links between nodes")]
#[test_case("ops-innet", "L5", &[
    delete("sw.node:nr1"),
    change("sw.pod:nr2", "sw.node:nr1", "sw.pod:nr1"),
    add("sw.pod:nr1: switch_reduce o.p group=chip op=sum order=[0 1 2 3 4 5 6 7] → o.c1 : {tok:4, hidden:4} f64 +node ^chip.a ^chip.b  after(chip:m5)"),
]; "a sum over chips in the switch that joins nodes")]
// 18 can be divided by 2 as well, so the program alone looks right
#[test_case("ffn-chip-3", "L6", &[change("nvswitch:ag1", "[0 1 2]", "[0 1]")]; "order leaves out a device")]
#[test_case("stage-2", "L7", &[
    change("nvlink:ar1", "[{0 1}{2 3}]", "[{0 1}]"),
    change("nvlink:ar1", "→ y.p1 :", "→ y :"),
    change("nvlink:ar1", "+chip", "^"),
    delete("pcie:ar2"),
]; "the groups of a stage leave out devices")]
// the sum is the same
#[test_case("ops-kv-g", "L8", &[
    line("ib:ar2: all_reduce o.p group=node op=sum order=[0 1] → o.c1 : {tok:4, hidden:4} f64 ^node +chip.a +chip.b  after(chip:m5)"),
    line("nvswitch:ar1: all_reduce o.c1 group=chip op=sum order=[0 1 2 3 4 5 6 7] → o : {tok:4, hidden:4} f64 ^  after(ib:ar2)"),
    change("chip:e12", "ib:ar2", "nvswitch:ar1"),
]; "the outer level is reduced first")]
// chips 0 and 1 hold the same part of the sum
#[test_case("ops-kv-g", "L9", &[
    add("chip:m6: matmul k0[tok, kv/(node·chip.a), hd], k2[tok, kv/(node·chip.a), hd] contract=kv,hd → u.p : {tok:4} f64 +node +chip.a ^chip.b  after(chip:m2, chip:e6)"),
    add("nvswitch:ar2: all_reduce u.p group=chip[{0 1 2 3 4 5 6 7}] op=sum order=[0 1 2 3 4 5 6 7] → u : {tok:4} f64 +node ^chip.a ^chip.b  after(chip:m6)"),
]; "a stage adds the same part twice")]
// each node has two entries of head, and a chip only a half of each
#[test_case("heads", "L11", &[
    change("chip:e1", "head:2,hd:4", "head:4,hd:2"),
    everywhere("head:2/", "head:4/"),
    everywhere("hd:4/", "hd:2/"),
]; "a device has cells that are not next to each other")]
// the same devices work together
#[test_case("ops-kv-g", "L12", &[change("nvswitch:ar1", "group=chip ", "group=chip.a ")]; "a sum over both digits names one")]
fn does_not_fit(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).does_not_fit_the_topology(rule);
}

const RING: Edit = topology("pcie bw=64", "pcie bw=64  ring");

// chips 0 and 2 are not next to each other. This is not a mistake
#[test_case("stage-2", "L10", &[RING]; "a stage over a ring goes through other devices")]
fn is_only_noted(base: &str, rule: &str, edits: &[Edit]) {
    broken(base, edits).only_notes(rule);
}

#[test]
fn a_note_names_the_group_that_is_not_joined() {
    let notes = broken("stage-2", &[RING]).report("L10").notes;
    let through: Vec<_> = notes.iter().filter(|n| n.rule.to_string() == "L10").map(|n| n.detail.as_str()).collect();
    assert_eq!(through, ["`pcie` links do not join the group `{0 2}` of `chip` among themselves: what it sends goes through other devices"]);
}
