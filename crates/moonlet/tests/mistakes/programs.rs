//! What is wrong between the programs of one file (SPEC-PROVISIONAL 2), and other rules that see several programs.

use super::*;
use moonlet::SystemFile;
use test_case::test_case;

// names and devices
#[test_case("prep-serve", "GR1", &[program("serve on", "prep on")]; "two programs have the same name")]
#[test_case("prep-serve", "GR1", &[program("program serve on chip[0..1]", "program")]; "a program without a name next to another one")]
#[test_case("prep-serve", "GR2", &[program("cpu[0]\n", "gpu[0]\n")]; "the kind of device does not exist")]
#[test_case("prep-serve", "GR2", &[program("cpu[0]\n", "cpu[1]\n")]; "there is no such device")]
#[test_case("prep-serve", "GR2", &[topology("cpu[0] device", "cpu[0] cpu")]; "the kind is an element but not a device")]
#[test_case("prep-serve", "GR3", &[program("cpu[0]\n", "chip[1]\n")]; "one chip is in two programs")]
#[test_case("prep-serve", "GR4", &[
    change("prep/cpu:m1", "cpu:m1:", "chip:m1:"),
    change("serve/pcie:mv1", "prep/cpu:m1", "prep/chip:m1"),
]; "a cpu program computes in chip")]
#[test_case("prep-serve", "SP1", &[
    program("serve on chip[0..1]", "serve on chip[0..1]\n  split chip = chip.a:2 × chip.b:1"),
]; "split lines in a named program")]
#[test_case("prep-serve", "RT3", &[program("\n  return y", "")]; "no program returns a value")]
#[test_case("ping-pong", "RT3", &[program("b on chip[0]", "b on chip[0]\n  return z")]; "two programs return a value")]
// waiting
#[test_case("prep-serve", "GR5", &[
    change("serve/chip:m1", "chip:ld1)", "chip:ld1, prep/cpu:m1)"),
]; "an instruction other than move waits for another program")]
#[test_case("prep-serve", "GR5", &[
    change("serve/pcie:mv1", "prep/cpu:m1)", "prep/cpu:m1, serve/chip:ld1)"),
]; "after names its own program")]
#[test_case("ping-pong", "GR6", &[
    line("a/cpu:e1: add p[tok], v[tok] → u : {tok:8} f64 ^  after(cpu:ld1, pcie:mv1)"),
    line("b/chip:e1: add q[tok], u[tok] → v : {tok:8} f64 ^  after(chip:ld1, pcie:mv1)"),
]; "each program waits for the other one")]
#[test_case("prep-serve", "F5", &[change("serve/pcie:mv1", "prep/cpu:m1", "prep/cpu:m9")]; "after names an instruction that the other program does not have")]
#[test_case("prep-serve", "F8", &[change("serve/pcie:mv1", "  after(prep/cpu:m1)", "")]; "the move does not wait for the value")]
// what is moved
#[test_case("prep-serve", "MV1", &[
    topology("cpu[0] device", "cpu[0..1] device"),
    topology("cpu[0] — chip[c]", "cpu[c] — chip[c]"),
    program("prep on cpu[0]", "prep on cpu[0..1]"),
]; "the sending program has two devices")]
#[test_case("prep-serve", "MV1", &[change("serve/pcie:mv1", "from=prep", "from=serve")]; "a move from its own program")]
#[test_case("prep-serve", "MV1", &[change("serve/pcie:mv1", "move x", "move X")]; "the other program does not make the value")]
#[test_case("prep-serve", "MV2", &[change("serve/pcie:mv1", "tok:8", "tok:4")]; "the size changes")]
#[test_case("prep-serve", "MV2", &[change("serve/pcie:mv1", "{tok:8, hidden:4/chip}", "{hidden:4/chip, tok:8}")]; "the order of axes changes")]
#[test_case("prep-serve", "MV3", &[change("serve/pcie:mv1", "hidden:4/chip} f64", "hidden:4} f64 +chip")]; "the moved value becomes a partial sum")]
// the way
#[test_case("prep-serve", "MV4", &[
    change("serve/pcie:mv1", "pcie:mv1:", "nvswitch:mv1:"),
    change("serve/chip:m1", "pcie:mv1", "nvswitch:mv1"),
]; "nvswitch does not lead to the cpu")]
#[test_case("prep-serve", "MV4", &[
    topology("\n  edge cpu[0] — chip[c]  pcie bw=64", ""),
    change("serve/pcie:mv1", "pcie:mv1:", "nvswitch:mv1:"),
    change("serve/chip:m1", "pcie:mv1", "nvswitch:mv1"),
]; "nothing joins the cpu and the chips")]
#[test_case("prep-serve", "MV5", &[
    topology("cpu[0] device", "cpu[0..1] device"),
    topology("cpu[0] — chip[c]", "cpu[c] — chip[c]"),
    // only the first program, on two CPUs
    program("\n\nprogram serve on chip[0..1]\n  return y", ""),
    delete("serve/pcie:mv1"),
    delete("serve/chip:ld1"),
    delete("serve/chip:m1"),
    delete("serve/nvswitch:ar1"),
    program("prep on cpu[0]", "prep on cpu[0..1]\n  return x"),
    change("prep/cpu:ld1", "feat:6} f64 ^", "feat:6/cpu} f64"),
    change("prep/cpu:ld2", "feat:6, hidden:4} f64 ^", "feat:6/cpu, hidden:4} f64"),
    line("prep/cpu:m1: matmul raw[tok, feat/cpu], P[feat/cpu, hidden] contract=feat → x.p : {tok:8, hidden:4} f64 +cpu  after(cpu:ld1, cpu:ld2)"),
    add("prep/pcie:ar1: all_reduce x.p group=cpu op=sum order=[0 1] → x : {tok:8, hidden:4} f64 ^  after(cpu:m1)"),
]; "communication between cpus")]
fn breaks(base: &str, rule: &str, edits: &[Edit]) {
    let text = edited(&format!("sections/{base}"), edits);
    let file = SystemFile::parse(base, &text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(file.to_string(), text);
    common::twins::same_judgement(&text, &moonlet::ops::known());
    let found = file.verify().unwrap().violations;
    assert!(rules(&found).contains(rule), "{rule} is not among the violations:{}", shown(&found));
    // each one says a line of the program it is about
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    for f in &found {
        let line = lines[f.line - 1];
        match &f.at {
            Some(at) => assert!(line.starts_with(&format!("{}:{}: ", at.binary, at.id)), "{f}: {line}"),
            None => assert!(["program", "split", "return"].iter().any(|w| line.starts_with(w)), "{f}: {line}"),
        }
    }
}
