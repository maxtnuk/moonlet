//! Loops written out: the text of the result, which must be a right program again, and what cannot be written out.

mod common;

use moonlet::error::UnrollError;
use moonlet::{System, SystemFile};
use test_case::test_case;

const TOP: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n";

fn read(text: &str) -> System {
    let s = System::parse("x", text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(s.verify().unwrap().violations, [], "{text}");
    s
}

/// The program lines of what remains without loops, which is a right system that can be read again.
fn unrolled(text: &str) -> String {
    let out = read(text).unroll().unwrap();
    let text = out.to_string();
    assert_eq!(read(&text), out);
    text[text.find("\nprogram\n").unwrap() + 9..].to_string()
}

#[test]
fn a_loop_in_a_loop() {
    // e2 and s2 have one name in all rounds, so they need the numbers of both loops
    let e = read(&common::text("loops/nested.system.moonlet")).unroll().unwrap_err();
    assert!(e.to_string().contains("put the round of the loop into the name"), "{e}");
    let one = "  chip:ld1: load x ← ext → x : {h:4} f64 ^
  chip:ld2: load w ← ext → w : {h:4} f64 ^
  chip:lp1: loop i:2 carry a=x, b=w → p : {h:4} f64 ^, q : {h:4} f64 ^  after(chip:ld1, chip:ld2)
    chip:lp2: loop j:1 carry c=a → t@i : {h:4} f64 ^
      chip:e1@i: mul c[h], w[h] → s : {h:4} f64 ^
      yield s
    chip:e2@i: add t@i[h], b[h] → u@i : {h:4} f64 ^  after(chip:lp2)
    yield b, u@i
  chip:e3: add q[h], p[h] → y : {h:4} f64 ^  after(chip:lp1)
  return y
";
    // the two carried values change places, so p is what the round before the last made
    let want = "  chip:ld1: load x ← ext → x : {h:4} f64 ^
  chip:ld2: load w ← ext → w : {h:4} f64 ^
  chip:e1@0: mul x[h], w[h] → t@0 : {h:4} f64 ^  after(chip:ld1, chip:ld2)
  chip:e2@0: add t@0[h], w[h] → u@0 : {h:4} f64 ^  after(chip:e1@0, chip:ld2)
  chip:e1@1: mul w[h], w[h] → t@1 : {h:4} f64 ^  after(chip:ld2)
  chip:e2@1: add t@1[h], u@0[h] → q : {h:4} f64 ^  after(chip:e1@1, chip:e2@0)
  chip:e3: add q[h], u@0[h] → y : {h:4} f64 ^  after(chip:e2@1, chip:e2@0)
  return y
";
    assert_eq!(unrolled(&format!("{TOP}{one}")), want);
}

/// What a loop yields is the value of the last round, whatever it is.
#[test_case("yield b@l", "chip:e1@1: silu b@0[h] → y : {h:4} f64 ^  after(chip:e1@0)\n", "y"; "what the body makes gets the name of the result")]
#[test_case("yield a", "chip:e1@1: silu x[h] → b@1 : {h:4} f64 ^  after(chip:ld1)\n", "x"; "what the loop carries")]
#[test_case("yield w", "chip:e1@1: silu w[h] → b@1 : {h:4} f64 ^  after(chip:ld2)\n", "w"; "a value from outside")]
#[test_case("yield z@l", "chip:e1@1: silu z@0[h] → b@1 : {h:4} f64 ^  after(chip:ld3@0)\n", "z@1"; "an input keeps its name")]
fn what_is_yielded(line: &str, last: &str, returned: &str) {
    let text = format!(
        "{TOP}  chip:ld1: load x ← ext → x : {{h:4}} f64 ^\n  chip:ld2: load w ← ext → w : {{h:4}} f64 ^\n  \
         chip:lp1: loop l:2 carry a=x → y : {{h:4}} f64 ^  after(chip:ld1, chip:ld2)\n    chip:ld3@l: load z@l ← ext → z@l : {{h:4}} f64 ^\n    \
         chip:e1@l: silu a[h] → b@l : {{h:4}} f64 ^\n    {line}\n  return y\n"
    );
    let out = unrolled(&text);
    assert!(out.contains(last) && out.ends_with(&format!("  return {returned}\n")), "{out}");
}

/// The layers of two nodes with a `send` between them. No name stands for a round any more.
#[test]
fn layers_on_two_nodes() {
    let out = unrolled(&common::text("loops/layers.system.moonlet"));
    assert!(!out.contains("@l") && !out.contains("loop") && !out.contains("chip:lp"), "{out}");
    assert_eq!(out.lines().count(), 2 + 1 + 4 * 7 + 1);
    for line in [
        "chip:e1@0: mul x[tok, hidden], c[hidden] → n@0 : {tok:8, hidden:4} f64 ^chip @node:0  after(chip:ld1, chip:ld2)",
        "chip:e2@1: add r@0[tok, hidden], d@1[tok, hidden] → r@1 : {tok:8, hidden:4} f64 ^chip @node:0  after(chip:e2@0, nvswitch:ar1@1)",
        "ib:sd1@1: send r@1 group=node from=0 to=1 → r@1.to1 : {tok:8, hidden:4} f64 ^chip @node:1  after(chip:e2@1)",
        "chip:e1@2: mul r@1.to1[tok, hidden], c[hidden] → n@2 : {tok:8, hidden:4} f64 ^chip @node:1  after(ib:sd1@1, chip:ld2)",
        "chip:e2@3: add r@2[tok, hidden], d@3[tok, hidden] → y : {tok:8, hidden:4} f64 ^chip @node:1  after(chip:e2@2, nvswitch:ar1@3)",
    ] {
        assert!(out.contains(&format!("  {line}\n")), "{line}\n{out}");
    }
}

#[test]
fn a_program_without_loops_stays() {
    let s = common::valid("pp-node2");
    assert_eq!(s.clone().unroll().unwrap(), s);
}

#[test_case("e1", "b@l", "2", "several instructions would have the name `chip:e1`"; "one name of an instruction")]
#[test_case("e1@l", "b", "2", "several instructions would make `b`"; "one name of a value")]
#[test_case("e1@l", "b@l", "9000000000000", "more than 100000 instructions"; "a number of rounds that is a mistake")]
fn cannot_be_written_out(id: &str, value: &str, rounds: &str, why: &str) {
    let ty = "{h:4} f64 ^";
    let text = format!(
        "{TOP}  chip:ld1: load x ← ext → x : {ty}\n  chip:lp1: loop l:{rounds} carry a=x → y : {ty}  after(chip:ld1)\n    \
         chip:{id}: silu a[h] → {value} : {ty}\n    chip:e2@l: silu {value}[h] → c@l : {ty}  after(chip:{id})\n    yield c@l\n  return y\n"
    );
    let e: UnrollError = read(&text).unroll().unwrap_err();
    assert!(e.to_string().contains(why), "{e}");
}

/// A `move` waits for the line that makes the value, which was in the loop of another program.
#[test]
fn a_loop_in_a_named_program() {
    let text = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load a ← ext → a : {h:4} f64 ^
  cpu:lp1: loop l:2 carry c=a → x : {h:4} f64 ^  after(cpu:ld1)
    cpu:e1@l: silu c[h] → b@l : {h:4} f64 ^
    yield b@l

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {h:4/chip} f64  after(prep/cpu:lp1)
  chip:e1: silu x[h/chip] → y : {h:4/chip} f64  after(pcie:mv1)
  return y
";
    let file = SystemFile::parse("x", text).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((file.to_string(), file.verify().unwrap().violations), (text.to_string(), vec![]));
    let out = file.unroll().unwrap();
    assert!(!out.has_loops() && out.verify().unwrap().violations.is_empty());
    assert!(out.to_string().contains("move x from=prep → x : {h:4/chip} f64  after(prep/cpu:e1@1)"), "{out}");
}
