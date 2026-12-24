//! Loops of which every round computes a piece of a value, next to the model that computes all of it.

use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_same::{same, Answer, Unclear};
use test_case::test_case;

const INPUTS: &str = "x : {t:8, h:4}, v : {t, h}, w : {h, o:4}, u : {n:3, h}, z : {h}, c : {h}";

/// In a word, or why nothing is known.
fn answer(model: &str, lines: &str) -> String {
    let model = moonlet_logical::flatten(&format!("f({INPUTS}):\n  {}\n", model.replace("; ", "\n  ")).parse().unwrap(), Default::default()).unwrap().0;
    let loads = "  chip:ld1: load x ← ext → x : {t:8, h:4} f32 ^\n  chip:ld2: load v ← ext → v : {t:8, h:4} f32 ^\n  chip:ld3: load w ← ext → w : {h:4, o:4} f32 ^\n";
    let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{loads}{lines}  return y\n");
    let system = System::parse("s", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let broken = system.verify().unwrap().violations;
    assert!(broken.is_empty(), "this is for what check does not find: {broken:?}\n{text}");
    match same(&model, "f", &system, &Instructions::standard(), &[]) {
        Ok(Answer::Same(_)) => "same".into(),
        Ok(Answer::Different(_)) => "different".into(),
        Err(Unclear::Unproven(_)) => "unproven".into(),
        Err(why) => why.to_string(),
    }
}

/// A loop with 4 rounds that joins `y.i` or adds it up.
fn rounds(body: &str, out: &str) -> String {
    let body: String = body.lines().map(|l| format!("    {}\n", l.trim())).collect();
    format!("  chip:lp1: loop i:4 → y : {out} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)\n{body}    yield y.i\n")
}

const LAYER: &str = "chip:m1: matmul x[t/i, h], w[h, o] contract=h → a : {t:8/i, o:4} f32 ^chip
    chip:e1: silu a[t/i, o] → b : {t:8/i, o:4} f32 ^chip  after(chip:m1)
    chip:e2: rename b[t/i, o] o→h → c : {t:8/i, h:4} f32 ^chip  after(chip:e1)
    chip:e3: mul c[t/i, h], v[t/i, h] → y.i : {t:8/i, h:4} f32 ^chip  after(chip:e2)";

#[test_case("a = silu(x *[h] w); return rename(a, o -> h) * v" => "same"; "the model")]
#[test_case("a = silu(v *[h] w); return rename(a, o -> h) * v" => "different"; "another input")]
#[test_case("a = exp(x *[h] w); return rename(a, o -> h) * v" => "unproven"; "another instruction")]
fn joined(model: &str) -> String {
    answer(model, &rounds(LAYER, "{t:8, h:4}"))
}

#[test_case("matmul x[t/i, h], v[t/i, h] contract=t", "return x *[t] v" => "same"; "a product")]
#[test_case("sum x[t/i, h] over=t", "return sum(x, over=t)" => "same"; "a sum")]
#[test_case("sumsq x[t/i, h] over=t", "return sum(x, over=t)" => "unproven"; "another sum")]
fn added(op: &str, model: &str) -> String {
    answer(model, &rounds(&format!("chip:m1: {op} → y.i : {{h:4}} f32 ^chip +i"), "{h:4}"))
}

/// 8 entries in 3 rounds of 3: the last one has an entry of padding.
#[test_case("silu" => "same"; "the last round is padded")]
#[test_case("other" => "unproven"; "but the model does something else")]
fn padded(model: &str) -> String {
    let lines = "  chip:pd1: pad x axis=t 8→9 → x.pd : {t:8▹9, h:4} f32 ^  after(chip:ld1)
  chip:lp1: loop i:3 → y.pd : {t:8▹9, h:4} f32 ^  after(chip:pd1)
    chip:e1: silu x.pd[t/i, h] → y.i : {t:8▹9/i, h:4} f32 ^chip
    yield y.i
  chip:tr1: trim y.pd axis=t → y : {t:8, h:4} f32 ^  after(chip:lp1)
";
    answer(if model == "silu" { "return silu(x)" } else { "return silu(x) * 2" }, lines)
}

/// The entries of the whole axis are counted, not those of the round.
#[test]
fn numbers_of_the_whole_axis() {
    let body = "chip:p1: position axis=t → p : {t:8/i} i32 ^chip
    chip:e1: convert p[t/i] → q : {t:8/i} f32 ^chip  after(chip:p1)
    chip:e2: mul x[t/i, h], q[t/i] → y.i : {t:8/i, h:4} f32 ^chip  after(chip:e1)";
    assert_eq!(answer("return x * convert(position(t), to=f32)", &rounds(body, "{t:8, h:4}")), "same");
}

/// What a round reads by its number is another value in each.
#[test_case("u[n:3=i, h]"; "an entry")]
#[test_case("u@i"; "an input")]
fn the_number_of_the_round(source: &str) {
    let lines = format!("  chip:pd1: pad x axis=t 8→9 → x.pd : {{t:8▹9, h:4}} f32 ^  after(chip:ld1)
  chip:lp1: loop i:3 → y.pd : {{t:8▹9, h:4}} f32 ^  after(chip:pd1)
    chip:ld4: load {source} ← ext → u@i : {{h:4}} f32 ^
    chip:e1: mul x.pd[t/i, h], u@i[h] → y.i : {{t:8▹9/i, h:4}} f32 ^chip  after(chip:ld4)
    yield y.i
  chip:tr1: trim y.pd axis=t → y : {{t:8, h:4}} f32 ^  after(chip:lp1)
");
    let found = answer("return x * u[n=0]", &lines);
    assert!(found.starts_with("the rounds of chip:lp1 make pieces"), "{found}");
}

/// A state that goes from round to round is not that of all of them.
#[test]
fn a_loop_that_carries() {
    let lines = "  chip:s0: select v[t, h] axis=t index=0 → s0 : {h:4} f32 ^  after(chip:ld2)
  chip:lp1: loop i:4 carry s=s0 → e : {h:4} f32 ^, y : {t:8, h:4} f32 ^  after(chip:ld1, chip:s0)
    chip:e1: mul x[t/i, h], s[h] → y.i : {t:8/i, h:4} f32 ^chip
    chip:e2: silu s[h] → n : {h:4} f32 ^
    yield n, y.i
";
    let found = answer("return x * v[t=0]", lines);
    assert!(found.starts_with("the rounds of chip:lp1 make pieces"), "{found}");
}

/// Two loops with the same names, one inside of the other, and one after it.
#[test]
fn names_that_are_there_twice() {
    let lines = "  chip:lp1: loop i:2 → a : {t:8, h:4} f32 ^  after(chip:ld1, chip:ld2)
    chip:e1: silu x[t/i, h] → z : {t:8/i, h:4} f32 ^chip
    chip:lp3: loop j:2 → r : {t:8/i, h:4} f32 ^chip  after(chip:e1)
      chip:e2: mul z[t/i, h/j], v[t/i, h/j] → q : {t:8/i, h:4/j} f32 ^chip
      yield q
    yield r
  chip:lp2: loop i:4 → y : {t:8, h:4} f32 ^  after(chip:lp1)
    chip:e1: exp a[t/i, h] → z : {t:8/i, h:4} f32 ^chip
    yield z
";
    assert_eq!(answer("return exp(silu(x) * v)", lines), "same");
    assert_ne!(answer("return exp(silu(v) * x)", lines), "same");
}

/// The rounds of the loop around it are written out, so each has a loop with names of its own.
#[test]
fn a_loop_in_layers() {
    let lines = "  chip:lp1: loop l:3 carry s=x → y : {t:8, h:4} f32 ^  after(chip:ld1, chip:ld2)
    chip:lp2@l: loop i:4 → n@l : {t:8, h:4} f32 ^
      chip:e1: mul s[t/i, h], v[t/i, h] → a : {t:8/i, h:4} f32 ^chip
      chip:e2: silu a[t/i, h] → b : {t:8/i, h:4} f32 ^chip  after(chip:e1)
      yield b
    yield n@l
";
    assert_eq!(answer("a = silu(x * v); b = silu(a * v); return silu(b * v)", lines), "same");
    assert_ne!(answer("a = silu(x * v); return silu(a * v)", lines), "same");
}

/// The entry is that of the outer round, and the line that reads it is in a loop inside of it.
#[test]
fn the_number_of_the_round_around() {
    let lines = "  chip:pd1: pad x axis=t 8→9 → x.pd : {t:8▹9, h:4} f32 ^  after(chip:ld1)
  chip:lp1: loop i:3 → y.pd : {t:8▹9, h:4} f32 ^  after(chip:pd1)
    chip:lp2: loop j:2 → r : {t:8▹9/i, h:4} f32 ^chip
      chip:ld4: load u[n:3=i, h] ← ext → u1 : {h:4} f32 ^
      chip:e1: mul x.pd[t/i, h/j], u1[h/j] → q : {t:8▹9/i, h:4/j} f32 ^chip  after(chip:ld4)
      yield q
    yield r
  chip:tr1: trim y.pd axis=t → y : {t:8, h:4} f32 ^  after(chip:lp1)
";
    let found = answer("return x * u[n=0]", lines);
    assert!(found.starts_with("the rounds of chip:lp1 make pieces"), "{found}");
}

/// Every round reads the same input, whose name is not that of a value.
#[test]
fn an_input_that_is_read_in_every_round() {
    let body = "chip:ld5: load z ← ext → z : {h:4} f32 ^
    chip:e1: mul x[t/i, h], z[h] → a : {t:8/i, h:4} f32 ^chip  after(chip:ld5)
    chip:m1: matmul a[t/i, h], w[h, o] contract=h → y.i : {t:8/i, o:4} f32 ^chip  after(chip:e1)";
    let lines = rounds(body, "{t:8, o:4}");
    assert_eq!(answer("return (x * z) *[h] w", &lines), "same");
    assert_eq!(answer("return (x * c) *[h] w", &lines), "different");
}

/// In every round a state begins with a piece of that round, and goes through a loop of its own.
#[test]
fn a_loop_that_carries_in_a_round() {
    let lines = rounds("chip:e1: silu x[t/i, h] → a : {t:8/i, h:4} f32 ^chip
    chip:lp2: loop l:2 carry s@l=a → b : {t:8/i, h:4} f32 ^chip  after(chip:e1)
      chip:e2@l: mul s@l[t/i, h], v[t/i, h] → n@l : {t:8/i, h:4} f32 ^chip
      yield n@l
    chip:e3: exp b[t/i, h] → y.i : {t:8/i, h:4} f32 ^chip  after(chip:lp2)", "{t:8, h:4}");
    // the lines of the inner loop have two more spaces
    let lines = lines.replace("    chip:e2@l", "      chip:e2@l").replace("    yield n@l", "      yield n@l");
    assert_eq!(answer("return exp(silu(x) * v * v)", &lines), "same");
    assert_eq!(answer("return exp(silu(x) * v)", &lines), "unproven");
    // what is yielded can also be a value from around the inner loop
    assert_eq!(answer("return exp(silu(x))", &lines.replace("yield n@l", "yield a")), "same");
}

/// As many rounds as entries: every piece is one entry, and `d` could be a value that is 1.
#[test]
fn one_entry_in_each_round() {
    let lines = "  chip:s1: sum v[t, h] over=h → d : {t:8} f32 ^  after(chip:ld2)
  chip:lp1: loop i:8 → y : {t:8, h:4} f32 ^  after(chip:ld1, chip:s1)
    chip:e1: silu x[t/i, h] → a : {t:8/i, h:4} f32 ^chip
    chip:e2: mul a[t/i, h], d[t/i] → y.i : {t:8/i, h:4} f32 ^chip  after(chip:e1)
    yield y.i
";
    assert_eq!(answer("return silu(x) * sum(v, over=h)", lines), "same");
    assert_eq!(answer("return silu(x)", lines), "different");
}
