//! Programs with loops over pieces, against the same computation without a loop.

mod common;

use common::{folder, moonlet};
use moonlet_runtime::{npy, Format, Tensor};
use std::path::Path;
use test_case::test_case;

const TOP: &str = "topology\n  level core device\n  level chip = core × 4  noc bw=64\n\nprogram\n";

const PRODUCT: &str = "  core:ld1: load x ← ext → x : {t:8, h:32/core} f32
  core:ld2: load W ← ext → W : {h:32/core, o:4} f32
  core:m1: matmul x[t, h/core], W[h/core, o] contract=h → p : {t:8, o:4} f32 +core  after(core:ld1, core:ld2)
  noc:ar1: all_reduce p group=core op=sum order=[0 1 2 3] → y : {t:8, o:4} f32 ^  after(core:m1)
  return y
";

/// The rounds make the rows.
const ROWS: &str = "  core:ld1: load x ← ext → x : {t:8, h:32/core} f32
  core:ld2: load W ← ext → W : {h:32/core, o:4} f32
  core:lp1: loop i:4 → p : {t:8, o:4} f32 +core  after(core:ld1, core:ld2)
    core:m1: matmul x[t/i, h/core], W[h/core, o] contract=h → p.i : {t:8/i, o:4} f32 +core
    yield p.i
  noc:ar1: all_reduce p group=core op=sum order=[0 1 2 3] → y : {t:8, o:4} f32 ^  after(core:lp1)
  return y
";

/// The devices also add up in every round, with one name for four sums.
const REDUCED: &str = "  core:ld1: load x ← ext → x : {t:8, h:32/core} f32
  core:ld2: load W ← ext → W : {h:32/core, o:4} f32
  core:lp1: loop i:4 → y : {t:8, o:4} f32 ^  after(core:ld1, core:ld2)
    core:m1: matmul x[t/i, h/core], W[h/core, o] contract=h → p.i : {t:8/i, o:4} f32 +core
    noc:ar1: all_reduce p.i group=core op=sum order=[0 1 2 3] → y.i : {t:8/i, o:4} f32 ^core  after(core:m1)
    yield y.i
  return y
";

/// The rounds go through pieces of the pieces that the devices have, and add up.
const PARTS: &str = "  core:ld1: load x ← ext → x : {t:8, h:32/core} f32
  core:ld2: load W ← ext → W : {h:32/core, o:4} f32
  core:lp1: loop i:4 → p : {t:8, o:4} f32 +core  after(core:ld1, core:ld2)
    core:m1: matmul x[t, h/(core·i)], W[h/(core·i), o] contract=h → p.i : {t:8, o:4} f32 +core +i
    yield p.i
  noc:ar1: all_reduce p group=core op=sum order=[0 1 2 3] → y : {t:8, o:4} f32 ^  after(core:lp1)
  return y
";

const STEPS: &str = "  core:ld1: load x ← ext → x : {t:16/core, h:8} f32
  core:ld2: load W ← ext → W : {h:8, o:4} f32 ^
  core:m1: matmul x[t/core, h], W[h, o] contract=h → a : {t:16/core, o:4} f32  after(core:ld1, core:ld2)
  core:e1: silu a[t/core, o] → b : {t:16/core, o:4} f32  after(core:m1)
  core:e2: silu b[t/core, o] → c : {t:16/core, o:4} f32  after(core:e1)
  core:e3: silu c[t/core, o] → d : {t:16/core, o:4} f32  after(core:e2)
  noc:ag1: all_gather d group=core axis=t order=[0 1 2 3] → y : {t:16, o:4} f32 ^  after(core:e3)
  return y
";

/// In every round of i, one loop adds up and one carries a value through all its rounds. Both use the names j and a.
const NESTED: &str = "  core:ld1: load x ← ext → x : {t:16/core, h:8} f32
  core:ld2: load W ← ext → W : {h:8, o:4} f32 ^
  core:lp1: loop i:2 → d : {t:16/core, o:4} f32  after(core:ld1, core:ld2)
    core:lp2: loop j:4 → p : {t:16/(core·i), o:4} f32
      core:m1: matmul x[t/(core·i), h/j], W[h/j, o] contract=h → a : {t:16/(core·i), o:4} f32 +j
      yield a
    core:lp3: loop j:3 carry a=p → q : {t:16/(core·i), o:4} f32  after(core:lp2)
      core:m1: silu a[t/(core·i), o] → b : {t:16/(core·i), o:4} f32
      yield b
    yield q
  noc:ag1: all_gather d group=core axis=t order=[0 1 2 3] → y : {t:16, o:4} f32 ^  after(core:lp1)
  return y
";

const LAYERS: &str = "  core:ld1: load x ← ext → x : {t:8} f32 ^
  core:ld2: load w@0 ← ext → w@0 : {t:8} f32 ^
  core:e1: mul x[t], w@0[t] → a : {t:8} f32 ^  after(core:ld1, core:ld2)
  core:ld3: load w@1 ← ext → w@1 : {t:8} f32 ^
  core:e2: mul a[t], w@1[t] → y : {t:8} f32 ^  after(core:e1, core:ld3)
  return y
";

/// A loop over layers around one over pieces. `moonlet split` writes only the outer one out.
const PIECES_IN_LAYERS: &str = "  core:ld1: load x ← ext → x : {t:8} f32 ^
  core:lp1: loop l:2 carry h=x → y : {t:8} f32 ^  after(core:ld1)
    core:ld2@l: load w@l ← ext → w@l : {t:8} f32 ^
    core:lp2@l: loop i:4 → b@l : {t:8} f32 ^  after(core:ld2@l)
      core:e1: mul h[t/i], w@l[t/i] → p : {t:8/i} f32 ^core
      yield p
    yield b@l
  return y
";

/// The other way round: every round reads two inputs, and only the piece of the round.
const LAYERS_IN_PIECES: &str = "  core:ld1: load x ← ext → x : {t:8} f32 ^
  core:lp1: loop i:4 → y : {t:8} f32 ^  after(core:ld1)
    core:e0: silu x[t/i] → s : {t:8/i} f32 ^core
    core:lp2: loop l:2 carry h=s → b : {t:8/i} f32 ^core  after(core:e0)
      core:ld2@l: load w@l ← ext → w@l : {t:8} f32 ^
      core:e1: mul h[t/i], w@l[t/i] → p : {t:8/i} f32 ^core  after(core:ld2@l)
      yield p
    yield b
  return y
";

/// Five rows in a place for eight: one round has padding, and the last one nothing else.
const PADDED: &str = "  core:ld1: load x ← ext → x : {t:5, h:4} f32 ^
  core:ld2: load W ← ext → W : {h:4, o:3} f32 ^
  core:pd1: pad x axis=t 5→8 → x.p : {t:5▹8, h:4} f32 ^  after(core:ld1)
  core:m1: matmul x.p[t, h], W[h, o] contract=h → y.p : {t:5▹8, o:3} f32 ^  after(core:pd1, core:ld2)
  core:tr1: trim y.p axis=t → y : {t:5, o:3} f32 ^  after(core:m1)
  return y
";

const PADDED_ROUNDS: &str = "  core:ld1: load x ← ext → x : {t:5, h:4} f32 ^
  core:ld2: load W ← ext → W : {h:4, o:3} f32 ^
  core:pd1: pad x axis=t 5→8 → x.p : {t:5▹8, h:4} f32 ^  after(core:ld1)
  core:lp1: loop i:4 → y.p : {t:5▹8, o:3} f32 ^  after(core:ld2, core:pd1)
    core:m1: matmul x.p[t/i, h], W[h, o] contract=h → y.i : {t:5▹8/i, o:3} f32 ^core
    yield y.i
  core:tr1: trim y.p axis=t → y : {t:5, o:3} f32 ^  after(core:lp1)
  return y
";

/// Every round fills up its own piece.
const PADDED_IN_ROUNDS: &str = "  core:ld1: load x ← ext → x : {t:5, h:4} f32 ^
  core:ld2: load W ← ext → W : {h:4, o:3} f32 ^
  core:lp1: loop i:3 → y.p : {t:5▹6, o:3} f32 ^  after(core:ld1, core:ld2)
    core:pd1: pad x axis=t 5→6 → x.i : {t:5▹6/i, h:4} f32 ^core
    core:m1: matmul x.i[t/i, h], W[h, o] contract=h → y.i : {t:5▹6/i, o:3} f32 ^core  after(core:pd1)
    yield y.i
  core:tr1: trim y.p axis=t → y : {t:5, o:3} f32 ^  after(core:lp1)
  return y
";

/// Every round reads its piece from the file.
const FILES: &str = "  core:ld2: load W ← ext → W : {h:32/core, o:4} f32
  core:lp1: loop i:4 → p : {t:8, o:4} f32 +core  after(core:ld2)
    core:ld1: load x ← ext → x : {t:8/i, h:32/core} f32
    core:m1: matmul x[t/i, h/core], W[h/core, o] contract=h → p.i : {t:8/i, o:4} f32 +core  after(core:ld1)
    yield p.i
  noc:ar1: all_reduce p group=core op=sum order=[0 1 2 3] → y : {t:8, o:4} f32 ^  after(core:lp1)
  return y
";

/// The last line that `moonlet compare` prints. It must find no difference that rounding does not explain.
fn compared(name: &str, whole: &str, rounds: &str, inputs: &[&str]) -> String {
    let dir = folder(&format!("pieces-{}", name.replace(' ', "-")));
    let file = |name: &str, lines: &str| {
        let file = dir.join(name);
        std::fs::write(&file, format!("{TOP}{lines}")).unwrap();
        file.to_str().unwrap().to_string()
    };
    let (whole, rounds) = (file("whole.system.moonlet", whole), file("rounds.system.moonlet", rounds));
    let (code, out, err) = moonlet(&[&["compare", &whole, &rounds], inputs].concat());
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    out.lines().last().unwrap().to_string()
}

/// Every sum is rounded: in `f32`, 1 + 2⁻²⁴ is 1 again, so two of these parts are lost one after the other. Together they would count.
#[test_case(ROUNDED, 1.0; "round by round")]
#[test_case("  core:lp1: matmul x[a], w[a] contract=a → y : {} f32 ^  after(core:ld1, core:ld2)\n", 1.0 + f64::EPSILON * (1u32 << 29) as f64; "at once")]
fn a_sum_is_rounded_after_every_round(lines: &str, want: f64) {
    let dir = folder(&format!("pieces-rounded-{}", lines.lines().count()));
    let small = 0.5f64.powi(24);
    std::fs::create_dir(dir.join("inputs")).unwrap();
    for (name, cells) in [("x", vec![1.0, small, small]), ("w", vec![1.0; 3])] {
        npy::write(&dir.join(format!("inputs/{name}.npy")), &Tensor::new(vec![3], cells), &Format::f64()).unwrap();
    }
    let parts = common::split(&dir, &format!("{TOP}  core:ld1: load x ← ext → x : {{a:3}} f32 ^\n  core:ld2: load w ← ext → w : {{a:3}} f32 ^\n{lines}  return y\n"));
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (code, _, err) = moonlet(&["run", parts.to_str().unwrap(), "--inputs", &at("inputs"), "--results", &at("results")]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(npy::read(&dir.join("results/y.npy"), &[], &Format::f64()).unwrap().data(), [want]);
}

const ROUNDED: &str = "  core:lp1: loop i:3 → y : {} f32 ^  after(core:ld1, core:ld2)
    core:m1: matmul x[a/i], w[a/i] contract=a → p : {} f32 ^core +i
    yield p
";

const SEEDS: [&str; 4] = ["--random", "1,2", "--tolerance", "0"];

/// The rounds compute every cell in the same way as without a loop.
#[test_case("rows", PRODUCT, ROWS)]
#[test_case("rows that the devices add up", PRODUCT, REDUCED)]
#[test_case("pieces in layers", LAYERS, PIECES_IN_LAYERS)]
#[test_case("padding", PADDED, PADDED_ROUNDS)]
#[test_case("padding in the rounds", PADDED, PADDED_IN_ROUNDS)]
#[test_case("files piece by piece", PRODUCT, FILES)]
fn the_pieces_have_the_same_bits(name: &str, whole: &str, rounds: &str) {
    let last = compared(name, whole, rounds, &SEEDS);
    assert!(last.contains("\"same_bits\": true"), "{last}");
}

/// How far two results may be apart follows from the element type with the fewest digits, also if only a loop has it.
#[test]
fn the_tolerance_knows_the_types_in_a_loop() {
    let lines = |loops: &str| format!("  core:ld1: load x ← ext → x : {{t:8}} f32 ^\n{loops}  return y\n");
    let whole = lines("  core:c1: convert x[t] → b : {t:8} bf16 ^  after(core:ld1)\n  core:c2: convert b[t] → y : {t:8} f32 ^  after(core:c1)\n");
    let rounds = lines("  core:lp1: loop i:4 → y : {t:8} f32 ^  after(core:ld1)\n    core:c1: convert x[t/i] → b : {t:8/i} bf16 ^core\n    core:c2: convert b[t/i] → p : {t:8/i} f32 ^core  after(core:c1)\n    yield p\n");
    let tolerance = |name: &str, a: &str, b: &str| compared(name, a, b, &["--random", "1"]).split_once("\"tolerance\": ").unwrap().1.split(',').next().unwrap().to_string();
    assert_eq!(tolerance("types", &rounds, &rounds), tolerance("types whole", &whole, &whole));
}

/// Sums are added up in another order. Whole numbers small enough for that have no last digits to lose.
#[test_case("parts", PRODUCT, PARTS, &[("x", &[8, 32]), ("W", &[32, 4])])]
#[test_case("loops in a loop", STEPS, NESTED, &[("x", &[16, 8]), ("W", &[8, 4])])]
fn the_parts_have_the_same_sum(name: &str, whole: &str, rounds: &str, shapes: &[(&str, &[usize])]) {
    compared(name, whole, rounds, &["--random", "1,2"]);
    let [whole, rounds] = [whole, rounds].map(|t| t.replace(" f32", " f64"));
    let name = format!("whole {name}");
    let inputs = folder(&format!("pieces-numbers-{}", name.replace(' ', "-")));
    for (k, (v, shape)) in shapes.iter().enumerate() {
        whole_numbers(&inputs, v, shape, k as u64);
    }
    let last = compared(&name, &whole, &rounds, &["--inputs", inputs.to_str().unwrap(), "--tolerance", "0"]);
    assert!(last.contains("\"same_bits\": true"), "{last}");
}

fn whole_numbers(folder: &Path, name: &str, shape: &[usize], seed: u64) {
    let x = Tensor::random(shape, seed);
    let x = Tensor::new(shape.to_vec(), x.data().iter().map(|v| (v * 9.0).round() + 0.0).collect());
    npy::write(&folder.join(format!("{name}.npy")), &x, &Format::f64()).unwrap();
}

/// `silu` first, so this is no pair of the texts above.
#[test]
fn layers_in_pieces() {
    let whole = LAYERS.replace("core:e1: mul x[t]", "core:e0: silu x[t] → s : {t:8} f32 ^  after(core:ld1)\n  core:e1: mul s[t]").replace("after(core:ld1, core:ld2)", "after(core:ld2, core:e0)");
    let last = compared("layers in pieces", &whole, LAYERS_IN_PIECES, &SEEDS);
    assert!(last.contains("\"same_bits\": true"), "{last}");
}

/// Every round needs the state that the one before has left: y[t] = x[t] · s, and then s is silu(s). Computed here a second time.
#[test]
fn a_state_from_round_to_round() {
    let dir = folder("pieces-scan");
    let lines = "  core:ld1: load x ← ext → x : {t:8, h:4} f64 ^
  core:ld2: load h0 ← ext → h0 : {h:4} f64 ^
  core:lp1: loop i:8 carry s=h0 → s8 : {h:4} f64 ^, y : {t:8, h:4} f64 ^  after(core:ld1, core:ld2)
    core:e1: mul x[t/i, h], s[h] → y.i : {t:8/i, h:4} f64 ^core
    core:e2: silu s[h] → s.n : {h:4} f64 ^
    yield s.n, y.i
  core:e3: mul y[t, h], s8[h] → z : {t:8, h:4} f64 ^  after(core:lp1)
  return z
";
    let (x, first) = (Tensor::random(&[8, 4], 1), Tensor::random(&[4], 2));
    let inputs = dir.join("inputs");
    std::fs::create_dir(&inputs).unwrap();
    npy::write(&inputs.join("x.npy"), &x, &Format::f64()).unwrap();
    npy::write(&inputs.join("h0.npy"), &first, &Format::f64()).unwrap();
    let parts = common::split(&dir, &format!("{TOP}{lines}"));
    let (parts, results) = (parts.to_str().unwrap(), dir.join("results"));
    let (code, _, err) = moonlet(&["run", parts, "--inputs", inputs.to_str().unwrap(), "--results", results.to_str().unwrap()]);
    assert_eq!((code, err.as_str()), (0, ""));

    let (mut s, mut want) = (first.data().to_vec(), vec![]);
    for row in x.data().chunks(4) {
        want.extend(row.iter().zip(&s).map(|(x, s)| x * s));
        s.iter_mut().for_each(|s| *s /= 1.0 + (-*s).exp());
    }
    want.iter_mut().enumerate().for_each(|(k, y)| *y *= s[k % 4]);
    let z = npy::read(&results.join("z.npy"), &[8, 4], &Format::f64()).unwrap();
    let far = z.data().iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(far <= 1e-15, "{far}");
}

/// Four sums, one after the other, are stored under four names, so that one device can go on alone.
#[test]
fn one_device_alone() {
    let dir = folder("pieces-alone");
    let (inputs, _) = common::inputs(&dir, &format!("{TOP}{REDUCED}"), 1);
    let parts = common::split(&dir, &format!("{TOP}{REDUCED}"));
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let base = ["run", parts.to_str().unwrap(), "--inputs", inputs.to_str().unwrap(), "--results"];
    let (code, _, err) = moonlet(&[&base[..], &[&at("results"), "--record", &at("recording")]].concat());
    assert_eq!((code, err.as_str()), (0, ""));
    let mut files: Vec<_> = std::fs::read_dir(dir.join("recording/device1")).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).filter(|f| f.ends_with(".npy")).collect();
    files.sort();
    assert_eq!(files, [0, 1, 2, 3].map(|n| format!("noc.lp1_{n}_ar1.npy")));
    let (code, _, err) = moonlet(&[&base[..], &[&at("alone"), "--device", "1", "--replay", &at("recording")]].concat());
    assert_eq!((code, err.as_str()), (0, ""));
    let read = |file: &str| std::fs::read(dir.join(file)).unwrap();
    assert!(read("results/y.device1.npy") == read("alone/y.device1.npy"));
}

/// The loop is one line, whatever is inside of it, also what it loads.
#[test]
fn times_of_a_loop() {
    let dir = folder("pieces-time");
    let file = dir.join("s.system.moonlet");
    std::fs::write(&file, format!("{TOP}{LAYERS_IN_PIECES}")).unwrap();
    let (code, out, err) = moonlet(&["run", "--times", file.to_str().unwrap(), "--random", "1", "--repeat", "2"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let last = out.lines().last().unwrap();
    // 8 cells each of x, y and w@l, and 2 each of s, b, h and p, with 8 bytes in a cell
    assert!(last.contains("\"value_bytes_peak\": 256, \"value_bytes_peak_at\": \"core:e1\""), "{last}");
    assert!(out.contains("core:lp1     loop (compute)"), "{out}");
}

#[test]
fn no_source_for_a_loop() {
    let dir = folder("pieces-build");
    let parts = common::split(&dir, &format!("{TOP}{ROWS}"));
    let (code, _, err) = moonlet(&["build", parts.to_str().unwrap(), "-o", dir.join("built").to_str().unwrap()]);
    assert!(code == 1 && err.contains("core:lp1: loop: there is no source for a loop over pieces yet") && err.contains("1 instructions"), "{err}");
}

/// Refused before anything starts, with the line inside of the loop.
#[test]
fn an_unknown_instruction_in_a_loop() {
    let lines = "  core:ld1: load x ← ext → x : {t:8} f32 ^
  core:lp1: loop i:4 → y : {t:8} f32 ^  after(core:ld1)
    core:h1: hop x[t/i] → p : {t:8/i} f32 ^core
    yield p
  return y
";
    let text = format!("{TOP}{lines}").replace("\nprogram\n", "\nop hop x{*} → {*}\n\nprogram\n");
    let dir = folder("pieces-unknown");
    let (inputs, _) = common::inputs(&dir, &text, 1);
    let parts = common::split(&dir, &text);
    let (code, _, err) = moonlet(&["run", parts.to_str().unwrap(), "--inputs", inputs.to_str().unwrap(), "--results", dir.join("r").to_str().unwrap()]);
    assert!(code == 1 && err.contains("core:h1: hop") && !dir.join("r/y.npy").exists(), "{err}");
}

/// Row 9 of a table with 3 rows is asked for in the round after the first two.
#[test]
fn a_mistake_in_one_round() {
    let dir = folder("pieces-mistake");
    std::fs::create_dir(dir.join("inputs")).unwrap();
    let write = |name: &str, x: Tensor| npy::write(&dir.join(format!("inputs/{name}.npy")), &x, &Format::f64()).unwrap();
    write("E", Tensor::full(vec![3, 2], 1.0));
    write("n", Tensor::new(vec![4], vec![0.0, 1.0, 9.0, 2.0]));
    let lines = "  core:ld1: load E ← ext → E : {row:3, h:2} f32 ^
  core:ld2: load n ← ext → n : {t:4} i32 ^
  core:lp1: loop i:4 → y : {t:4, h:2} f32 ^  after(core:ld1, core:ld2)
    core:e1: lookup E[row, h], n[t/i] axis=row → p : {t:4/i, h:2} f32 ^core
    yield p
  return y
";
    let parts = common::split(&dir, &format!("{TOP}{lines}"));
    let (code, _, err) = moonlet(&["run", parts.to_str().unwrap(), "--inputs", dir.join("inputs").to_str().unwrap(), "--results", dir.join("r").to_str().unwrap()]);
    assert!(code == 1 && err.contains("core:lp1: in round 2 of i: core:e1: ") && !dir.join("r/y.npy").exists(), "{err}");
}
