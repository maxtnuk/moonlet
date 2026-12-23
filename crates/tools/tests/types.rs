//! Element types other than `f64`: run, build and compare.

mod common;

use common::*;
use moonlet::System;
use moonlet_runtime::{npy, whole_shape, Format, Tensor};
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

fn moonlet(args: &[&str]) -> (i32, String, String) {
    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("programs");
    let o = Command::new(MOONLET).args(args).env("CARGO_TARGET_DIR", work).env("CARGO_NET_OFFLINE", "true").output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
}

fn runs(parts: &Path, inputs: &Path, results: &Path, more: &[&str]) {
    let args = [&["run", s(parts), "--inputs", s(inputs), "--results", s(results), "--timeout", "5"], more].concat();
    let (code, _, err) = moonlet(&args);
    assert_eq!((code, err.as_str()), (0, ""), "{}", parts.display());
}

/// Every partial sum is rounded, and then the whole sum, so the system is not bit by bit the product that is rounded once.
#[test_case("f32", 24, "<f4"; "f32")]
#[test_case("f16", 11, "<f2"; "f16")]
#[test_case("bf16", 8, "<f4"; "bf16")]
fn split_products_are_close_to_the_undivided_one(dtype: &str, digits: i32, numpy: &str) {
    for name in PRODUCTS.iter().chain(&PIPELINES) {
        let text = system(name).replace(" f64", &format!(" {dtype}"));
        let dir = folder(&format!("types-{dtype}-{name}"));
        let ((inputs, matrices), parts, out) = (inputs(&dir, &text, 5), split(&dir, &text), dir.join("out"));
        runs(&parts, &inputs, &out, &[]);
        let sys = System::parse(name, &text).unwrap();
        let ty = &sys.program.instrs.iter().map(|p| &p.instr.out).find(|v| v.name == sys.returns).unwrap().ty;
        let file = out.join(format!("{}.npy", sys.returns));
        let y = npy::read(&file, &whole_shape(ty).unwrap(), &Format::standard(dtype)).unwrap();
        compare_in(2f64.powi(1 - digits), &y, &matrices, factors(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(String::from_utf8_lossy(&std::fs::read(&file).unwrap()[..64]).contains(&format!("'descr': '{numpy}'")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// `x` is `f64`, and every conversion is a line. The sums are in `bf16`, `f16` and `f32`, and a device sends every type.
const MIXED: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} bf16
  chip:ld3: load b ← ext → b : {tok:8/chip} f16
  chip:e1: convert x[tok, hidden/chip] → x.b : {tok:8, hidden:4/chip} bf16  after(chip:ld1)
  chip:m1: matmul x.b[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → h.p : {tok:8, ffn:16} bf16 +chip  after(chip:e1, chip:ld2)
  nvswitch:ar1: all_reduce h.p group=chip op=sum → h : {tok:8, ffn:16} bf16 ^  after(chip:m1)
  chip:e2: silu h[tok, ffn] → s : {tok:8, ffn:16} bf16 ^  after(nvswitch:ar1)
  chip:e3: convert s[tok/chip, ffn] → s.h : {tok:8/chip, ffn:16} f16  after(chip:e2)
  chip:e4: mul s.h[tok/chip, ffn], b[tok/chip] → m : {tok:8/chip, ffn:16} f16  after(chip:e3, chip:ld3)
  nvswitch:ag1: all_gather m group=chip axis=tok order=[0 1] → m.g : {tok:8, ffn:16} f16 ^  after(chip:e4)
  chip:e5: convert m.g[tok, ffn] → y : {tok:8, ffn:16} f32 ^  after(nvswitch:ag1)
  return y
";

fn files(folder: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all: Vec<_> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()).map(|p| (p.file_name().unwrap().into(), std::fs::read(&p).unwrap())).collect();
    all.sort();
    all
}

/// The executables round where the interpreter does, and what was recorded can be played back.
#[test]
fn executables_round_like_the_interpreter() {
    let norm = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests/systems/norm.system.moonlet")).unwrap();
    for (name, text) in [("mixed", MIXED.to_string()), ("norm", norm.replace(" f64", " bf16")), ("move", THERE_AND_BACK.replace(" f64", " f16"))] {
        let dir = folder(&format!("types-build-{name}"));
        let ((inputs, matrices), parts) = (inputs(&dir, &text, 5), split(&dir, &text));
        let at = |f: &str| dir.join(f);
        runs(&parts, &inputs, &at("interpreted"), &[]);
        let (code, _, err) = moonlet(&["build", s(&parts), "-o", s(&at("built"))]);
        assert_eq!((code, err.as_str()), (0, ""), "{name}");
        runs(&parts, &inputs, &at("joint"), &["--built", s(&at("built")), "--record", s(&at("recording"))]);
        assert!(files(&at("interpreted")) == files(&at("joint")), "{name}");
        for device in ["0", "1"] {
            let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&at("alone")), "--device", device, "--replay", s(&at("recording"))]);
            assert_eq!((code, err.as_str()), (0, ""), "{name}");
        }
        assert!(files(&at("alone")).iter().all(|f| files(&at("joint")).contains(f)), "{name}");
        if name == "mixed" {
            let cells = |n: &str| matrices.iter().find(|m| m.0 == n).unwrap().1.data();
            let round = |dtype: &str, x: f64| Format::standard(dtype).round(Tensor::full(vec![], x)).unwrap().data()[0];
            let y = npy::read(&at("joint/y.npy"), &[8, 16], &Format::standard("f32")).unwrap();
            for (k, y) in y.data().iter().enumerate() {
                let (tok, ffn) = (k / 16, k % 16);
                let part = |hidden: std::ops::Range<usize>| round("bf16", hidden.map(|h| round("bf16", cells("x")[tok * 4 + h]) * cells("W")[h * 16 + ffn]).sum());
                let h = round("bf16", part(0..2) + part(2..4));
                let silu = round("f16", round("bf16", h / (1.0 + (-h).exp())));
                assert_eq!(*y, round("f16", silu * cells("b")[tok]), "[{tok}, {ffn}]");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

const ONE: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3} FROM ^
  chip:e1: convert x[t] → y : {t:3} TO ^  after(chip:ld1)
  return y
";

/// Nothing is stored that is not the number.
#[test_case("f32", "f64", 0.1, "x.npy: the cell [1] is 0.1, which f32 cannot hold: the file has f64 numbers, and reading rounds nothing. Save it with np.save(…, x.astype(np.float32)), or write f64 for this input in the model"; "an input that would be rounded")]
#[test_case("bf16", "f64", 0.1, "which bf16 cannot hold: the file has f64 numbers, and reading rounds nothing. Round them to bf16 before you save them, or write f64 for this input in the model, and there convert(…, to=bf16)"; "an element type that NumPy does not have")]
#[test_case("i32", "f64", 2.5, "which i32 cannot hold: the file has f64 numbers, and reading rounds nothing. Save only whole numbers that i32 has"; "a fraction in the ids")]
#[test_case("i64", "f64", 9007199254740992.0, "x.npy: the cell [1] is 9007199254740992.0, but the runtime holds every number as an f64"; "a whole number that f64 has only in part")]
#[test_case("f64", "i32", 2.5, "chip:e1: the cell [1] is 2.5, which i32 cannot hold"; "a fraction")]
#[test_case("f64", "i32", 3e9, "chip:e1: the cell [1] is 3000000000.0, which i32 cannot hold"; "too large")]
fn numbers_that_a_type_cannot_hold(from: &str, to: &str, x: f64, why: &str) {
    let dir = folder(&format!("types-refused-{from}-{to}-{x}"));
    let parts = split(&dir, &ONE.replace("FROM", from).replace("TO", to));
    std::fs::create_dir(dir.join("inputs")).unwrap();
    npy::write(&dir.join("inputs/x.npy"), &Tensor::new(vec![3], vec![1.0, x, 2.0]), &Format::f64()).unwrap();
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&dir.join("inputs")), "--results", s(&dir.join("out"))]);
    assert!(code == 1 && err.contains(why), "{err}");
}

#[test]
fn padding_that_a_type_cannot_hold_is_refused_before_the_start() {
    let text = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:3} bf16 ^\n  chip:pd1: pad x axis=t 3→4 value=257 → y : {t:3▹4{257}} bf16 ^  after(chip:ld1)\n  return y\n";
    let dir = folder("types-padding");
    let ((inputs, _), parts) = (inputs(&dir, text, 1), split(&dir, text));
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join("out"))]);
    assert!(code == 1 && err.contains("chip:pd1: pad: y is padded with 257, which bf16 cannot hold"), "{err}");
}

/// The undivided system and a split one: rounding is no difference, and a mistake is one.
#[test_case("f32"; "f32")]
#[test_case("f16"; "f16")]
#[test_case("bf16"; "bf16")]
fn compare_allows_what_the_type_loses(dtype: &str) {
    let one = "topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load W ← ext → W : {hidden:4, ffn:16} f64 ^
  chip:ld2: load x ← ext → x : {tok:8, hidden:4} f64 ^
  chip:m1: matmul x[tok, hidden], W[hidden, ffn] contract=hidden → y : {tok:8, ffn:16} f64 ^  after(chip:ld1, chip:ld2)
  return y
";
    let dir = folder(&format!("types-compare-{dtype}"));
    let put = |name: &str, text: &str| {
        let file = dir.join(name);
        std::fs::write(&file, text.replace(" f64", &format!(" {dtype}"))).unwrap();
        s(&file).to_string()
    };
    let one = put("one", one);
    let (code, out, _) = moonlet(&["compare", &one, &put("two", &system("hidden-chip")), "--random", "1,2,3,4,5"]);
    assert!(code == 0 && out.contains("\"same_bits\": false"), "{out}");
    // one more instruction at the end
    let line = "  chip:e9: silu y.q[tok, ffn] → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)\n  return y\n";
    let wrong = put("wrong", &system("hidden-chip").replace("→ y : ", "→ y.q : ").replace("  return y\n", line));
    let (code, out, err) = moonlet(&["compare", &one, &wrong, "--random", "1"]);
    assert!(code == 1 && out.contains("{\"result\": \"different\""), "{out}{err}");
}
