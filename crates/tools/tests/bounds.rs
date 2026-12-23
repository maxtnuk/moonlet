//! A program with an upper bound for an axis is compiled once, and runs with inputs of every size up to it.

mod common;

use common::*;
use moonlet_device::{read_folder, Parts};
use moonlet_runtime::{npy, Format, Tensor};
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

const ONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";
const FOUR: &str = "level chip device\nlevel node = chip × 4  nvswitch bw=900\n";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";

/// The axis stays in the result, so padding is trimmed at the end.
const KEPT: &str = "dim tok: ..10, h:4, o:3

f(x : {tok, h} f64, w : {h, o} f64):
  a = silu(x *[h] w)
  return softmax(a, over=o) + a
";
/// The axis is summed away, so padding must not count.
const SUMMED: &str = "dim tok: ..10, h:4, o:3

f(x : {tok, h} f64, w : {h, o} f64, y : {tok, m:2} f64):
  return softmax(silu(x *[h] w), over=o) *[tok] y
";

/// With other element types than `f64`, and with `f32`, which `y` has because it says nothing.
const TYPES: &str = "dim tok: ..10, h:4, o:3

f(x : {tok, h} bf16, w : {h, o} bf16, y : {tok, o}):
  a = silu(x *[h] w)
  return convert(a, to=f32) * y
";

/// Exit code, and what is written to standard error.
fn moonlet(args: &[&str]) -> (i32, String) {
    let o = Command::new(MOONLET).args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stderr).unwrap())
}

/// Compiles the model once and splits it.
fn parts(name: &str, model: &str, topology: &str, lines: &str) -> PathBuf {
    let dir = folder(&format!("bounds-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("t.topo.moonlet"), topology).unwrap();
    std::fs::write(dir.join("f.place.moonlet"), format!("use f.logical.moonlet\nuse t.topo.moonlet\nplace f on G:\n{lines}")).unwrap();
    for args in [["compile", "f.place.moonlet", "f.system.moonlet"], ["split", "f.system.moonlet", "parts"]] {
        let (code, err) = moonlet(&[args[0], s(&dir.join(args[1])), "-o", s(&dir.join(args[2]))]);
        assert_eq!((code, err.as_str()), (0, ""));
    }
    dir
}

/// Numbers that differ from cell to cell.
fn cells(seed: usize, shape: &[usize]) -> Vec<f64> {
    (0..shape.iter().product()).map(|k: usize| ((k * 7 + seed * 5) % 11) as f64 / 4.0 - 1.0).collect()
}

fn inputs(dir: &Path, name: &str, all: &[(&str, &[usize])]) -> PathBuf {
    let to = dir.join(name);
    std::fs::create_dir(&to).unwrap();
    for (k, (value, shape)) in all.iter().enumerate() {
        npy::write(&to.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), cells(k, shape)), &Format::f64()).unwrap();
    }
    to
}

fn product(x: &[f64], w: &[f64], columns: usize) -> Vec<f64> {
    let inner = w.len() / columns;
    (0..x.len() / inner * columns).map(|n| (0..inner).map(|k| x[n / columns * inner + k] * w[k * columns + n % columns]).sum()).collect()
}

/// The result, computed here for n entries.
fn expected(model: &str, n: usize) -> (Vec<usize>, Vec<f64>) {
    let (x, w, y) = (cells(0, &[n, 4]), cells(1, &[4, 3]), cells(2, &[n, 2]));
    let a: Vec<f64> = product(&x, &w, 3).into_iter().map(|v| v / (1.0 + (-v).exp())).collect();
    let s: Vec<f64> = a.chunks(3).flat_map(|r| r.iter().map(|v| v.exp() / r.iter().map(|u| u.exp()).sum::<f64>())).collect();
    if model == KEPT {
        return (vec![n, 3], a.iter().zip(&s).map(|(a, s)| a + s).collect());
    }
    let turned: Vec<f64> = (0..3 * n).map(|k| s[k % n * 3 + k / n]).collect();
    (vec![3, 2], product(&turned, &y, 2))
}

/// Compiled once for each case. With 1 entry most devices have only padding, and 8 entries need none.
#[test_case("whole", ONE, ""; "one device")]
#[test_case("tok", FOUR, "  chip: tok\n"; "divided")]
#[test_case("h", FOUR, "  chip: h\n"; "another axis is divided")]
#[test_case("levels", NODES, "  node: tok\n  chip: h\n"; "an axis per level")]
#[test_case("both", NODES, "  node,chip: tok\n"; "over two levels")]
fn every_size(name: &str, topology: &str, lines: &str) {
    for (kind, model) in [("kept", KEPT), ("summed", SUMMED)] {
        let dir = parts(&format!("{name}-{kind}"), model, topology, lines);
        for n in [1, 5, 8, 10] {
            let all: [(&str, &[usize]); 3] = [("x", &[n, 4]), ("w", &[4, 3]), ("y", &[n, 2])];
            let (from, to) = (inputs(&dir, &format!("in{n}"), &all), dir.join(format!("out{n}")));
            let (code, err) = moonlet(&["run", s(&dir.join("parts")), "--inputs", s(&from), "--results", s(&to)]);
            assert_eq!((code, err.as_str()), (0, ""), "{kind}, {n}");
            let (shape, want) = expected(model, n);
            let made = npy::read(&to.join("f.npy"), &shape, &Format::f64()).unwrap();
            assert!(made.data().iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12), "{kind}, {n}: {made:?}\n{want:?}");
        }
    }
}

/// Every result is rounded to its element type, also in the padded pieces, so all bits are the same.
#[test_case("whole", ONE, ""; "one device")]
#[test_case("tok", FOUR, "  chip: tok\n"; "divided")]
fn element_types(name: &str, topology: &str, lines: &str) {
    let dir = parts(&format!("types-{name}"), TYPES, topology, lines);
    let round = |dtype: &str, n: usize, x: Vec<f64>| Format::standard(dtype).round(Tensor::new(vec![n, 3], x)).unwrap().data().to_vec();
    for n in [1, 5, 8, 10] {
        let (from, to) = (dir.join(format!("in{n}")), dir.join(format!("out{n}")));
        std::fs::create_dir(&from).unwrap();
        let (x, w, y) = (cells(0, &[n, 4]), cells(1, &[4, 3]), cells(2, &[n, 3]));
        for (value, shape, x, dtype) in [("x", [n, 4], &x, "bf16"), ("w", [4, 3], &w, "bf16"), ("y", [n, 3], &y, "f32")] {
            npy::write(&from.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), x.clone()), &Format::standard(dtype)).unwrap();
        }
        let (code, err) = moonlet(&["run", s(&dir.join("parts")), "--inputs", s(&from), "--results", s(&to)]);
        assert_eq!((code, err.as_str()), (0, ""), "{n}");
        let product = round("bf16", n, product(&x, &w, 3));
        let a = round("bf16", n, product.into_iter().map(|v| v / (1.0 + (-v).exp())).collect());
        let want = round("f32", n, a.iter().zip(&y).map(|(a, y)| a * y).collect());
        assert_eq!(npy::read(&to.join("f.npy"), &[n, 3], &Format::standard("f32")).unwrap().data(), want, "{n}");
    }
}

#[test_case(11, 11, "the axis tok has 11 entries in x, but the program was compiled for at most 10"; "over the bound")]
#[test_case(0, 0, "the axis tok has no entries in x"; "empty")]
#[test_case(5, 6, "the axis tok has 5 entries in x and 6 in y"; "inputs that differ")]
fn refused_before_the_start(x: usize, y: usize, why: &str) {
    let dir = parts(&format!("refused-{x}-{y}"), SUMMED, FOUR, "  chip: tok\n");
    let from = inputs(&dir, "in", &[("x", &[x, 4]), ("w", &[4, 3]), ("y", &[y, 2])]);
    let (code, err) = moonlet(&["run", s(&dir.join("parts")), "--inputs", s(&from), "--results", s(&dir.join("out"))]);
    assert!(code == 1 && err.contains(why) && err.lines().count() == 1 && !dir.join("out").exists(), "{err}");
}

/// Commands that need a number say so.
#[test]
fn not_yet() {
    let dir = parts("not-yet", KEPT, FOUR, "  chip: tok\n");
    let system = dir.join("f.system.moonlet");
    let all = [
        vec!["build", s(&dir.join("parts")), "-o", s(&dir.join("built"))].into_iter().map(|a| a.to_string()).collect::<Vec<_>>(),
        ["compare", s(&system), s(&system), "--random", "1"].map(|a| a.to_string()).into(),
        ["time", s(&system), "--random", "1"].map(|a| a.to_string()).into(),
    ];
    for args in all {
        let o = Command::new(MOONLET).args(&args).output().unwrap();
        let said = String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).into_owned();
        assert!(o.status.code() == Some(1) && said.contains("known only when the program starts"), "{args:?}: {said}");
    }
}

/// Devices compare the fingerprint when they meet. So those that found different sizes do not start.
#[test]
fn all_devices_use_the_same_size() {
    let dir = parts("same", KEPT, FOUR, "  chip: tok\n");
    let all = Parts::read("parts", &read_folder(s(&dir.join("parts"))).unwrap()).unwrap();
    let with = |n: usize| {
        let from = inputs(&dir, &format!("in{n}"), &[("x", &[n, 4]), ("w", &[4, 3])]);
        all.with_sizes(&all.sizes(&from).unwrap()).unwrap().source
    };
    let (five, six) = (with(5), with(6));
    assert!(five != six && five != all.source);
}
