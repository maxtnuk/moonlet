//! `unflatten`, `flatten` and `window` in compiled programs, which run with one process per device: against values that are computed here, and as
//! executables.

mod common;

use common::*;
use moonlet_runtime::{npy, Format, Tensor};
use std::path::Path;
use test_case::test_case;

const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const THREE: &str = "level chip device\nlevel node = chip × 3  nvswitch bw=900\n";

/// These say f64, so that the results can be compared to the last digits. Weights with the axis of all heads, so the heads have to be taken apart.
const ATTENTION: &str = "f(x : {t:3, h:8} f64, wq : {h, q:8} f64, wk : {h, k:8} f64, wv : {h, v:8} f64, wo : {o:8, y:5} f64):
  q = unflatten(x *[h] wq, q -> head:4, hd)
  k = rename(unflatten(x *[h] wk, k -> head, hd), t -> s)
  v = rename(unflatten(x *[h] wv, v -> head, hd), t -> s)
  a = softmax(q *[hd] k, over=s)
  return flatten(a *[s] v, head, hd -> o) *[o] wo
";
/// Cell (t, a, b, c) moves to (t, b, a·c), with axes that are not neighbours.
const MOVES: &str = "f(x : {t:3, h:12} f64):
  y = unflatten(x, h -> a:2, b:3, c)
  return flatten(y, a, c -> d)
";
const PADDED: &str = "f(x : {t:3, head:4, hd:2} f64):
  return flatten(silu(x), head, hd -> h)
";

/// x[1::2] of t, and one entry of an axis in the middle.
const EVERY_SECOND: &str = "f(x : {t:8, a:3, h:4} f64):
  return unflatten(x, t -> j, r:2)[r=1][a=2]
";

/// The parts of x change places, and one of them stands twice.
const PARTS: &str = "f(x : {t:5, h:7} f64, y : {k:2, t} f64):
  a, b = cut(x, h -> p:3, q)
  return join(b, y, silu(a), b, q, k, p, q -> all)
";

/// The last cell of an axis that is divided, with padding, times the one before it.
const LAST: &str = "f(x : {t:5, h:4} f64):
  return x[t=-1] * silu(x)[t=-2]
";

/// Windows with everything that can be said about them, in a convolution over t, and the largest of each window.
const WINDOWS: &str = "f(x : {t:9, h:4} f64, w : {k:3, h, n:2} f64):
  w3 = window(x, t -> s, k:3, stride=2, dilation=2, before=2, after=2)
  return join(w3 *[k, h] w, amax(w3 - 5, over=k), n, h -> all)
";

/// Each t sees its two neighbours. Without a stride, windows meet the last entry and the one after it, which a sum would count twice.
const AROUND: &str = "f(x : {t:9, h:4} f64):
  return sum(window(x, t -> t, k:3, before=1, after=1) - 5, over=k)
";

/// Each t sees itself and the two before it. t is divided, so the windows reach into the piece of another device.
const CAUSAL: &str = "f(x : {t:9, h:4} f64, w : {k:3, h} f64):
  return sum(window(x, t -> t, k:3, before=2) * w, over=k)
";

/// The axes before t stay before it, as in PyTorch, and are divided.
const CHANNELS: &str = "f(x : {b:2, h:4, t:9} f64, w : {h, k:3} f64):
  return sum(window(x, t -> t, k:3, before=2) * w, over=k)
";

fn succeeds(args: &[&str]) {
    let (code, out, err) = moonlet(args);
    assert_eq!(code, 0, "{args:?}: {out}{err}");
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// x · w, for matrices with this number of columns.
fn product(x: &[f64], w: &[f64], columns: usize) -> Vec<f64> {
    let inner = w.len() / columns;
    (0..x.len() / inner * columns).map(|n| (0..inner).map(|k| x[n / columns * inner + k] * w[k * columns + n % columns]).sum()).collect()
}

fn attention(x: &[&[f64]]) -> Vec<f64> {
    let [q, k, v] = [1, 2, 3].map(|n| product(x[0], x[n], 8));
    let mut o = vec![0.0; 3 * 8];
    for (t, head) in (0..3).flat_map(|t| (0..4).map(move |h| (t, h))) {
        let score: Vec<f64> = (0..3).map(|s| (0..2).map(|d| q[t * 8 + head * 2 + d] * k[s * 8 + head * 2 + d]).sum::<f64>().exp()).collect();
        let sum: f64 = score.iter().sum();
        (0..2).for_each(|d| o[t * 8 + head * 2 + d] = (0..3).map(|s| score[s] / sum * v[s * 8 + head * 2 + d]).sum());
    }
    product(&o, x[4], 5)
}

fn moves(x: &[&[f64]]) -> Vec<f64> {
    // the result is {t:3, d:4, b:3}
    (0..36).map(|n| (n / 12, n / 3 % 4, n % 3)).map(|(t, d, b)| x[0][t * 12 + d / 2 * 6 + b * 2 + d % 2]).collect()
}

fn every_second(x: &[&[f64]]) -> Vec<f64> {
    (0..16).map(|n| x[0][(n / 4 * 2 + 1) * 12 + 2 * 4 + n % 4]).collect()
}

fn parts(x: &[&[f64]]) -> Vec<f64> {
    let row = |t: usize| [3, 4, 5, 6].map(|h| x[0][t * 7 + h]);
    let of = |t: usize| [&row(t)[..], &[x[1][t], x[1][5 + t]], &[0, 1, 2].map(|h| silu(x[0][t * 7 + h])), &row(t)].concat();
    (0..5).flat_map(of).collect()
}

fn last(x: &[&[f64]]) -> Vec<f64> {
    (0..4).map(|h| x[0][16 + h] * silu(x[0][12 + h])).collect()
}

/// The entries of a window that exist: the number inside of it, and that on the axis.
fn seen(n: usize, stride: usize, dilation: usize, before: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..3).filter_map(move |k| Some((k, (n * stride + k * dilation).checked_sub(before).filter(|t| *t < 9)?)))
}

fn windows(x: &[&[f64]]) -> Vec<f64> {
    let conv = |s: usize, n: usize| seen(s, 2, 2, 2).flat_map(|(k, t)| (0..4).map(move |h| x[0][t * 4 + h] * x[1][(k * 4 + h) * 2 + n])).sum();
    let most = |s: usize, h: usize| seen(s, 2, 2, 2).map(|(_, t)| x[0][t * 4 + h] - 5.0).fold(f64::NEG_INFINITY, f64::max);
    (0..5).flat_map(|s| [conv(s, 0), conv(s, 1), most(s, 0), most(s, 1), most(s, 2), most(s, 3)]).collect()
}

fn around(x: &[&[f64]]) -> Vec<f64> {
    (0..36).map(|n| seen(n / 4, 1, 1, 1).map(|(_, t)| x[0][t * 4 + n % 4] - 5.0).sum()).collect()
}

fn causal(x: &[&[f64]]) -> Vec<f64> {
    (0..36).map(|n| seen(n / 4, 1, 1, 2).map(|(k, t)| x[0][t * 4 + n % 4] * x[1][k * 4 + n % 4]).sum()).collect()
}

fn channels(x: &[&[f64]]) -> Vec<f64> {
    (0..72).map(|n| seen(n % 9, 1, 1, 2).map(|(k, t)| x[0][n / 9 * 9 + t] * x[1][n / 9 % 4 * 3 + k]).sum()).collect()
}

fn padded(x: &[&[f64]]) -> Vec<f64> {
    x[0].iter().map(|x| silu(*x)).collect()
}

#[test_case("attention-heads", ATTENTION, NODES, "node: h\n  chip: wq.q, wk.k, wv.v, wo.o", attention, &[3, 5], true; "heads and hidden")]
#[test_case("attention-all", ATTENTION, NODES, "node,chip: wq.q", attention, &[3, 5], false; "one weight divided over four devices")]
#[test_case("moves", MOVES, NODES, "node: t\n  chip: h", moves, &[3, 4, 3], true; "neighbours change")]
#[test_case("second", EVERY_SECOND, NODES, "node: t\n  chip: h", every_second, &[4, 4], true; "every second entry")]
#[test_case("parts", PARTS, NODES, "node: h\n  chip: t", parts, &[5, 13], true; "cut and joined, with another axis divided and padded")]
#[test_case("parts-gathered", PARTS, NODES, "node: k\n  chip: h", parts, &[5, 13], false; "the axes that are cut and joined are divided")]
#[test_case("last", LAST, NODES, "node: h\n  chip: t", last, &[4], true; "entries from the end of a divided axis")]
#[test_case("windows", WINDOWS, NODES, "node: h\n  chip: n", windows, &[5, 6], true; "windows, with channels and filters divided")]
#[test_case("windows-of-pieces", WINDOWS, NODES, "node: h\n  chip: t", windows, &[5, 6], false; "windows over a divided axis")]
#[test_case("around", AROUND, NODES, "chip: h", around, &[9, 4], false; "windows around each entry")]
#[test_case("causal", CAUSAL, THREE, "chip: t", causal, &[9, 4], true; "windows that are divided like their axis")]
#[test_case("channels", CHANNELS, NODES, "node: b\n  chip: h", channels, &[2, 4, 9], false; "windows on the last axis, with those before it divided")]
#[test_case("padded", PADDED, THREE, "chip: head", padded, &[3, 8], true; "a device with nothing but padding")]
fn values(name: &str, model: &str, topology: &str, lines: &str, want: fn(&[&[f64]]) -> Vec<f64>, shape: &[usize], build: bool) {
    let dir = folder(&format!("regroup-{name}"));
    let [place, system, results] = ["f.place.moonlet", "f.system.moonlet", "results"].map(|n| dir.join(n));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("f.topo.moonlet"), topology).unwrap();
    std::fs::write(&place, format!("use f.logical.moonlet\nuse f.topo.moonlet\nplace f on G:\n  {lines}\n")).unwrap();
    succeeds(&["compile", s(&place), "-o", s(&system)]);
    let text = std::fs::read_to_string(&system).unwrap();
    let parts = split(&dir, &text);
    let (inputs, made) = inputs(&dir, &text, 7);
    // in the order of the model
    let names: Vec<&str> = model.lines().next().unwrap().split(" : ").map(|p| p.rsplit([' ', '(']).next().unwrap()).collect();
    let made: Vec<&[f64]> = names.iter().filter_map(|n| made.iter().find(|(m, _)| m == n)).map(|(_, x)| x.data()).collect();
    let want = want(&made);
    let check = |folder: &Path| {
        let y = npy::read(&folder.join("f.npy"), shape, &Format::f64()).unwrap();
        assert!(y.data().len() == want.len() && y.data().iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12), "{:?} {:?}, not {want:?}\n{text}", y.shape(), y.data());
    };
    succeeds(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&results)]);
    check(&results);
    if build {
        let (built, again) = (dir.join("built"), dir.join("again"));
        succeeds(&["build", s(&parts), "-o", s(&built)]);
        succeeds(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&again), "--built", s(&built)]);
        check(&again);
        // both compute the same in the same order
        assert_eq!(std::fs::read(results.join("f.npy")).unwrap(), std::fs::read(again.join("f.npy")).unwrap());
    }
}

const BF16: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, h:8/chip} bf16
  chip:e1: unflatten x[t, h/chip] h→a:4,b:2 → y : {t:3, a:4/chip, b:2} bf16  after(chip:ld1)
  chip:e2: silu y[t, a/chip, b] → s : {t:3, a:4/chip, b:2} bf16  after(chip:e1)
  chip:e3: flatten s[t, a/chip, b] a,b→k → z.s : {t:3, k:8/chip} bf16  after(chip:e2)
  nvswitch:ag1: all_gather z.s group=chip axis=k order=[0 1] → z : {t:3, k:8} bf16 ^  after(chip:e3)
  return z
";

/// Moving cells rounds nothing: only `silu` does.
#[test]
fn cells_of_bf16() {
    let dir = folder("regroup-bf16");
    let parts = split(&dir, BF16);
    let (inputs, made) = inputs(&dir, BF16, 3);
    let format = Format::standard("bf16");
    let want = format.round(Tensor::new(vec![3, 8], made[0].1.data().iter().map(|x| silu(*x)).collect())).unwrap();
    assert!(want.data().iter().zip(made[0].1.data()).any(|(y, x)| *y != silu(*x)), "nothing is rounded, so this shows nothing");
    let [results, built, again] = ["results", "built", "again"].map(|n| dir.join(n));
    succeeds(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&results)]);
    succeeds(&["build", s(&parts), "-o", s(&built)]);
    succeeds(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&again), "--built", s(&built)]);
    for folder in [results, again] {
        assert_eq!(npy::read(&folder.join("z.npy"), &[3, 8], &format).unwrap().data(), want.data(), "{}", folder.display());
    }
}
