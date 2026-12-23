//! A program with an upper bound for an axis is compiled once, and runs with inputs of every size up to it.

mod common;

use common::*;
use moonlet_device::{read_folder, Parts};
use moonlet_runtime::{npy, Format, Tensor};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use test_case::test_case;

const ONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";
const TWO_CHIPS: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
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

/// Two axes with a bound. `tok` gets a second name.
const TWO: &str = "dim tok: ..10, lat: ..7, h:4

f(x : {tok, h}, y : {lat, h}, z : {lat, tok}):
  s = x *[h] y + z
  a = softmax(x *[h] rename(x, tok -> t), over=t)
  return rename(rmsnorm(s, over=tok), tok -> t) *[t] a
";

/// A CPU pads a value, and gives every chip its piece.
const MOVED: &str = "\
topology
  level chip device
  level node = chip × 4  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load raw ← ext → raw : {tok:..10, h:4} f64 ^
  cpu:e1: silu raw[tok, h] → s : {tok:..10, h:4} f64 ^  after(cpu:ld1)
  cpu:pd1: pad s axis=tok ..10→×4 → x : {tok:..10▹×4, h:4} f64 ^  after(cpu:e1)

program train on chip[0..3]
  pcie:mv1: move x from=prep → x : {tok:..10▹×4/chip, h:4} f64  after(prep/cpu:pd1)
  chip:e1: silu x[tok/chip, h] → y : {tok:..10▹×4/chip, h:4} f64  after(pcie:mv1)
  return y
";

/// Compiles the model once and splits it.
fn parts(name: &str, model: &str, topology: &str, lines: &str) -> PathBuf {
    parts_of(name, model, "f", topology, lines)
}

/// The same for one of several functions.
fn parts_of(name: &str, model: &str, function: &str, topology: &str, lines: &str) -> PathBuf {
    let dir = folder(&format!("bounds-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("t.topo.moonlet"), topology).unwrap();
    std::fs::write(dir.join("f.place.moonlet"), format!("use f.logical.moonlet\nuse t.topo.moonlet\nplace {function} on G:\n{lines}")).unwrap();
    for args in [["compile", "f.place.moonlet", "f.system.moonlet"], ["split", "f.system.moonlet", "parts"]] {
        let (code, _, err) = moonlet(&[args[0], s(&dir.join(args[1])), "-o", s(&dir.join(args[2]))]);
        // the compiler can say that it gathers something
        assert!(code == 0 && (err.is_empty() || err.contains(": note: ")), "{err}");
    }
    dir
}

/// Builds the executables of `parts`. The compiler must have nothing to say.
fn build(dir: &Path) {
    let (code, _, err) = moonlet(&["build", s(&dir.join("parts")), "-o", s(&dir.join("built"))]);
    assert_eq!((code, err.as_str()), (0, ""));
}

/// Runs the interpreter and the executables. The files that they write must be the same.
fn runs(dir: &Path, inputs: &Path, name: &str) -> PathBuf {
    let made = ["out", "built-out"].map(|out| dir.join(format!("{out}{name}")));
    let built = dir.join("built");
    for (to, more) in made.iter().zip([&[][..], &["--built", s(&built)]]) {
        let (code, _, err) = moonlet(&[&["run", s(&dir.join("parts")), "--inputs", s(inputs), "--results", s(to)], more].concat());
        assert_eq!((code, err.as_str()), (0, ""), "{name}: {more:?}");
    }
    let files = made.each_ref().map(|d| {
        let mut all: Vec<_> = std::fs::read_dir(d).unwrap().map(|f| f.unwrap().path()).collect();
        all.sort();
        all.into_iter().map(|f| (f.file_name().unwrap().to_owned(), std::fs::read(&f).unwrap())).collect::<Vec<_>>()
    });
    assert!(files[0] == files[1], "{name}: an executable makes something else");
    made.into_iter().next().unwrap()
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

/// The two halves of the norm know the size of the whole axis from the type of what they read.
#[test_case("chips", FOUR, "  chip: tok\n"; "over one level")]
#[test_case("nodes", NODES, "  node,chip: tok\n"; "over two levels")]
fn a_norm_in_parts(name: &str, topology: &str, lines: &str) {
    let dir = parts(&format!("norm-{name}"), "dim tok: ..10, h:4\n\nf(x : {tok, h} f64):\n  return rmsnorm(x, over=tok)\n", topology, lines);
    let system = std::fs::read_to_string(dir.join("f.system.moonlet")).unwrap();
    assert!(system.contains(": rmsnorm_apply x.pd["), "{system}");
    build(&dir);
    for n in [1, 5, 8, 10] {
        let to = runs(&dir, &inputs(&dir, &format!("in{n}"), &[("x", &[n, 4])]), &n.to_string());
        let x = cells(0, &[n, 4]);
        let size = |h: usize| ((0..n).map(|t| x[t * 4 + h].powi(2)).sum::<f64>() / n as f64 + 1e-5).sqrt();
        let made = npy::read(&to.join("f.npy"), &[n, 4], &Format::f64()).unwrap();
        assert!(made.data().iter().enumerate().all(|(k, y)| (y - x[k] / size(k % 4)).abs() < 1e-12), "{n}: {made:?}");
    }
}

/// Rows of a table whose number is known when the program starts, as in a cache with room for as many as there are.
#[test_case("read", "c[ctx=slot]", ONE, ""; "read")]
#[test_case("read-parts", "c[ctx=slot]", FOUR, "  chip: ctx\n"; "read in parts")]
#[test_case("write", "c[ctx=slot <- k]", ONE, ""; "written")]
#[test_case("write-parts", "c[ctx=slot <- k]", FOUR, "  chip: ctx\n"; "written in parts")]
#[test_case("write-both", "c[ctx=slot <- k]", NODES, "  node: ctx\n  chip: h\n"; "both axes in parts")]
fn a_table_with_a_bound(name: &str, result: &str, topology: &str, lines: &str) {
    let written = if result.contains("<-") { ", k : {tok, h} f64" } else { "" };
    let model = format!("dim ctx: ..10, tok:2, h:2\n\nf(c : {{ctx, h}} f64, slot : {{tok}} i32{written}):\n  return {result}\n");
    let dir = parts(&format!("table-{name}"), &model, topology, lines);
    build(&dir);
    for n in [2, 5, 8, 10] {
        let from = inputs(&dir, &format!("in{n}"), &[("c", &[n, 2]), ("k", &[2, 2])]);
        let slots = |to: &Path, at: [usize; 2]| npy::write(&to.join("slot.npy"), &Tensor::new(vec![2], at.map(|x| x as f64).to_vec()), &Format::standard("i32")).unwrap();
        slots(&from, [n - 1, 0]);
        let (mut c, k) = (cells(0, &[n, 2]), cells(1, &[2, 2]));
        let to = runs(&dir, &from, &n.to_string());
        let want = if !written.is_empty() {
            c[2 * n - 2..].copy_from_slice(&k[..2]);
            c[..2].copy_from_slice(&k[2..]);
            c
        } else {
            [&c[2 * n - 2..], &c[..2]].concat()
        };
        assert_eq!(npy::read(&to.join("f.npy"), &[want.len() / 2, 2], &Format::f64()).unwrap().data(), want, "{n}");
        // the row after the last one
        let wrong = inputs(&dir, &format!("wrong{n}"), &[("c", &[n, 2]), ("k", &[2, 2])]);
        slots(&wrong, [0, n]);
        for more in [vec![], vec!["--built".to_string(), s(&dir.join("built")).to_string()]] {
            let run = ["run", s(&dir.join("parts")), "--inputs", s(&wrong), "--results", s(&dir.join("none"))].map(|a| a.to_string());
            let (code, _, err) = moonlet(&[&run[..], &more].concat().iter().map(|a| &a[..]).collect::<Vec<_>>());
            assert!(code == 1 && err.contains(&format!("the cell [1] of slot is {n}, which is not a row of the table, which has {n} of them")), "{more:?}: {err}");
        }
    }
}

/// Attention over the last 4 tokens. Their keys and values are in a table with 4 places, which are used in turn. `mask` is 0 where a token
/// may read, and −∞ elsewhere.
const CACHE: &str = "dim tok: ..7, t: ..7, ctx:4, hidden:4, kv:7, hd:2

kept(x : {tok, hidden} f64, w : {hidden, kv, hd} f64, cache : {ctx, kv, hd} f64, slot : {tok} i32):
  return cache[ctx=slot <- x *[hidden] w]

step(x : {tok, hidden} f64, wq : {hidden, kv, hd} f64, wk : {hidden, kv, hd} f64, wv : {hidden, kv, hd} f64, kc : {ctx, kv, hd} f64, vc : {ctx, kv, hd} f64,
     slot : {tok} i32, mask : {tok, ctx} f64):
  p = softmax(x *[hidden] wq *[hd] kept(x, wk, kc, slot) + mask, over=ctx)
  return p *[ctx] kept(x, wv, vc, slot)

whole(x : {tok, hidden} f64, wq : {hidden, kv, hd} f64, wk : {hidden, kv, hd} f64, wv : {hidden, kv, hd} f64, mask : {tok, t} f64):
  p = softmax(x *[hidden] wq *[hd] rename(x *[hidden] wk, tok -> t) + mask, over=t)
  return p *[t] rename(x *[hidden] wv, tok -> t)
";

/// All tokens at once, without a table, give the same as 3 of them and then one after the other. The program of a step is compiled once for both.
/// The program returns one value, so the tables are written by another one.
#[test_case("one", ONE, ""; "one device")]
#[test_case("two", TWO_CHIPS, "  chip: kv\n"; "two devices")]
#[test_case("four", FOUR, "  chip: kv\n"; "four devices")]
fn one_token_after_the_other(name: &str, topology: &str, lines: &str) {
    let [whole, step, kept] = ["whole", "step", "kept"].map(|f| {
        let dir = parts_of(&format!("cache-{name}-{f}"), CACHE, f, topology, lines);
        build(&dir);
        dir
    });
    let (x, [wq, wk, wv]) = (cells(0, &[7, 4]), [1, 2, 3].map(|seed| cells(seed, &[4, 7, 2])));
    let folder = |dir: &Path, name: &str, all: &[(&str, &[usize], &[f64])]| {
        let to = dir.join(name);
        std::fs::create_dir(&to).unwrap();
        for (value, shape, x) in all {
            let format = if *value == "slot" { Format::standard("i32") } else { Format::f64() };
            npy::write(&to.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), x.to_vec()), &format).unwrap();
        }
        to
    };
    let read = |to: PathBuf, value: &str, shape: &[usize]| npy::read(&to.join(format!("{value}.npy")), shape, &Format::f64()).unwrap().data().to_vec();
    let mask = |may: bool| if may { 0.0 } else { f64::NEG_INFINITY };
    let of_all: Vec<f64> = (0..49).map(|k| mask(k % 7 <= k / 7 && k % 7 + 4 > k / 7)).collect();
    let weights: [(&str, &[usize], &[f64]); 3] = [("wq", &[4, 7, 2], &wq), ("wk", &[4, 7, 2], &wk), ("wv", &[4, 7, 2], &wv)];
    let from = folder(&whole, "in", &[&weights[..], &[("x", &[7, 4], &x), ("mask", &[7, 7], &of_all)]].concat());
    let want = read(runs(&whole, &from, ""), "whole", &[7, 7, 2]);

    // what was in the table before must not matter
    let mut tables = [vec![100.0; 56], vec![-50.0; 56]];
    for tokens in [0..3, 3..4, 4..5, 5..6, 6..7] {
        let (n, last, round) = (tokens.len(), tokens.end - 1, tokens.start.to_string());
        let x = &x[tokens.start * 4..tokens.end * 4];
        let slot: Vec<f64> = tokens.clone().map(|t| (t % 4) as f64).collect();
        // the token in a place is the last one that belongs there
        let of_step: Vec<f64> = tokens.clone().flat_map(|t| (0..4).map(move |c| mask((0..=t).any(|p| p % 4 == c && p + 4 > last)))).collect();
        let [kc, vc] = &tables;
        let given: [(&str, &[usize], &[f64]); 5] = [("x", &[n, 4], x), ("kc", &[4, 7, 2], kc), ("vc", &[4, 7, 2], vc), ("slot", &[n], &slot), ("mask", &[n, 4], &of_step)];
        let from = folder(&step, &format!("in{round}"), &[&weights[..], &given[..]].concat());
        let y = read(runs(&step, &from, &round), "step", &[n, 7, 2]);
        assert!(y.iter().zip(&want[tokens.start * 14..tokens.end * 14]).all(|(a, b)| (a - b).abs() < 1e-12), "{tokens:?}: {y:?}\n{want:?}");
        for (k, (table, w)) in tables.iter_mut().zip([&wk, &wv]).enumerate() {
            let round = format!("{round}-{k}");
            let from = folder(&kept, &format!("in{round}"), &[("x", &[n, 4], x), ("w", &[4, 7, 2], w), ("cache", &[4, 7, 2], table), ("slot", &[n], &slot)]);
            *table = read(runs(&kept, &from, &round), "kept", &[4, 7, 2]);
        }
    }
    // tokens 4, 5, 6 and 3: K and V in wrong places, but in the same ones, would not show in the results
    for (table, w) in tables.iter().zip([&wk, &wv]) {
        let all = product(&x, w, 14);
        let want: Vec<f64> = [4, 5, 6, 3].iter().flat_map(|t| all[t * 14..t * 14 + 14].to_vec()).collect();
        assert!(table.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12), "{table:?}\n{want:?}");
    }
}

/// Three sentences have a table each, and numbers of their own for it. The same number in two sentences is no mistake.
#[test_case("whole", ONE, ""; "one device")]
#[test_case("b", TWO_CHIPS, "  chip: b\n"; "sentences in parts")]
#[test_case("ctx", TWO_CHIPS, "  chip: ctx\n"; "rows in parts")]
#[test_case("both", NODES, "  node: b\n  chip: ctx\n"; "both in parts")]
fn a_table_for_each_sentence(name: &str, topology: &str, lines: &str) {
    const MODEL: &str = "dim b:3, ctx:5, tok: ..4, h:2

written(c : {ctx, b, h} f64, slot : {b, tok} i32, k : {b, tok, h} f64):
  return c[ctx=slot <- k]

read(c : {ctx, b, h} f64, slot : {b, tok} i32):
  return c[ctx=slot]
";
    let dirs = ["written", "read"].map(|f| {
        let dir = parts_of(&format!("sentences-{name}-{f}"), MODEL, f, topology, lines);
        build(&dir);
        dir
    });
    for (n, slots) in [(1, vec![4, 0, 4]), (2, vec![4, 1, 1, 4, 0, 3])] {
        let round = n.to_string();
        let given: [(&str, &[usize]); 2] = [("c", &[5, 3, 2]), ("k", &[3, n, 2])];
        let (c, k) = (cells(0, given[0].1), cells(1, given[1].1));
        let (mut written, mut read) = (c.clone(), vec![]);
        for (at, slot) in slots.iter().enumerate() {
            let cell = (slot * 3 + at / n) * 2;
            written[cell..cell + 2].copy_from_slice(&k[at * 2..at * 2 + 2]);
            read.extend_from_slice(&c[cell..cell + 2]);
        }
        for ((dir, f), (given, shape, want)) in dirs.iter().zip(["written", "read"]).zip([(&given[..], [5, 3, 2], written), (&given[..1], [3, n, 2], read)]) {
            let from = inputs(dir, &format!("in{n}"), given);
            let ids = Tensor::new(vec![3, n], slots.iter().map(|x| *x as f64).collect());
            npy::write(&from.join("slot.npy"), &ids, &Format::standard("i32")).unwrap();
            let to = runs(dir, &from, &round);
            assert_eq!(npy::read(&to.join(format!("{f}.npy")), &shape, &Format::f64()).unwrap().data(), want, "{f} {n}");
        }
    }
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
        build(&dir);
        for n in [1, 5, 8, 10] {
            let all: [(&str, &[usize]); 3] = [("x", &[n, 4]), ("w", &[4, 3]), ("y", &[n, 2])];
            let to = runs(&dir, &inputs(&dir, &format!("in{n}"), &all), &n.to_string());
            let (shape, want) = expected(model, n);
            let made = npy::read(&to.join("f.npy"), &shape, &Format::f64()).unwrap();
            assert!(made.data().iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12), "{kind}, {n}: {made:?}\n{want:?}");
        }
    }
}

/// Layers over an axis with a bound. In a layer `t` is a second name for it.
const LAYERS: &str = "dim tok: ..8, h:4

g(x : {tok, h}, w : {h, k:4}, v : {k, h}):
  a = silu(x *[h] w) *[k] v
  p = softmax(a *[h] rename(x, tok -> t), over=t)
  return x + p *[t] rename(a, tok -> t)

f(x : {tok, h}, w : {layer:3, h, k:4}, v : {layer, k, h}, o : {h, n:2}):
  y = repeat g over layer (x ; w, v)
  return y *[h] o
";

/// Here `tok` can be divided.
const ROWS: &str = "dim tok: ..8, h:4

g(x : {tok, h}, w : {h, k:4}, v : {k, h}):
  return x + silu(x *[h] w) *[k] v

f(x : {tok, h}, w : {layer:3, h, k:4}, v : {layer, k, h}, o : {h, n:2}):
  y = repeat g over layer (x ; w, v)
  return y *[h] o
";

/// A loop is compiled once for all sizes too, and gives the same bits as layers one by one.
#[test_case("whole", LAYERS, ONE, "", "@l : {tok:..8, h:4} f32 ^"; "one device")]
#[test_case("k", LAYERS, FOUR, "  chip: k\n", "nvswitch:ar1@l: all_reduce"; "another axis is divided")]
#[test_case("pipeline", LAYERS, NODES, "  node: layer\n  chip: k\n", "ib:sd1"; "a loop for each node")]
#[test_case("tok", ROWS, FOUR, "  chip: tok\n", "@l : {tok:..8▹×4/chip, h:4} f32"; "divided")]
#[test_case("gather", LAYERS, FOUR, "  chip: tok\n", "nvswitch:ag1@l: all_gather"; "gathered in every layer")]
fn layers_in_a_loop(name: &str, model: &str, topology: &str, lines: &str, has: &str) {
    let dir = parts(&format!("loop-{name}"), model, topology, lines);
    let file = |name: &str| dir.join(name);
    for args in [&["compile", "--loops", "f.place.moonlet", "loop.system.moonlet"][..], &["split", "loop.system.moonlet", "loop-parts"]] {
        let (options, files) = args.split_at(args.len() - 2);
        let (code, _, err) = moonlet(&[options, &[s(&file(files[0])), "-o", s(&file(files[1]))]].concat());
        assert!(code == 0 && (err.is_empty() || err.contains(": note: ")), "{err}");
    }
    let text = std::fs::read_to_string(file("loop.system.moonlet")).unwrap();
    assert!(text.contains(": loop l:") && text.contains(has), "{text}");
    for n in [1, 5, 8] {
        let from = file(&format!("in{n}"));
        std::fs::create_dir(&from).unwrap();
        let of_layers = (0..3).flat_map(|l| [(format!("w@{l}"), [4, 4]), (format!("v@{l}"), [4, 4])]);
        for (k, (value, shape)) in of_layers.chain([("x".to_string(), [n, 4]), ("o".to_string(), [4, 2])]).enumerate() {
            npy::write(&from.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), cells(k, &shape)), &Format::standard("f32")).unwrap();
        }
        let [one_by_one, looped] = ["parts", "loop-parts"].map(|parts| {
            let to = file(&format!("{parts}-out{n}"));
            let (code, _, err) = moonlet(&["run", s(&file(parts)), "--inputs", s(&from), "--results", s(&to)]);
            assert_eq!((code, err.as_str()), (0, ""), "{parts}, {n}");
            npy::read(&to.join("f.npy"), &[n, 2], &Format::standard("f32")).unwrap()
        });
        let cells = looped.data();
        assert!(looped == one_by_one && cells.iter().all(|x| x.is_finite()) && cells.iter().any(|x| *x != 0.0), "{n}: {looped:?}");
    }
}

/// Every result is rounded to its element type, also in the padded pieces, so all bits are the same.
#[test_case("whole", ONE, ""; "one device")]
#[test_case("tok", FOUR, "  chip: tok\n"; "divided")]
fn element_types(name: &str, topology: &str, lines: &str) {
    let dir = parts(&format!("types-{name}"), TYPES, topology, lines);
    build(&dir);
    let round = |dtype: &str, n: usize, x: Vec<f64>| Format::standard(dtype).round(Tensor::new(vec![n, 3], x)).unwrap().data().to_vec();
    for n in [1, 5, 8, 10] {
        let from = dir.join(format!("in{n}"));
        std::fs::create_dir(&from).unwrap();
        let (x, w, y) = (cells(0, &[n, 4]), cells(1, &[4, 3]), cells(2, &[n, 3]));
        for (value, shape, x, dtype) in [("x", [n, 4], &x, "bf16"), ("w", [4, 3], &w, "bf16"), ("y", [n, 3], &y, "f32")] {
            npy::write(&from.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), x.clone()), &Format::standard(dtype)).unwrap();
        }
        let to = runs(&dir, &from, &n.to_string());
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
    build(&dir);
    let (built, out) = (dir.join("built"), dir.join("out"));
    let run = ["run", s(&dir.join("parts")), "--inputs", s(&from), "--results", s(&out)].map(|a| a.to_string());
    let all: [Vec<String>; 2] = [run.to_vec(), [&run[..], &["--built".to_string(), s(&built).to_string()]].concat()];
    for args in all {
        let (code, _, err) = moonlet(&args.iter().map(|a| a.as_str()).collect::<Vec<_>>());
        assert!(code == 1 && err.contains(why) && err.lines().count() == 1 && !out.exists(), "{err}");
    }
    // an executable that is started alone finds it before it meets the others
    let alone = Command::new(built.join("p0")).args(["--device", "1", "--join", "127.0.0.1:1", "--inputs", s(&from), "--results", s(&out)]).output().unwrap();
    let err = String::from_utf8(alone.stderr).unwrap();
    assert!(alone.status.code() == Some(1) && err.starts_with("device 1: ") && err.contains(why) && !out.exists(), "{err}");
}

/// `lat` is divided, or nothing is.
#[test_case("chips", FOUR, "  chip: lat\n"; "over chips")]
#[test_case("whole", ONE, ""; "one device")]
fn two_axes(name: &str, topology: &str, lines: &str) {
    let dir = parts(&format!("two-{name}"), TWO, topology, lines);
    build(&dir);
    for (tok, lat) in [(1, 1), (10, 1), (1, 7), (4, 5), (3, 4), (10, 7)] {
        let from = dir.join(format!("in-{tok}-{lat}"));
        std::fs::create_dir(&from).unwrap();
        for (k, (value, shape)) in [("x", [tok, 4]), ("y", [lat, 4]), ("z", [lat, tok])].into_iter().enumerate() {
            npy::write(&from.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), cells(k, &shape)), &Format::standard("f32")).unwrap();
        }
        runs(&dir, &from, &format!("-{tok}-{lat}"));
    }
}

/// `tok` is divided, but two steps need all of it. What they read has no padding, and neither has the result.
#[test_case("rule", "  chip: tok\n"; "by the rule")]
#[test_case("line", "  x → chip: tok\n"; "divided again by a line")]
fn gathered_at_every_size(title: &str, lines: &str) {
    let dirs = [("divided", FOUR, lines), ("alone", ONE, "")].map(|(name, topology, lines)| parts(&format!("gather-{title}-{name}"), TWO, topology, lines));
    let text = std::fs::read_to_string(dirs[0].join("f.system.moonlet")).unwrap();
    assert_eq!(text.matches(": trim ").count(), 3, "{text}");
    dirs.iter().for_each(|d| build(d));
    for (tok, lat) in [(1, 1), (4, 5), (5, 4), (10, 7)] {
        let from = inputs(&dirs[0], &format!("in-{tok}-{lat}"), &[]);
        for (k, (value, shape)) in [("x", [tok, 4]), ("y", [lat, 4]), ("z", [lat, tok])].into_iter().enumerate() {
            npy::write(&from.join(format!("{value}.npy")), &Tensor::new(shape.to_vec(), cells(k, &shape)), &Format::standard("f32")).unwrap();
        }
        let [a, b] = dirs.each_ref().map(|d| npy::read(&runs(d, &from, &format!("-{tok}-{lat}")).join("f.npy"), &[lat, tok], &Format::standard("f32")).unwrap());
        assert!(a.data().iter().zip(b.data()).all(|(a, b)| (a - b).abs() < 1e-5) && a.data().iter().any(|x| *x != 0.0), "{tok}, {lat}: {a:?}\n{b:?}");
    }
}

/// The sender works out the piece of every receiver.
#[test]
fn a_piece_for_every_receiver() {
    let dir = folder("bounds-moved");
    split(&dir, MOVED);
    build(&dir);
    for n in 1..=10 {
        let from = dir.join(format!("in{n}"));
        std::fs::create_dir_all(from.join("prep")).unwrap();
        let x = Tensor::new(vec![n, 4], cells(0, &[n, 4]));
        npy::write(&from.join("prep/raw.npy"), &x, &Format::f64()).unwrap();
        let y = npy::read(&runs(&dir, &from, &n.to_string()).join("y.npy"), &[n.next_multiple_of(4), 4], &Format::f64()).unwrap();
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let want: Vec<f64> = x.data().iter().map(|v| silu(silu(*v))).collect();
        assert_eq!(y.data()[..4 * n], want, "{n}");
        assert!(y.data()[4 * n..].iter().all(|v| *v == 0.0), "{n}");
    }
}

/// Executables and the interpreter find the same sizes, so they meet. With other inputs they do not.
#[test]
fn executables_meet_interpreted_devices() {
    let dir = parts("meet", KEPT, FOUR, "  chip: tok\n");
    build(&dir);
    let from = [5, 6].map(|n| inputs(&dir, &format!("in{n}"), &[("x", &[n, 4]), ("w", &[4, 3])]));
    let device = |k: usize, at: &str, from: &Path, out: &Path| {
        let executable = k.is_multiple_of(2);
        let mut c = Command::new(if executable { dir.join("built/p0") } else { MOONLET.into() });
        c.args(if executable { vec![] } else { vec!["run".to_string(), s(&dir.join("parts")).to_string()] });
        c.args(["--device", &k.to_string(), "--join", at, "--timeout", "5", "--inputs", s(from), "--results", s(out)]);
        c.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
    };
    for (other, meets) in [(0, true), (1, false)] {
        let out = dir.join(format!("out{other}"));
        let mut host = device(0, "127.0.0.1:0", &from[0], &out);
        let mut line = String::new();
        BufReader::new(host.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let at = line.trim().strip_prefix("device 0 listens at ").unwrap();
        let others: Vec<_> = (1..4).map(|k| device(k, at, &from[if k == 3 { other } else { 0 }], &out)).collect();
        let all: Vec<_> = std::iter::once(host).chain(others).map(|c| c.wait_with_output().unwrap()).collect();
        let said: String = all.iter().map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).collect();
        assert_eq!(all.iter().all(|o| o.status.success()), meets, "{said}");
        assert_eq!(said.contains("runs a program of another system"), !meets, "{said}");
    }
}

/// Commands that need a number say so.
#[test]
fn not_yet() {
    let dir = parts("not-yet", KEPT, FOUR, "  chip: tok\n");
    let system = dir.join("f.system.moonlet");
    let all = [
        vec!["compare", s(&system), s(&system), "--random", "1"],
        vec!["time", s(&system), "--random", "1"],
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
