//! A compiled program that runs once for every token, and keeps its caches on the devices.

mod common;

use common::*;
use moonlet::sizes::Given;
use moonlet::{Sizes, Type};
use moonlet_cpu::Cpu;
use moonlet_runtime::{assemble, npy, Carry, Format, Steps, Tensor};
use moonlet_split::DeviceProgram;
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

const ALONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const DECODE: &str = include_str!("../../frontend/logical/examples/decode.logical.moonlet");
const KV: usize = 8;
const G: usize = 4;
const HD: usize = 4;
const CTX: usize = 16;
const TOKENS: usize = 5;

/// The programs of the devices, for up to five tokens in a run.
fn compiled(dir: &Path, topology: &str, lines: &str) -> Vec<DeviceProgram> {
    std::fs::write(dir.join("g.topo.moonlet"), topology).unwrap();
    std::fs::write(dir.join("m.logical.moonlet"), DECODE.replace("tok:2", "tok:..5").replace("hd},", "hd} f64,")).unwrap();
    std::fs::write(dir.join("p.place.moonlet"), format!("use m.logical.moonlet\nuse g.topo.moonlet\n\nplace attn on G:\n{lines}")).unwrap();
    let o = Command::new(MOONLET).args(["compile", s(&dir.join("p.place.moonlet"))]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    programs(&String::from_utf8(o.stdout).unwrap())
}

/// The inputs `q`, `k` and `v` of all tokens.
fn tokens() -> [Tensor; 3] {
    let mut random = Random(7);
    [&[TOKENS, KV, G, HD][..], &[TOKENS, KV, HD], &[TOKENS, KV, HD]].map(|shape| Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| random.number()).collect()))
}

/// A folder for a run of the tokens `first..first + n`. The caches are only there for the first run.
fn folder_of(dir: &Path, first: usize, n: usize) -> PathBuf {
    let folder = dir.join(format!("{first}-{n}"));
    std::fs::create_dir(&folder).unwrap();
    let write = |name: &str, x: &Tensor, format: &str| npy::write(&folder.join(format!("{name}.npy")), x, &Format::standard(format)).unwrap();
    for (name, x) in ["q", "k", "v"].iter().zip(tokens()) {
        let cells: Vec<_> = std::iter::once(first..first + n).chain(x.shape()[1..].iter().map(|n| 0..*n)).collect();
        write(name, &x.block(&cells), "f64");
    }
    write("slot", &Tensor::new(vec![n], (first..first + n).map(|t| t as f64).collect()), "i32");
    if first == 0 {
        ["kc", "vc"].iter().for_each(|c| write(c, &Tensor::full(vec![CTX, KV, HD], 0.0), "f64"));
    }
    folder
}

/// Runs so many tokens at a time. Returns `y` for all of them, and the caches at the end.
fn decode(dir: &Path, programs: &[DeviceProgram], runs: &[usize]) -> Result<[Tensor; 3], String> {
    let dir = dir.join(format!("{runs:?}"));
    std::fs::create_dir(&dir).unwrap();
    let folders: Vec<_> = runs.iter().scan(0, |first, n| { *first += n; Some((folder_of(&dir, *first - n, *n), *n)) }).collect();
    let carry = ["kc", "vc"].map(|c| Carry { input: c.to_string(), result: format!("{c}.new") });
    let done = on_threads(programs, |device, connect| {
        let mut steps = Steps::new(&programs[device], device, &Cpu, &carry, &[]).map_err(|e| e.to_string())?;
        let mut net = connect().unwrap();
        let ys: Vec<Tensor> = folders.iter().map(|(folder, n)| steps.run(&sizes(*n), folder, &mut net).unwrap().remove(0)).collect();
        Ok::<_, String>((ys, ["kc", "vc"].map(|c| steps.read(c).unwrap().unwrap())))
    });
    let done = done.into_iter().collect::<Result<Vec<_>, _>>()?;
    let whole = |p: &DeviceProgram, name: &str, piece: &dyn Fn(usize) -> Tensor| {
        let v = p.returns.iter().find(|v| v.to_string() == name).unwrap();
        assemble(&p.machine, p.type_of(v).unwrap(), &(0..done.len()).map(|d| (d, piece(d))).collect::<Vec<_>>()).unwrap()
    };
    let y: Vec<f64> = folders.iter().enumerate().flat_map(|(k, (_, n))| whole(&programs[0].with_sizes(&sizes(*n)).unwrap(), "y", &|d| done[d].0[k].clone()).data().to_vec()).collect();
    let cache = |c: usize, name: &str| whole(&programs[0], name, &|d| done[d].1[c].clone());
    Ok([Tensor::new(vec![TOKENS, KV, G, HD], y), cache(0, "kc.new"), cache(1, "vc.new")])
}

/// However the tokens are taken together, the values are the same.
#[test_case(ALONE, "  chip: kv\n"; "one device")]
#[test_case(NODES, "  node,chip: kv\n  node,chip: kc.new.kv, vc.new.kv\n"; "caches that are divided over four")]
#[test_case(NODES, "  node: g\n"; "caches that every device has")]
fn a_cache_that_stays_on_the_devices(topology: &str, lines: &str) {
    let dir = folder(&this_test());
    let programs = compiled(&dir, topology, lines);
    let [y, kc, vc] = decode(&dir, &programs, &[5]).unwrap();
    for runs in [&[1, 1, 1, 1, 1][..], &[3, 1, 1]] {
        let found = decode(&dir, &programs, runs).unwrap();
        assert!(found[1].same_bits(&kc) && found[2].same_bits(&vc), "{runs:?}");
        let far = found[0].data().iter().zip(y.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(far < 1e-14, "{runs:?}: {far}");
    }
    // the same without any code of the compiler
    let [q, k, v] = tokens();
    for (n, found) in y.data().iter().enumerate() {
        let (d, b, h, t) = (n % HD, n / HD % G, n / HD / G % KV, n / HD / G / KV);
        let key = |s: usize| (0..HD).map(|d| q.data()[((t * KV + h) * G + b) * HD + d] * k.data()[(s * KV + h) * HD + d]).sum::<f64>().exp();
        let want = (0..=t).map(|s| key(s) * v.data()[(s * KV + h) * HD + d]).sum::<f64>() / (0..=t).map(key).sum::<f64>();
        assert!((found - want).abs() < 1e-13, "{found} {want}");
    }
}

#[test]
fn a_cache_that_is_gathered_cannot_stay() {
    let dir = folder("steps-gathered");
    let programs = compiled(&dir, NODES, "  node,chip: kv\n");
    let said = decode(&dir, &programs, &[1]).unwrap_err();
    assert_eq!(said, "kc.new cannot be the next kc: it is {ctx:16, kv:8, hd:4} f64 ^, and kc is {ctx:16, kv:8/(node·chip), hd:4} f64. Divide both in the same way: a line of the placement such as chip: kc.new.<axis> keeps a result divided");
}

fn sizes(tok: usize) -> Sizes {
    let ty: Type = "{tok:..5} i32 ^".parse().unwrap();
    Sizes::of_inputs(&[Given { name: "slot".into(), ty: &ty, shape: vec![tok] }], &[]).unwrap()
}
