//! A program that is started once and run for every token, with its caches in the memory of the GPU, next to the CPU backend.
//!
//! Without a GPU, or without the files that `kernels/build.py` makes, this says why and checks nothing. With `CUDA_DEVICE_REQUIRED` set
//! it fails then.

use cuda::Cuda;
use moonlet::Sizes;
use moonlet_device::{read_folder, write_folder, Parts, Start};
use moonlet_runtime::{Call, Inputs, Needed, Reason, Steps, Tensor, Transport};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

const SYSTEM: &str = "topology
  level chip device
  level node = chip × 1  nvswitch

program
  chip:ld1: load q ← ext → q : {tok:1, kv:2, hd:4} f32 ^
  chip:ld2: load k ← ext → k : {tok:1, kv:2, hd:4} f32 ^
  chip:ld3: load v ← ext → v : {tok:1, kv:2, hd:4} f32 ^
  chip:ld4: load kc ← ext → kc : {ctx:16, kv:2, hd:4} f32 ^
  chip:ld5: load vc ← ext → vc : {ctx:16, kv:2, hd:4} f32 ^
  chip:ld6: load slot ← ext → slot : {tok:1} i32 ^
  chip:e1: update kc[ctx, kv, hd], slot[tok], k[tok, kv, hd] axis=ctx → kc.new : {ctx:16, kv:2, hd:4} f32 ^  after(chip:ld4, chip:ld6, chip:ld2)
  chip:e2: update vc[ctx, kv, hd], slot[tok], v[tok, kv, hd] axis=ctx → vc.new : {ctx:16, kv:2, hd:4} f32 ^  after(chip:ld5, chip:ld6, chip:ld3)
  chip:m1: matmul q[tok, kv, hd], kc.new[ctx, kv, hd] contract=hd → s : {tok:1, kv:2, ctx:16} f32 ^  after(chip:ld1, chip:e1)
  chip:e3: softmax s[tok, kv, ctx] over=ctx → p : {tok:1, kv:2, ctx:16} f32 ^  after(chip:m1)
  chip:m2: matmul p[tok, kv, ctx], vc.new[ctx, kv, hd] contract=ctx → y : {tok:1, kv:2, hd:4} f32 ^  after(chip:e3, chip:e2)
  return y, kc.new, vc.new
";

struct Nobody;

impl Transport for Nobody {
    fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
        unreachable!()
    }
    fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
        unreachable!()
    }
    fn stop(&mut self, _: &str) {}
}

/// Random numbers that `f32` has.
fn random(shape: &[usize], seed: u64) -> Tensor {
    let x = Tensor::random(shape, seed);
    Tensor::new(shape.to_vec(), x.data().iter().map(|v| (v * 64.0).round() / 32.0).collect())
}

fn token(t: usize) -> BTreeMap<String, Tensor> {
    let mut all: BTreeMap<_, _> = ["q", "k", "v"].iter().zip(10 * t as u64..).map(|(name, seed)| (name.to_string(), random(&[1, 2, 4], seed))).collect();
    all.insert("slot".to_string(), Tensor::new(vec![1], vec![t as f64]));
    all
}

#[test]
fn caches_that_stay() {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/compiled");
    if let Err(e) = Cuda::new(&kernels, 1 << 30) {
        assert!(std::env::var_os("CUDA_DEVICE_REQUIRED").is_none(), "{e}");
        return eprintln!("nothing is checked: {e}");
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("caches-that-stay");
    let _ = std::fs::remove_dir_all(&dir);
    let dir = dir.to_str().unwrap();
    write_folder(dir, &moonlet_split::split(SYSTEM).unwrap()).unwrap();
    let read = || Parts::read(dir, &read_folder(dir).unwrap()).unwrap();

    let (parts, cpu, sizes) = (read(), moonlet_cpu::kernels(), Sizes::default());
    let (program, carry) = (&parts.devices[0].program, parts.carried());
    let first = || ["kc", "vc"].map(|c| (c.to_string(), random(&[16, 2, 4], 7)));
    let mut steps = Steps::new(program, 0, &cpu, &carry, &[]).unwrap();
    let program = Start::Program(env!("CARGO_BIN_EXE_cuda").into());
    let mut all = read().start(dir, &cpu, |_| program.clone(), first().into(), carry.clone(), Duration::from_secs(60)).unwrap();
    for t in 0..5 {
        let mut given = token(t);
        let found = all.run(&given).unwrap().remove(0);
        if t == 0 {
            given.extend(first());
        }
        let needed = Needed::of(&parts.devices[0].program, 0, &sizes).unwrap();
        let given: Vec<_> = needed.into_iter().filter_map(|n| given.remove(&n.input).map(|x| (n, x))).collect();
        let want = steps.run(&sizes, Inputs::Pieces(&given), &mut Nobody).unwrap().remove(0);
        let far = found.data().iter().zip(want.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(found.shape() == want.shape() && far < 1e-5, "token {t}: {far}");
    }
    for c in ["kc", "vc"] {
        assert!(all.read(c).unwrap().same_bits(&steps.read(c).unwrap()[0]), "{c}");
    }
}
