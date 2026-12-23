//! A model whose weights are `nvfp4`, compiled and run with one process per device, against the product that is computed here.

use moonlet::verify::verify_system;
use moonlet::{System, Topology};
use moonlet_compile::{Context, Failure, Ir, Pipeline};
use moonlet_device::LISTENS;
use moonlet_runtime::{npy, random, Codec, Format, Tensor};
use nvfp4::{instructions, Nvfp4};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use test_case::test_case;

const DEVICES: usize = 2;
const TOPOLOGY: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
/// The file with the weights has numbers of `nvfp4`.
const STORED: &str = "f(x : {tok:6, hidden:32} f32, w : {hidden, ffn:8} nvfp4(hidden)):\n  return x *[hidden] w\n";
/// The model rounds them.
const CONVERTED: &str = "f(x : {tok:6, hidden:32} f32, w : {hidden, ffn:8}):\n  return x *[hidden] convert(w, to=nvfp4(hidden))\n";

fn compile(model: &str, line: &str) -> Result<System, String> {
    let known = instructions();
    let model = moonlet_logical::File::parse(model).unwrap();
    let flat = moonlet_logical::flatten_with(&model, Default::default(), known.dtypes()).unwrap().0;
    let mut cx = Context::new(format!("place f on G:\n  {line}\n").parse().unwrap(), Topology::parse("g", TOPOLOGY).unwrap());
    cx.instructions = Arc::new(known);
    match Pipeline::standard().run(&cx, flat, None) {
        Ok(done) => match done.ir {
            Ir::System(s) => Ok(s),
            _ => panic!("not a system"),
        },
        Err(Failure::Problems { problems, .. }) => Err(problems.iter().map(|p| p.problem.message.clone()).collect()),
        Err(e) => panic!("{e}"),
    }
}

/// Kills what is still running if a test fails.
struct Devices(Vec<Child>);

impl Drop for Devices {
    fn drop(&mut self) {
        self.0.iter_mut().for_each(|c| drop((c.kill(), c.wait())));
    }
}

/// The whole result, as every device has it.
fn run(name: &str, s: &System, [x, w]: [&Tensor; 2]) -> Vec<Tensor> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let at = |file: &str| dir.join(file).to_str().unwrap().to_string();
    ["inputs", "parts"].iter().for_each(|d| std::fs::create_dir_all(dir.join(d)).unwrap());
    npy::write(&dir.join("inputs/x.npy"), x, &Format::f64()).unwrap();
    npy::write(&dir.join("inputs/w.npy"), w, &Format::f64()).unwrap();
    let files = moonlet_split::split_with(&s.to_string(), &instructions()).unwrap();
    files.iter().for_each(|(name, text)| std::fs::write(dir.join("parts").join(name), text).unwrap());
    let start = |device: usize, address: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_nvfp4"));
        c.args(["run", &at("parts"), "--inputs", &at("inputs"), "--results", &at("results"), "--device", &device.to_string(), "--join", address]);
        c.stdout(Stdio::piped()).spawn().unwrap()
    };
    let mut devices = Devices(vec![start(0, "127.0.0.1:0")]);
    let mut line = String::new();
    let mut said = BufReader::new(devices.0[0].stdout.take().unwrap());
    said.read_line(&mut line).unwrap();
    let address = line.trim_end().strip_prefix(LISTENS).unwrap_or_else(|| panic!("device 0 said {line:?}")).to_string();
    (1..DEVICES).for_each(|d| devices.0.push(start(d, &address)));
    for (d, c) in devices.0.iter_mut().enumerate() {
        assert!(c.wait().unwrap().success(), "{name}: device {d} failed");
    }
    (0..DEVICES).map(|d| npy::read(&dir.join(format!("results/f.device{d}.npy")), &[6, 8], &Format::standard("f32")).unwrap()).collect()
}

/// Cell by cell, not like the loops of the backend.
fn product(x: &Tensor, w: &Tensor, hidden: std::ops::Range<usize>) -> Tensor {
    let cell = |c: usize| hidden.clone().map(|k| x.data()[c / 8 * 32 + k] * w.data()[k * 8 + c % 8]).sum::<f64>();
    Tensor::new(vec![6, 8], (0..48).map(cell).collect())
}

fn f32s(x: Tensor) -> Tensor {
    Format::standard("f32").round(x).unwrap()
}

#[test_case("stored-ffn", STORED, "chip: ffn"; "stored weights, divided along the other axis")]
#[test_case("stored-hidden", STORED, "chip: hidden"; "stored weights, divided between blocks")]
#[test_case("converted-tok", CONVERTED, "chip: tok"; "converted weights, which every device has")]
fn the_product(name: &str, model: &str, line: &str) {
    let s = compile(model, line).unwrap();
    let text = s.to_string();
    assert!(text.contains("nvfp4(hidden)") && verify_system(&s).unwrap().violations.is_empty(), "{text}");
    assert_eq!(System::parse_with("f", &text, &instructions()).unwrap().to_string(), text);
    let (x, w) = (f32s(random(&[6, 32], 1)), f32s(random(&[32, 8], 2)));
    let rounded = Nvfp4.round(w.clone(), Some(0)).unwrap();
    assert!(!rounded.same_bits(&w));
    let want = if line == "chip: hidden" {
        let [mut a, b] = [0..16, 16..32].map(|half| f32s(product(&x, &rounded, half)));
        a.data_mut().iter_mut().zip(b.data()).for_each(|(a, b)| *a += b);
        a
    } else {
        product(&x, &rounded, 0..32)
    };
    let stored = if model == STORED { &rounded } else { &w };
    for (d, y) in run(name, &s, [&x, stored]).iter().enumerate() {
        assert!(y.same_bits(&f32s(want.clone())), "device {d}: {:?}, not {:?}\n{text}", y.data(), want.data());
    }
}

/// What would give each device other scales, or half of a block, is refused.
#[test_case(CONVERTED, "chip: ffn", "all cells of nvfp4(hidden) share a scale, but every device has only a piece"; "a piece is converted")]
#[test_case(&STORED.replace("32", "16"), "chip: hidden", "16 neighbouring cells of nvfp4 share a scale, but 2 pieces of hidden in w have 8 each"; "a block is cut")]
fn placements_that_do_not_fit(model: &str, line: &str, why: &str) {
    let e = compile(model, line).unwrap_err();
    assert!(e.contains(why), "{e}");
}

/// 32 · 8 cells: 16 blocks of 9 bytes, and the scale of the value. In `f32` they have 1024 bytes.
#[test]
fn the_bytes() {
    use moonlet::DType;
    assert_eq!(Nvfp4.bytes(32 * 8), 148);
}
