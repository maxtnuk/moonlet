//! A model whose weights are `nvfp4`, compiled and run with one process per device, against the product that is computed here.

use moonlet::verify::verify_system;
use moonlet::{System, Topology};
use moonlet_compile::{Context, Failure, Ir, Pipeline};
use moonlet_device::{write_folder, Folders, Parts, Planned, Start};
use moonlet_runtime::{npy, Codec, Format, Tensor};
use nvfp4::{backend, instructions, Nvfp4};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use test_case::test_case;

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

/// Runs a system with one process per device and returns the whole result, which is also in the folder `results`.
fn run(name: &str, text: &str, given: &[(&str, &Tensor)]) -> (Tensor, PathBuf) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let (inputs, parts, results) = (dir.join("inputs"), dir.join("parts"), dir.join("results"));
    std::fs::create_dir_all(&inputs).unwrap();
    given.iter().for_each(|(value, x)| npy::write(&inputs.join(format!("{value}.npy")), x, &Format::f64()).unwrap());
    let files = moonlet_split::split_with(text, &instructions()).unwrap();
    write_folder(&parts, &files).unwrap();
    let parts = parts.to_str().unwrap();
    let folders = Folders { inputs, results: results.clone(), record: None, limit: Duration::from_secs(30) };
    let all = Parts::read_with(parts, &files, &instructions()).unwrap();
    let start = |_: &Planned| Start::Program(env!("CARGO_BIN_EXE_nvfp4").into());
    let mut whole = all.run_all_with(parts, &folders, &backend(), start, |_| ()).unwrap_or_else(|e| panic!("{name}: {e}"));
    (whole.remove(0), results)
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
    let (x, w) = (f32s(Tensor::random(&[6, 32], 1)), f32s(Tensor::random(&[32, 8], 2)));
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
    let y = run(name, &text, &[("x", &x), ("w", stored)]).0;
    assert!(y.same_bits(&f32s(want.clone())), "{:?}, not {:?}\n{text}", y.data(), want.data());
}

/// The pieces are read, and the whole is written, with the codec of this type, which `moonlet` does not have.
#[test]
fn a_result_of_this_type() {
    let text = format!("topology\n  {}\n\nprogram\n  chip:ld1: load w ← ext → w : {{hidden:32, ffn:8}} nvfp4(hidden) ^\n  return w\n", TOPOLOGY.replace('\n', "\n  ").trim_end());
    let w = Nvfp4.round(f32s(Tensor::random(&[32, 8], 2)), Some(0)).unwrap();
    let (whole, results) = run("returned", &text, &[("w", &w)]);
    let ty = System::parse_with("f", &text, &instructions()).unwrap().program.instrs[0].instr.out.ty.clone();
    let written = npy::read(&results.join("w.npy"), &[32, 8], &Format::new(&ty, &Nvfp4)).unwrap();
    assert!(whole.same_bits(&w) && written.same_bits(&w));
}

/// What would give each device other scales, or half of a block, is refused.
#[test_case(CONVERTED, "chip: ffn", "all cells of nvfp4(hidden) share a scale, but every device has only a piece"; "a piece is converted")]
#[test_case(&STORED.replace("32", "16"), "chip: hidden", "16 neighbouring cells of nvfp4 share a scale, but 2 pieces of hidden in w have 8 each"; "a block is cut")]
fn placements_that_do_not_fit(model: &str, line: &str, why: &str) {
    let e = compile(model, line).unwrap_err();
    assert!(e.contains(why), "{e}");
}

/// The mistake of <https://github.com/vllm-project/vllm/issues/66211>: a weight is divided so finely that 16 cells with one scale are
/// on two devices, and the second one uses the scale of others.
#[test_case(include_str!("../systems/scales-cut.system.moonlet"), &["DT3"]; "8 cells on each of 4 devices")]
#[test_case(include_str!("../systems/scales-whole.system.moonlet"), &[]; "16 cells on each of 2 devices")]
fn a_system_that_divides_weights_with_scales(text: &str, rules: &[&str]) {
    let s = System::parse_with("t", text, &instructions()).unwrap();
    assert_eq!(verify_system(&s).unwrap().violations.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>(), rules);
}

/// 32 · 8 cells: 16 blocks of 9 bytes, and the scale of the value. In `f32` they have 1024 bytes.
#[test]
fn the_bytes() {
    use moonlet::DType;
    assert_eq!(Nvfp4.bytes(32 * 8), 148);
}
