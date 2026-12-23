//! Whole runs with one process per device. The result is compared with the undivided product, which is written here a second
//! time, and with `all_reduce` followed by cutting.

use moonlet::verify::verify_system;
use moonlet::{ops, System};
use moonlet_device::{write_folder, Folders, Parts, Start};
use moonlet_runtime::{npy, Format, Tensor};
use moonlet_split::{DeviceProgram, Files};
use reduce_scatter::{backend, emitters, instructions};
use std::path::Path;
use std::time::Duration;

const CHIP: &str = include_str!("../systems/chip-4.system.moonlet");
const NODE_CHIP: &str = include_str!("../systems/node-chip.system.moonlet");

/// Small whole numbers, so that sums are exact in any order.
fn whole(shape: &[usize], seed: u64) -> Tensor {
    let x = Tensor::random(shape, seed);
    Tensor::new(shape.to_vec(), x.data().iter().map(|v| (v * 50.0).round() + 0.0).collect())
}

/// Cell by cell, not like the loops of the backend.
fn product(x: &Tensor, w: &Tensor) -> Tensor {
    let (rows, inner, cols) = (x.shape()[0], x.shape()[1], w.shape()[1]);
    let cell = |c: usize| (0..inner).map(|k| x.data()[c / cols * inner + k] * w.data()[k * cols + c % cols]).sum();
    Tensor::new(vec![rows, cols], (0..rows * cols).map(cell).collect())
}

/// Runs a system with one process per device and returns the whole result. `start` says what a device is; it gets the files of the
/// split system and a folder.
fn run(name: &str, text: &str, [x, w]: [&Tensor; 2], start: impl Fn(&Files, &Path) -> Start) -> Tensor {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let (inputs, parts) = (dir.join("inputs"), dir.join("parts"));
    std::fs::create_dir_all(&inputs).unwrap();
    npy::write(&inputs.join("x.npy"), x, &Format::f64()).unwrap();
    npy::write(&inputs.join("W.npy"), w, &Format::f64()).unwrap();
    let files = moonlet_split::split_with(text, &instructions()).unwrap();
    assert_eq!(moonlet_split::join_with(&files, &instructions()).unwrap(), text);
    write_folder(&parts, &files).unwrap();

    let (parts, start) = (parts.to_str().unwrap(), start(&files, &dir));
    let folders = Folders { inputs, results: dir.join("results"), record: None, limit: Duration::from_secs(30) };
    let all = Parts::read_with(parts, &files, &instructions()).unwrap();
    all.run_all_with(parts, &folders, &backend(), |_| start.clone(), |ids| assert_eq!(ids.len(), 4)).unwrap_or_else(|e| panic!("{name}: {e}")).remove(0)
}

fn interpreted(_: &Files, _: &Path) -> Start {
    Start::Program(env!("CARGO_BIN_EXE_reduce-scatter").into())
}

/// The same system with `all_reduce`, so that every device has the whole result.
fn all_reduce(text: &str) -> String {
    let (mut out, order) = (String::new(), if text.contains("chip × 4") { "[0 1 2 3]" } else { "[0 1]" });
    for l in text.lines() {
        let l = match l.split_once("reduce_scatter ") {
            None => l.to_string(),
            Some((head, rest)) => {
                let (args, ty) = rest.split_once(" → ").unwrap();
                let args: Vec<_> = args.split(' ').filter(|a| !a.starts_with("axis=")).collect();
                let (ty, after) = ty.split_once("  after").unwrap();
                let ty = ty.replace("tok:12/chip", "tok:12").replace("tok:12/node", "tok:12").replace("ffn:16/chip", "ffn:16");
                let mark = if ty.ends_with('}') { " ^" } else { "" };
                format!("{head}all_reduce {} order={order} → {ty}{mark}  after{after}", args.join(" "))
            }
        };
        out += &(l + "\n");
    }
    out
}

#[test]
fn four_processes_compute_the_undivided_product() {
    for (name, text) in [("chip-4", CHIP), ("node-chip", NODE_CHIP)] {
        for seed in [1, 2] {
            let (x, w) = (whole(&[12, 8], seed), whole(&[8, 16], seed + 10));
            let y = run(&format!("{name}-{seed}"), text, [&x, &w], interpreted);
            assert!(y.same_bits(&product(&x, &w)), "{name}, seed {seed}");
        }
    }
}

/// With numbers whose sum depends on the order: both add in the order of the group.
#[test]
fn the_same_as_all_reduce_and_cutting() {
    // two levels add in another order than one all_reduce, so there the numbers are whole
    for (name, text, x, w) in [("chip-4", CHIP, Tensor::random(&[12, 8], 3), Tensor::random(&[8, 16], 4)), ("node-chip", NODE_CHIP, whole(&[12, 8], 5), whole(&[8, 16], 6))] {
        let scattered = run(&format!("scattered-{name}"), text, [&x, &w], interpreted);
        let reduced = run(&format!("reduced-{name}"), &all_reduce(text), [&x, &w], interpreted);
        assert!(scattered.same_bits(&reduced), "{name}");
    }
}

/// Executables from generated source give the same bits as the interpreter.
#[test]
fn executables() {
    let (x, w) = (Tensor::random(&[12, 8], 7), Tensor::random(&[8, 16], 8));
    let built = |files: &Files, dir: &Path| {
        let out = dir.join("built");
        let sources = moonlet_codegen::sources_from(files, &emitters(), &instructions()).unwrap();
        std::fs::create_dir(&out).unwrap();
        moonlet_codegen::build(&sources, &moonlet_codegen::Library::find(None).unwrap(), &out).unwrap();
        Start::Built(out)
    };
    for (name, text) in [("chip-4", CHIP), ("node-chip", NODE_CHIP)] {
        let a = run(&format!("built-{name}"), text, [&x, &w], built);
        let b = run(&format!("interpreted-{name}"), text, [&x, &w], interpreted);
        assert!(a.same_bits(&b), "{name}");
    }
}

/// The verifier knows what the result must be.
#[test]
fn mistakes_are_found() {
    let found = |text: &str| {
        let s = System::parse_with("t", text, &instructions()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(s.to_string(), text);
        verify_system(&s).unwrap().violations.iter().map(|v| v.rule.to_string()).collect::<Vec<_>>()
    };
    let wrong = |from: &str, to: &str| {
        assert!(CHIP.contains(from));
        found(&CHIP.replace(from, to))
    };
    assert_eq!((found(CHIP), found(NODE_CHIP)), (vec![], vec![]));
    assert_eq!(wrong("→ y : {tok:12/chip, ffn:16} f64", "→ y : {tok:12, ffn:16} f64 ^"), ["OP2"]);
    assert_eq!(wrong("→ y : {tok:12/chip, ffn:16} f64", "→ y : {tok:12, ffn:16/chip} f64"), ["OP2"]);
    assert_eq!(wrong("axis=tok", "axis=layer"), ["OP2"]);
    assert_eq!(wrong("nvswitch:rs1", "chip:rs1"), ["L5"]);
    // the outer level first
    let outer = NODE_CHIP.replace("nvswitch:rs1: reduce_scatter y.p group=chip axis=ffn op=sum → y.c : {tok:12, ffn:16/chip} f64 +node", "ib:rs1: reduce_scatter y.p group=node axis=ffn op=sum → y.c : {tok:12, ffn:16/node} f64 +chip");
    assert!(found(&outer).contains(&"L8".to_string()), "{:?}", found(&outer));
}

/// Without the exchange the program is refused before any device starts, and the message says how to add it.
#[test]
fn other_backends_refuse_before_the_run() {
    let files = moonlet_split::split_with(CHIP, &instructions()).unwrap();
    let p = DeviceProgram::parse_with("p0.prog", &files["p0.prog"], &instructions()).unwrap();
    let missing = moonlet_runtime::Unsupported::of(&p, 0, &moonlet_cpu::Cpu);
    assert!(missing.len() == 1 && missing[0].to_string().starts_with("nvswitch:rs1: reduce_scatter: the runtime has no such communication") && missing[0].to_string().contains("add_exchange"), "{missing:?}");
    assert!(moonlet_runtime::Unsupported::of(&p, 0, &backend()).is_empty());
    // nothing here needs the default table
    assert!(ops::find("reduce_scatter").is_none());
    assert!(System::parse("t", CHIP).unwrap_err().to_string().contains("unknown instruction 'reduce_scatter'"));
}

/// Bytes and groups are counted from the same answers.
#[test]
fn costs_are_counted() {
    let facts = moonlet_cost::facts(&System::parse_with("t", NODE_CHIP, &instructions()).unwrap()).unwrap();
    let of = |at: &str| match &facts.iter().find(|f| f.at == at).unwrap().work {
        moonlet_cost::Work::Comm(c) => (c.kind, c.bytes_in, c.bytes_out, c.group_size, c.groups),
        other => panic!("{other:?}"),
    };
    assert_eq!(of("nvswitch:rs1"), ("reduce_scatter", 12 * 16 * 8, 12 * 8 * 8, 2, 2));
    assert_eq!(of("ib:rs2"), ("reduce_scatter", 12 * 8 * 8, 6 * 8 * 8, 2, 2));
}
