//! The definitions of `sort` and `top_k` against what is computed, and whole runs with one process per device against the
//! undivided computation. The latter is written here a second time, in another way.

use moonlet::Op;
use moonlet_runtime::{check_rules, npy, Format, Kernels, Tensor};
use sort_top_k::{backend, emitters, SORT, TOP_K};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// `moonlet` of the workspace around this example.
fn moonlet(args: &[&str]) -> String {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    let out = Command::new(env!("CARGO")).args(["run", "--quiet", "--manifest-path", manifest, "--bin", "moonlet", "--"]).args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "moonlet {args:?}: {text}");
    text
}

fn system(name: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("systems/{name}.system.moonlet"))).unwrap()
}

/// How many cells of the line are smaller, or equal and before cell `i`: its place in ascending order.
fn place(line: &[f64], i: usize) -> usize {
    (0..line.len()).filter(|&j| line[j] < line[i] || line[j] == line[i] && j < i).count()
}

fn sorted(x: &Tensor) -> Tensor {
    let n = x.shape()[1];
    let mut y = Tensor::full(x.shape().to_vec(), f64::NAN);
    for (row, line) in x.data().chunks(n).enumerate() {
        (0..n).for_each(|i| y.data_mut()[row * n + place(line, i)] = line[i]);
    }
    y
}

fn largest(x: &Tensor, k: usize) -> [Tensor; 2] {
    let (rows, n) = (x.shape()[0], x.shape()[1]);
    let [mut v, mut at] = [(); 2].map(|_| Tensor::full(vec![rows, k], f64::NAN));
    for (row, line) in x.data().chunks(n).enumerate() {
        for i in 0..n {
            let before = (0..n).filter(|&j| line[j] > line[i] || line[j] == line[i] && j < i).count();
            if before < k {
                v.data_mut()[row * k + before] = line[i];
                at.data_mut()[row * k + before] = i as f64;
            }
        }
    }
    [v, at]
}

/// On four processes, compared with `want`. With `build`, the devices are the executables made from generated source.
fn run(name: &str, text: &str, x: &Tensor, returns: &str, want: &Tensor, build: bool) -> String {
    run_with(name, text, &[("x", x)], returns, want, build)
}

fn run_with(name: &str, text: &str, given: &[(&str, &Tensor)], returns: &str, want: &Tensor, build: bool) -> String {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    let at = |file: &str| dir.join(file).to_str().unwrap().to_string();
    std::fs::write(at("system.moonlet"), text).unwrap();
    for (input, x) in given {
        npy::write(&dir.join(format!("inputs/{input}.npy")), x, &Format::f64()).unwrap();
    }
    moonlet(&["check", &at("system.moonlet")]);
    moonlet(&["split", &at("system.moonlet"), "-o", &at("parts")]);
    let device = format!("chip={}", env!("CARGO_BIN_EXE_sort-top-k"));
    let (parts, inputs, results) = (at("parts"), at("inputs"), at("results"));
    let mut args = vec!["run", &parts, "--inputs", &inputs, "--results", &results];
    let built = at("built");
    if build {
        executables(&dir.join("parts"), &dir.join("built"));
        args.extend(["--built", &built]);
    } else {
        args.extend(["--device-program", &device]);
    }
    let said = moonlet(&args);
    assert!(said.starts_with("4 devices, one process each"), "{said}");
    let y = npy::read(&dir.join(format!("results/{returns}.npy")), want.shape(), &Format::f64()).unwrap();
    assert!(y.same_bits(want), "{name}: {y:?}\ninstead of {want:?}");
    said
}

fn executables(parts: &Path, out: &PathBuf) {
    let files = moonlet_device::read_folder(parts.to_str().unwrap()).unwrap();
    let sources = moonlet_codegen::Sources::with(&files, &emitters()).unwrap();
    let library = moonlet_codegen::Library::find(None).unwrap();
    std::fs::create_dir(out).unwrap();
    sources.build(&library, out).unwrap();
}

/// Few different values, so that many are equal.
fn coarse(shape: &[usize], seed: u64) -> Tensor {
    let x = Tensor::random(shape, seed);
    Tensor::new(shape.to_vec(), x.data().iter().map(|v| (v * 3.0).round() + 0.0).collect())
}

/// For `top-k-split-…`: the axis that is split, and the shape of x.
const INPUTS: [(&str, [usize; 2]); 2] = [("tok", [8, 6]), ("expert", [5, 8])];

#[test]
fn sort_on_four_processes() {
    for (name, shape) in [("sort-split-tok", [8, 6]), ("sort-split-hidden", [5, 8])] {
        for (seed, x) in [(1, Tensor::random(&shape, 1)), (2, coarse(&shape, 2))] {
            run(&format!("{name}-{seed}"), &system(name), &x, "y", &sorted(&x), false);
        }
    }
}

/// Both kinds of NaN, wherever they stand before. No other test may build this system: in a target folder that they share, with the sources
/// inside of it, cargo takes the older executable for this one.
#[test]
fn nan_comes_last() {
    let (inf, nan) = (f64::INFINITY, f64::NAN.copysign(1.0));
    let row = [-inf, -2.0, -0.0, 0.0, 3.0, inf, -nan, nan];
    let x = Tensor::new(vec![5, 8], (0..5).flat_map(|r| (0..8).map(move |i| row[(i * 5 + r) % 8])).collect());
    let want = Tensor::new(vec![5, 8], row.repeat(5));
    for build in [false, true] {
        run(&format!("nan-{build}"), &system("sort-split-hidden"), &x, "y", &want, build);
    }
}

/// The device is made from the kernels of the CPU backend, so ordinary memory stands for every other. That is said once, not by all four.
#[test]
fn sort_in_another_memory() {
    let text = system("sort-split-tok");
    let edits = [
        ("bw=900\n", "bw=900\n  memory dram of chip  dram size=1GiB\n  memory l1 of chip  scratchpad size=1KiB  from dram bw=64\n"),
        ("  chip:s1: sort x[", "  chip:cp1: copy x[tok/chip, hidden] → x.l1 : {tok:8/chip, hidden:6} f64 in l1  after(chip:ld1)\n  chip:s1: sort x.l1["),
        ("y.s : {tok:8/chip, hidden:6} f64  after(chip:ld1)\n", "s.l1 : {tok:8/chip, hidden:6} f64 in l1  after(chip:cp1)\n  chip:cp2: copy s.l1[tok/chip, hidden] → y.s : {tok:8/chip, hidden:6} f64  after(chip:s1)\n"),
        ("^  after(chip:s1)", "^  after(chip:cp2)"),
    ];
    let text = edits.iter().fold(text, |t, (old, new)| {
        assert_eq!(t.matches(old).count(), 1, "{old}");
        t.replace(old, new)
    });
    let x = coarse(&[8, 6], 5);
    let said = run("other-memory", &text, &x, "y", &sorted(&x), false);
    assert_eq!(said.matches("note: ordinary memory stands for l1: ").count(), 1, "{said}");
}

#[test]
fn top_k_on_four_processes() {
    for ((axis, shape), k) in INPUTS.into_iter().zip([2, 3]) {
        for (seed, x) in [(1, Tensor::random(&shape, 1)), (2, coarse(&shape, 2))] {
            let [v, i] = largest(&x, k);
            let text = system(&format!("top-k-split-{axis}"));
            run(&format!("top-k-{axis}-v-{seed}"), &text, &x, "v", &v, false);
            run(&format!("top-k-{axis}-i-{seed}"), &text.replace("return v", "return i"), &x, "i", &i, false);
        }
    }
}

/// From the model, whose `op` lines are all that the compiler knows of the two.
#[test]
fn a_model_on_four_processes() {
    let plan = Path::new(env!("CARGO_TARGET_TMPDIR")).join("strongest.system.moonlet");
    let _ = std::fs::remove_file(&plan);
    moonlet(&["compile", concat!(env!("CARGO_MANIFEST_DIR"), "/models"), "-o", plan.to_str().unwrap()]);
    let text = std::fs::read_to_string(plan).unwrap();
    assert!(text.contains(&format!("\nop {SORT}\nop {TOP_K}\n")), "{text}");
    let (x, weight) = (coarse(&[8, 6], 5), Tensor::random(&[6], 6));
    let [mut v, i] = largest(&x, 2);
    v.data_mut().iter_mut().zip(i.data()).for_each(|(v, i)| *v *= weight.data()[*i as usize]);
    for build in [false, true] {
        run_with(&format!("strongest-{build}"), &text, &[("x", &x), ("weight", &weight)], "strongest", &sorted(&v), build);
    }
}

#[test]
fn executables_on_four_processes() {
    let x = coarse(&[8, 6], 3);
    run("built-sort", &system("sort-split-tok"), &x, "y", &sorted(&x), true);
    run("built-top-k", &system("top-k-split-tok").replace("return v", "return i"), &x, "i", &largest(&x, 2)[1], true);
}

/// The indices are `i32`, also those of values that `bf16` can hold.
#[test]
fn indices_have_a_type_of_their_own() {
    let (x, text) = (coarse(&[8, 6], 4), system("top-k-split-tok").replace("return v", "return i"));
    assert!(text.contains("f64") && text.contains("i32"));
    for build in [false, true] {
        run(&format!("bf16-top-k-{build}"), &text.replace(" f64", " bf16"), &x, "i", &largest(&x, 2)[1], build);
    }
}

/// Of 5 rows padded to 8 the last 3 are 0, also the indices, which would be 0 and 1.
#[test]
fn padded_rows_stay_0() {
    let text = system("top-k-split-tok");
    let (top, _) = text.split_once("\nprogram\n").unwrap();
    let text = format!(
        "{top}
program
  chip:ld1: load x ← ext → x : {{tok:5, hidden:6}} f64 ^
  chip:pd1: pad x axis=tok 5→8 → x.pd : {{tok:5▹8/chip, hidden:6}} f64  after(chip:ld1)
  chip:t1: top_k x.pd[tok/chip, hidden] over=hidden k=best:2 → v : {{tok:5▹8/chip, best:2}} f64, i.s : {{tok:5▹8/chip, best:2}} i32  after(chip:pd1)
  nvswitch:ag1: all_gather i.s group=chip axis=tok order=[0 1 2 3] → i : {{tok:5▹8, best:2}} i32 ^  after(chip:t1)
  return i
"
    );
    let x = coarse(&[5, 6], 3);
    let mut want = Tensor::full(vec![8, 2], 0.0);
    want.put(&[0, 0], &largest(&x, 2)[1]);
    run("padded-top-k", &text, &x, "i", &want, false);
    run("padded-top-k-built", &text, &x, "i", &want, true);
    // whatever the result of the instruction is called
    run("padded-top-k-built-y", &text.replace("i.s", "y"), &x, "i", &want, true);
}

/// What the devices compute alone, put together as the definition says, is the undivided result.
#[test]
fn the_rules_are_right() {
    // only a program that reads lines without a file has to register them
    for def in [sort_top_k::SORT, sort_top_k::TOP_K] {
        moonlet::ops::register(def.parse::<moonlet::OpDef>().unwrap()).unwrap();
    }
    for op in ["sort x[tok, hidden, z] over=hidden", "top_k x[tok, hidden, z] over=hidden k=best:2"] {
        let op: Op = op.parse().unwrap();
        let tried = check_rules(&op, &[("{tok:4, hidden:6, z:2} f64".parse().unwrap(), Tensor::random(&[4, 6, 2], 5))], &backend()).unwrap();
        let split: Vec<_> = tried.iter().filter(|t| t.refused.is_none()).map(|t| (t.axis.as_str(), t.devices)).collect();
        // with padding, the size is not a multiple of the number of devices
        assert_eq!(split, [("tok", 2), ("tok", 3), ("tok", 4), ("tok", 5), ("z", 2), ("z", 3)]);
        assert!(tried.iter().all(|t| (t.axis.as_str() == "hidden") == t.refused.is_some()));
    }
}

/// A sort whose definition says that every piece of the sorted axis can be sorted alone.
#[test]
fn a_wrong_rule_is_found() {
    let wrong: moonlet::OpDef = "piecewise_sort x{*, over} → {*, over} keep over".parse().unwrap();
    moonlet::ops::register(wrong.clone()).unwrap();
    let mut backend = Kernels::new("test");
    backend.add_fn(wrong, |_, x| Ok(vec![sort_top_k::sort(x[0], 1)])).unwrap();
    let op: Op = "piecewise_sort x[tok, hidden] over=hidden".parse().unwrap();
    let e = check_rules(&op, &[("{tok:4, hidden:6} f64".parse().unwrap(), Tensor::random(&[4, 6], 5))], &backend).unwrap_err().to_string();
    assert!(e.starts_with("hidden split over 2 devices"), "{e}");
}

/// The standard backend does not know the instructions, and says so before any device starts.
#[test]
fn other_backends_refuse_before_the_run() {
    let files = moonlet_split::split(&system("top-k-split-tok")).unwrap();
    let program = moonlet_split::DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
    let missing = moonlet_runtime::Unsupported::of(&program, 0, &moonlet_cpu::Cpu);
    assert!(missing.len() == 1 && missing[0].to_string().contains("chip:t1: top_k"), "{missing:?}");
    let e = moonlet_codegen::Sources::of(&files).unwrap_err().to_string();
    assert!(e.contains("chip:t1: top_k") && e.contains("not implemented"), "{e}");
    assert!(moonlet_runtime::Unsupported::of(&program, 0, &backend()).is_empty());
}

/// With its exit code and the files that it wrote to `out`, which is removed. Without the numbers of the processes.
fn said(command: &mut Command, out: &Path) -> (Option<i32>, String, String, BTreeMap<String, Vec<u8>>) {
    let done = command.output().unwrap();
    let [text, errors] = [done.stdout, done.stderr].map(|x| String::from_utf8(x).unwrap());
    let line = |l: &str| l.split_once("one process each: ").map_or(l.to_string(), |(head, ids)| format!("{head}{} numbers", ids.split(' ').count())) + "\n";
    let file = |f: std::io::Result<std::fs::DirEntry>| f.map(|f| (f.file_name().into_string().unwrap(), std::fs::read(f.path()).unwrap())).unwrap();
    let files = std::fs::read_dir(out).map_or(BTreeMap::new(), |all| all.map(file).collect());
    let _ = std::fs::remove_dir_all(out);
    (done.status.code(), text.lines().map(line).collect(), errors, files)
}

/// Without `--device`, the device program runs all devices as `moonlet run` does with it.
#[test]
fn it_runs_all_devices_as_moonlet_does() {
    const ME: &str = env!("CARGO_BIN_EXE_sort-top-k");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("all-devices");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    std::fs::create_dir(dir.join("empty")).unwrap();
    npy::write(&dir.join("inputs/x.npy"), &Tensor::random(&[5, 8], 1), &Format::f64()).unwrap();
    std::fs::write(dir.join("s.system.moonlet"), system("sort-split-hidden")).unwrap();
    let at = |file: &str| dir.join(file).to_str().unwrap().to_string();
    moonlet(&["split", &at("s.system.moonlet"), "-o", &at("parts")]);
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    let both = |inputs: &str, out: &str| {
        let args = ["run", &at("parts"), "--inputs", &at(inputs), "--results", &at(out)].map(str::to_string);
        let mut command = Command::new(env!("CARGO"));
        command.args(["run", "--quiet", "--manifest-path", manifest, "--bin", "moonlet", "--"]).args(&args).args(["--device-program", &format!("chip={ME}")]);
        // what is there before the run stays
        let gone = dir.join(if out == "empty" { "nothing" } else { out });
        [said(&mut command, &gone), said(Command::new(ME).args(&args), &gone)]
    };
    let [theirs, mine] = both("inputs", "out");
    assert_eq!(mine, theirs);
    assert!(mine.0 == Some(0) && mine.1.starts_with("4 devices, 4 numbers\ny : {tok:5, hidden:8} f64 ^ → ") && mine.3.len() == 5, "{}", mine.1);
    let [theirs, mine] = both("inputs", "empty");
    assert_eq!(mine, theirs);
    assert!(mine.0 == Some(2) && mine.2.ends_with("empty already exists, not written\n") && dir.join("empty").exists(), "{mine:?}");

    // this program knows what it can do, so nothing starts if something is missing; moonlet has to leave that to the devices
    let [theirs, mine] = both("nowhere", "out");
    assert!(mine.0 == Some(1) && mine.1.is_empty() && mine.2.contains("nowhere/x.npy") && !mine.2.contains("the run failed"), "{mine:?}");
    assert!(theirs.0 == Some(1) && theirs.2.contains("the run failed") && mine.3.is_empty() && theirs.3.is_empty(), "{theirs:?}");

    // these belong to one device, or to moonlet
    for more in [&["--join", "127.0.0.1:0"][..], &["--device-program", "chip=x"]] {
        let wrong = said(Command::new(ME).args(["run", "parts", "--inputs", "inputs", "--results", "out"]).args(more), &dir.join("out"));
        assert!(wrong.0 == Some(2) && wrong.2.starts_with("usage: a device program"), "{wrong:?}");
    }
}
