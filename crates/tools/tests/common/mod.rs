//! Inputs, the undivided product to compare with, and folders for the tests that run programs.

#![allow(dead_code, reason = "not every test file uses everything")]

use moonlet::{dtype::Precision, Size, SystemFile};
use moonlet_runtime::{assemble, npy, Device, Format, Ready, Reason, Tensor, Transport, Watch};
use moonlet_split::{DeviceProgram, DeviceList};
use moonlet_tcp::{Host, Run, Tcp};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

pub const MOONLET: &str = env!("CARGO_BIN_EXE_moonlet");

/// Where cargo works for all tests, so that it compiles Moonlet for the executables only once.
pub fn work() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("programs")
}

/// Devices that have not met after so many seconds are an error. A computer that is busy can take several to start them.
pub const PATIENCE: &str = "60";

/// The tool. For `moonlet build`, nothing may be downloaded. Its temporary files are next to those of the tests, so a full `/tmp` does
/// not matter.
pub fn tool(args: &[&str]) -> Command {
    let mut c = Command::new(MOONLET);
    c.args(args).env("CARGO_TARGET_DIR", work()).env("CARGO_NET_OFFLINE", "true").env("TMPDIR", env!("CARGO_TARGET_TMPDIR"));
    c
}

/// Runs the tool until it ends: exit code, standard output, standard error.
pub fn moonlet(args: &[&str]) -> (i32, String, String) {
    output(&mut tool(args))
}

/// The files to compile with this placement: the model and the topology next to it, with its name if there are several.
pub fn three(place: &Path) -> [String; 3] {
    let folder = place.parent().unwrap();
    let name = place.file_name().unwrap().to_str().unwrap().strip_suffix(".place.moonlet").unwrap();
    let near = |end: &str| {
        let own = folder.join(format!("{name}{end}"));
        let all: Vec<PathBuf> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()).filter(|p| s(p).ends_with(end)).collect();
        assert!(own.exists() || all.len() == 1, "{end} for {name}: {all:?}");
        s(if own.exists() { &own } else { &all[0] }).to_string()
    };
    [near(".logical.moonlet"), near(".topo.moonlet"), s(place).to_string()]
}

/// Compiles a placement with the [`three`] files that belong together.
pub fn compiles(place: &Path, options: &[&str]) -> (i32, String, String) {
    output(tool(&["compile"]).args(three(place)).args(options))
}

/// Whether `python3` has these modules. In CI it must have them, so that no test is left out there without notice.
pub fn python_has(modules: &str) -> bool {
    let o = Command::new("python3").args(["-c", &format!("import {modules}")]).output();
    let has = o.as_ref().is_ok_and(|o| o.status.success());
    assert!(has || std::env::var_os("CI").is_none(), "python3 cannot import {modules}, and in CI no test may be left out: {o:?}");
    has
}

/// What Linux says about a process, from its state on.
#[cfg(target_os = "linux")]
fn stat(pid: &str) -> Option<Vec<String>> {
    // the state comes after the name in parentheses
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    Some(text.rsplit(')').next()?.split_whitespace().map(String::from).collect())
}

/// Not a process that has ended and only waits to be collected.
#[cfg(target_os = "linux")]
pub fn runs_now(pid: &str) -> bool {
    stat(pid).is_some_and(|s| s[0] != "Z")
}

/// How long a process has computed, in hundredths of a second.
#[cfg(target_os = "linux")]
pub fn computed(pid: &str) -> u64 {
    stat(pid).map_or(0, |s| s[11..13].iter().map(|n| n.parse::<u64>().unwrap()).sum())
}

pub fn output(c: &mut Command) -> (i32, String, String) {
    let Output { status, stdout, stderr } = c.output().unwrap();
    (status.code().unwrap(), String::from_utf8(stdout).unwrap(), String::from_utf8(stderr).unwrap())
}

/// A system that is split, with random inputs.
pub struct Case {
    pub dir: PathBuf,
    pub parts: PathBuf,
    pub inputs: PathBuf,
    pub matrices: Vec<(String, Tensor)>,
}

impl Case {
    /// In a new folder with this name.
    pub fn new(name: &str, text: &str, seed: u64) -> Case {
        let dir = folder(name);
        let (inputs, matrices) = inputs(&dir, text, seed);
        Case { parts: split(&dir, text), inputs, matrices, dir }
    }
}

/// Cases that compute y = x · W, from 2 to 18 devices.
pub const PRODUCTS: [&str; 15] = [
    "ffn-chip", "ffn-chip-3", "ffn-chip-node", "ffn-chip4-3lv", "ffn-chip4-node", "ffn-digits", "ffn-node-chip", "ffn-node2-chip3", "hidden-chip", "hidden-chip-3",
    "hidden-ffn-rack3", "hidden-node2-chip3", "split-result", "stage-2", "x-hidden-chip",
];
/// Cases that compute z = x · V · W on two devices with different programs.
pub const PIPELINES: [&str; 2] = ["pipeline", "there-and-back"];

pub fn system(case: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/cases/{case}.system.moonlet"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The matrices whose product a case returns.
pub fn factors(case: &str) -> &'static [&'static str] {
    if PIPELINES.contains(&case) { &["x", "V", "W"] } else { &["x", "W"] }
}

/// The case `hidden-chip` with an instruction `hop` at its end that only the file defines, so no backend has it.
pub fn unknown_at_the_end() -> String {
    let after = "→ y : {tok:8, ffn:16} f64 ^  after(chip:m1)\n";
    let hop = "→ y.a : {tok:8, ffn:16} f64 ^  after(chip:m1)\n  chip:h1: hop y.a[tok, ffn] → y : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)\n";
    let text = system("hidden-chip").replace(after, hop).replace("\nprogram\n", "\nop hop x{*} → {*}\n\nprogram\n");
    assert!(text.contains(hop) && text.contains("op hop"), "{text}");
    text
}

/// A new empty folder.
pub fn folder(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// The name of the test that calls this, for a folder of its own: the cases of a test run at the same time.
pub fn this_test() -> String {
    std::thread::current().name().unwrap().replace("::", "-")
}

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Writes the files of `moonlet split` to `<dir>/parts` and returns that folder.
pub fn split(dir: &Path, text: &str) -> PathBuf {
    let parts = dir.join("parts");
    std::fs::create_dir(&parts).unwrap();
    moonlet_split::split(text).unwrap().iter().for_each(|(name, text)| std::fs::write(parts.join(name), text).unwrap());
    parts
}

/// Pseudo-random numbers (splitmix64).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Between −1 and 1.
    pub fn number(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// A `lookup` in a table that is split over 2 × 2 devices.
pub const VOCAB: &str = include_str!("../../../moonlet/tests/corpus/valid/vocab-digits-n2c2.system.moonlet");

/// Returns a whole value, a split one, and one that only two devices have.
pub const SEVERAL_RESULTS: &str = include_str!("../../../moonlet/tests/corpus/valid/several-results.system.moonlet");

/// A CPU computes x = raw · P, and two chips y = x · W.
pub const PREP_TRAIN: &str = include_str!("../../../moonlet/tests/corpus/sections/prep-train.system.moonlet");

/// Both programs multiply something that the other one needs, so each waits for the other once: z = p · A · B.
pub const THERE_AND_BACK: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program a on cpu[0]
  cpu:ld1: load p ← ext → p : {tok:8, a:5} f64 ^
  cpu:ld2: load A ← ext → A : {a:5, b:4} f64 ^
  cpu:m1: matmul p[tok, a], A[a, b] contract=a → u : {tok:8, b:4} f64 ^  after(cpu:ld1, cpu:ld2)
  pcie:mv1: move v from=b → v : {b:4, c:6} f64 ^  after(b/chip:m1)
  cpu:m2: matmul u[tok, b], v[b, c] contract=b → z : {tok:8, c:6} f64 ^  after(cpu:m1, pcie:mv1)
  return z

program b on chip[0]
  pcie:mv1: move u from=a → u : {tok:8, b:4} f64 ^  after(a/cpu:m1)
  chip:ld1: load B ← ext → B : {b:4, k:3} f64 ^
  chip:ld2: load C ← ext → C : {k:3, c:6} f64 ^
  chip:m1: matmul B[b, k], C[k, c] contract=k → v : {b:4, c:6} f64 ^  after(chip:ld1, chip:ld2)
  chip:m2: matmul u[tok, b], v[b, c] contract=b → w : {tok:8, c:6} f64 ^  after(pcie:mv1, chip:m1)
";

/// Writes random inputs for every `load` of a system, rounded to its element type, to `<dir>/inputs` and returns that folder and the inputs. Those of a named
/// program are in a folder with its name.
pub fn inputs(dir: &Path, text: &str, seed: u64) -> (PathBuf, Vec<(String, Tensor)>) {
    let folder = dir.join("inputs");
    std::fs::create_dir(&folder).unwrap();
    let mut random = Random(seed);
    let mut made = vec![];
    for section in SystemFile::parse("test", text).unwrap().sections {
        let folder = section.name().map_or(folder.clone(), |n| folder.join(n.as_str()));
        std::fs::create_dir_all(&folder).unwrap();
        for p in section.program.instrs {
            let Some(moonlet::Loaded { source, ty, .. }) = p.instr.loaded() else { continue };
            let (name, file) = (source.to_string(), folder.join(format!("{source}.npy")));
            if file.exists() {
                // several lines can each read one entry of an input
                continue;
            }
            let size = |s: &Size| if let Size::Exact(n) = s { *n } else { panic!("no size") };
            let shape: Vec<_> = ty.axes.iter().map(|a| size(&a.size)).collect();
            let format = Format::standard(ty.elem.dtype.name());
            let whole = ty.elem.dtype.precision() == Precision::Integer;
            let mut cell = || if whole { (random.number() * 128.0).floor() } else { random.number() };
            let x = format.round(Tensor::new(shape.clone(), (0..shape.iter().product()).map(|_| cell()).collect())).unwrap();
            npy::write(&file, &x, &format).unwrap();
            made.push((name, x));
        }
    }
    (folder, made)
}

/// Compares `y` with the product of the undivided matrices, computed here without any code of the runtime.
///
/// The tolerance of a cell is 2·n·ε times the same product of the absolute values, where n is the number of additions on the
/// longest way (the sum of the inner sizes). It bounds the rounding errors of both sides, for every order of summation.
pub fn compare(y: &Tensor, inputs: &[(String, Tensor)], factors: &[&str]) -> Result<(), String> {
    compare_in(f64::EPSILON, y, inputs, factors)
}

/// The same for values that were rounded to a type with another ε.
pub fn compare_in(epsilon: f64, y: &Tensor, inputs: &[(String, Tensor)], factors: &[&str]) -> Result<(), String> {
    let matrix = |name: &str| &inputs.iter().find(|(n, _)| n == name).unwrap().1;
    let first = matrix(factors[0]);
    let rows = first.shape()[0];
    let (mut cols, mut n) = (first.shape()[1], 0);
    let mut exact = first.data().to_vec();
    let mut size: Vec<f64> = exact.iter().map(|x| x.abs()).collect();
    for f in &factors[1..] {
        let b = matrix(f);
        let (inner, next) = (cols, b.shape()[1]);
        assert_eq!(inner, b.shape()[0]);
        let product = |a: &[f64], b: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..rows * next).map(|c| (0..inner).map(|k| a[c / next * inner + k] * b(k * next + c % next)).sum()).collect()
        };
        (exact, size) = (product(&exact, &|i| b.data()[i]), product(&size, &|i| b.data()[i].abs()));
        (cols, n) = (next, n + inner);
    }
    if y.shape() != [rows, cols] {
        return Err(format!("the shape is {:?}, not {:?}", y.shape(), [rows, cols]));
    }
    for (c, y) in y.data().iter().enumerate() {
        let (want, allowed) = (exact[c], 2.0 * n as f64 * epsilon * size[c]);
        let close = (y - want).abs() <= allowed; // false for NaN
        if !close {
            return Err(format!("cell {c} is {y}, the undivided product has {want}; allowed is a difference of {allowed:e}"));
        }
    }
    Ok(())
}

/// The program of every device.
pub fn programs(text: &str) -> Vec<DeviceProgram> {
    let files = moonlet_split::split(text).unwrap();
    let plan = DeviceList::parse("devices.txt", &files["devices.txt"]).unwrap();
    plan.devices.iter().map(|d| DeviceProgram::parse("test", &files[&format!("{}.prog", d.program)]).unwrap()).collect()
}

/// Runs every program on a thread. `wrap` can change the transport of a device.
pub fn run_threads<T: Transport>(programs: &[DeviceProgram], backend: &(dyn Device + Sync), inputs: &Path, wrap: impl Fn(usize, Tcp) -> T + Sync) -> Vec<Result<Vec<Tensor>, Reason>> {
    run_watched(programs, backend, inputs, wrap, |_| ())
}

/// The same, and `watch` gives what looks at the lines of a device.
pub fn run_watched<T: Transport, W: Watch>(programs: &[DeviceProgram], backend: &(dyn Device + Sync), inputs: &Path, wrap: impl Fn(usize, Tcp) -> T + Sync, watch: impl Fn(usize) -> W + Sync) -> Vec<Result<Vec<Tensor>, Reason>> {
    on_threads(programs, |device, connect| {
        let ready = Ready::new(&programs[device], device, backend, inputs)?;
        Ok(ready.watched(&mut wrap(device, connect()?), &mut watch(device))?)
    })
}

/// Calls `f` for every device on a thread of its own, with a function that connects it to the others.
pub fn on_threads<R: Send>(programs: &[DeviceProgram], f: impl Fn(usize, &mut dyn FnMut() -> Result<Tcp, Reason>) -> R + Sync) -> Vec<R> {
    let (run, limit) = (Run { source: programs[0].source, devices: programs.len() }, Duration::from_secs(60));
    let host = Host::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let at = host.address().unwrap();
    let (mut host, f) = (Some(host), &f);
    std::thread::scope(|s| {
        let start = |device| {
            let mut host = host.take();
            s.spawn(move || {
                f(device, &mut || {
                    Ok(match host.take() {
                        Some(h) => h.meet(run, limit)?,
                        None => Tcp::join(at, run, device, limit)?,
                    })
                })
            })
        };
        let threads: Vec<_> = (0..programs.len()).map(start).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// The whole result of a program that returns one value.
pub fn result(programs: &[DeviceProgram], pieces: Vec<Result<Vec<Tensor>, Reason>>) -> Tensor {
    let held: Vec<_> = pieces.into_iter().map(|r| r.unwrap()).enumerate().filter_map(|(d, x)| Some((d, x.into_iter().next()?))).collect();
    let p = &programs[held[0].0];
    assemble(&p.machine, p.type_of(&p.returns[0]).unwrap(), &held).unwrap()
}
