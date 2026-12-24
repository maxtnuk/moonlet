//! Every instruction with every split that its rules allow, and whole runs with one process per device next to the CPU backend.

use f32_memory::Single;
use moonlet::Op;
use moonlet_device::{read_folder, write_folder, Parts, Running, Start};
use moonlet_runtime::{check_rules, npy, Call, Compute, Device, Format, Ready, Reason, Share, Store, Tensor, Transport, Unsupported};
use moonlet_split::DeviceProgram;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Output};
use std::time::{Duration, Instant};
use test_case::test_case;

#[test_case("matmul a[kv, t, hd, q], b[hd, s, kv, t] contract=hd,t", &["{kv:2, t:4, hd:6, q:3} f32", "{hd:6, s:2, kv:2, t:4} f32"]; "matmul")]
#[test_case("mul a[tok, hidden], b[hidden, z, tok]", &["{tok:4, hidden:6} f32", "{hidden:6, z:2, tok:4} f32"]; "mul with axes in another order")]
#[test_case("add b[hidden], a[tok, hidden]", &["{hidden:6} f32", "{tok:4, hidden:6} f32"]; "add with an axis that one operand lacks")]
#[test_case("silu x[tok, hidden]", &["{tok:4, hidden:6} f32"]; "silu")]
#[test_case("softmax x[tok, hidden, z] over=hidden", &["{tok:4, hidden:6, z:2} f32"]; "softmax")]
fn every_split(op: &str, types: &[&str]) {
    let op: Op = op.parse().unwrap();
    let input = |(k, ty): (usize, &&str)| {
        let ty: moonlet::Type = ty.parse().unwrap();
        let shape: Vec<usize> = ty.axes.iter().map(|a| if let moonlet::Size::Exact(n) = a.size { n } else { panic!("no padding") }).collect();
        (ty, Tensor::random(&shape, k as u64))
    };
    let tried = check_rules(&op, &types.iter().enumerate().map(input).collect::<Vec<_>>(), &Single::default()).unwrap();
    assert!(tried.iter().any(|t| t.refused.is_none() && t.padded.is_some()), "{tried:?}");
}

/// `moonlet` of the workspace around this example.
fn moonlet(args: &[&str]) -> Output {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml");
    Command::new(env!("CARGO")).args(["run", "--quiet", "--manifest-path", manifest, "--bin", "moonlet", "--"]).args(args).output().unwrap()
}

fn text(o: &Output) -> String {
    [&o.stdout, &o.stderr].map(|t| String::from_utf8_lossy(t).into_owned()).concat()
}

/// Two layers with a residual, and a softmax. 5 rows over 2 chips: one row is padding. The heads are taken apart and put together.
const MODEL: &str = "f(x : {t:5, h:8}, w : {h, m:12}, v : {m, h:8}):
  y = x + silu(x *[h] w) *[m] v
  z = softmax(unflatten(y, h -> head:4, hd), over=hd)
  return flatten(z, hd, head -> o)
";

/// Numbers that `f32` can hold.
fn input(shape: &[usize], seed: u64) -> Tensor {
    let x = Tensor::random(shape, seed);
    Tensor::new(shape.to_vec(), x.data().iter().map(|x| f64::from(*x as f32)).collect())
}

struct Runs(std::path::PathBuf);

impl Runs {
    fn at(&self, file: &str) -> String {
        self.0.join(file).to_str().unwrap().to_string()
    }

    /// Compiles and splits the model, and writes its inputs.
    fn new(name: &str, model: &str, line: &str) -> Runs {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("inputs")).unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        write("m.logical.moonlet", model);
        write("t.topo.moonlet", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n");
        write("p.place.moonlet", &format!("place f on G:\n  chip: {line}\n"));
        for (k, (name, shape)) in [("x", [5, 8]), ("w", [8, 12]), ("v", [12, 8])].into_iter().enumerate() {
            npy::write(&dir.join(format!("inputs/{name}.npy")), &input(&shape, k as u64), &Format::f64()).unwrap();
        }
        let r = Runs(dir);
        for args in [
            &["compile", &r.at("m.logical.moonlet"), &r.at("t.topo.moonlet"), &r.at("p.place.moonlet"), "-o", &r.at("s.system.moonlet")][..],
            &["split", &r.at("s.system.moonlet"), "-o", &r.at("parts")],
        ] {
            let o = moonlet(args);
            assert!(o.status.success(), "{}", text(&o));
        }
        r
    }

    fn run(&self, results: &str, more: &[&str]) -> Output {
        moonlet(&[&["run", &self.at("parts"), "--inputs", &self.at("inputs"), "--results", &self.at(results)], more].concat())
    }
}

const PROGRAM: &str = concat!("chip=", env!("CARGO_BIN_EXE_f32-memory"));

#[test_case("rows", "t"; "rows, one of them padding")]
#[test_case("sums", "m"; "a sum over the devices")]
fn as_the_cpu_backend(name: &str, line: &str) {
    let r = Runs::new(name, MODEL, line);
    let read = |results: &str, more: &[&str]| -> Tensor {
        let o = r.run(results, more);
        assert!(o.status.success(), "{}", text(&o));
        npy::read(&r.0.join(results).join("f.npy"), &[5, 8], &Format::f64()).unwrap()
    };
    let (cpu, own) = (read("cpu", &[]), read("own", &["--device-program", PROGRAM]));
    // computed here, without a runtime
    let [x, w, v] = [([5, 8], 0), ([8, 12], 1), ([12, 8], 2)].map(|(s, k)| input(&s, k));
    let (x, w, v) = (x.data(), w.data(), v.data());
    let mut want = vec![0.0; 40];
    for t in 0..5 {
        let m: Vec<f64> = (0..12).map(|m| (0..8).map(|h| x[t * 8 + h] * w[h * 12 + m]).sum()).map(|s: f64| s / (1.0 + (-s).exp())).collect();
        let y: Vec<f64> = (0..8).map(|h| x[t * 8 + h] + (0..12).map(|k| m[k] * v[k * 8 + h]).sum::<f64>()).collect();
        for (head, hd) in (0..4).flat_map(|a| (0..2).map(move |b| (a, b))) {
            let sum = y[head * 2].exp() + y[head * 2 + 1].exp();
            want[t * 8 + hd * 4 + head] = y[head * 2 + hd].exp() / sum;
        }
    }
    for (k, w) in want.iter().enumerate() {
        let (a, b) = (cpu.data()[k], own.data()[k]);
        assert!((a - w).abs() < 3e-5 && (b - w).abs() < 3e-5, "cell {k}: {a} and {b}, not {w}");
    }
}

/// It would otherwise lose half of the digits without a word.
#[test]
fn another_type_is_refused() {
    let r = Runs::new("f64", &MODEL.replace("h:8}, w", "h:8} f64, w").replace("m:12}", "m:12} f64").replace("h:8}):", "h:8} f64):"), "t");
    let o = r.run("own", &["--device-program", PROGRAM]);
    assert!(!o.status.success() && text(&o).contains("has only f32, not f64"), "{}", text(&o));
    assert!(!r.0.join("own/f.npy").exists());
}

const TOPOLOGY: &str = "topology
  level core device
  level chip = core × 2  noc bw=64
  memory dram of chip  dram size=1GiB
  memory scratch of core  scratchpad size=1MiB  from dram bw=32
";

/// `y = x · w + b`, and then `silu` of a part. 5 rows on 2 cores: one row is padding, written on the way into the other memory.
const WITH: &str = "  compute matmul, mul, add in scratch

program
  core:ld1: load x ← ext → x : {t:5, h:8} f32 ^
  core:ld2: load w ← ext → w : {h:8, m:12} f32 ^
  core:ld3: load b ← ext → b : {m:12} f32 ^
  core:pd1: pad x axis=t 5→6 → x.s : {t:5▹6, h:8} f32 ^ in scratch  after(core:ld1)
  core:cp1: copy w[h, m] → w.s : {h:8, m:12} f32 ^ in scratch  after(core:ld2)
  core:cp2: copy b[m] → b.s : {m:12} f32 ^ in scratch  after(core:ld3)
  core:m1: matmul x.s[t/core, h], w.s[h, m] contract=h → y.s : {t:5▹6/core, m:12} f32 in scratch  after(core:pd1, core:cp1)
  core:e1: add y.s[t/core, m], b.s[m] → z.s : {t:5▹6/core, m:12} f32 in scratch  after(core:m1, core:cp2)
  core:cp3: copy z.s[t/core, m] → z : {t:5▹6/core, m:12} f32  after(core:e1)
  core:e2: silu z[t/core, m] → r.p : {t:5▹6/core, m:12} f32  after(core:cp3)
  noc:ag1: all_gather r.p group=core axis=t order=[0 1] → r.g : {t:5▹6, m:12} f32 ^  after(core:e2)
  core:tr1: trim r.g axis=t → r : {t:5, m:12} f32 ^  after(noc:ag1)
  return r
";

/// The same without another memory.
const WITHOUT: &str = "
program
  core:ld1: load x ← ext → x : {t:5, h:8} f32 ^
  core:ld2: load w ← ext → w : {h:8, m:12} f32 ^
  core:ld3: load b ← ext → b : {m:12} f32 ^
  core:pd1: pad x axis=t 5→6 → x.s : {t:5▹6, h:8} f32 ^  after(core:ld1)
  core:m1: matmul x.s[t/core, h], w[h, m] contract=h → y : {t:5▹6/core, m:12} f32  after(core:pd1, core:ld2)
  core:e1: add y[t/core, m], b[m] → z : {t:5▹6/core, m:12} f32  after(core:m1, core:ld3)
  core:e2: silu z[t/core, m] → r.p : {t:5▹6/core, m:12} f32  after(core:e1)
  noc:ag1: all_gather r.p group=core axis=t order=[0 1] → r.g : {t:5▹6, m:12} f32 ^  after(core:e2)
  core:tr1: trim r.g axis=t → r : {t:5, m:12} f32 ^  after(noc:ag1)
  return r
";

/// Splits a system, and writes its inputs.
fn system(name: &str, program: &str, inputs: &[(&str, &[usize])]) -> Runs {
    system_on(TOPOLOGY, name, program, inputs)
}

fn system_on(topology: &str, name: &str, program: &str, inputs: &[(&str, &[usize])]) -> Runs {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    std::fs::write(dir.join("s.system.moonlet"), format!("{topology}{program}")).unwrap();
    for (k, (name, shape)) in inputs.iter().enumerate() {
        npy::write(&dir.join(format!("inputs/{name}.npy")), &input(shape, k as u64), &Format::f64()).unwrap();
    }
    let r = Runs(dir);
    let o = moonlet(&["split", &r.at("s.system.moonlet"), "-o", &r.at("parts")]);
    assert!(o.status.success(), "{}", text(&o));
    r
}

const PLAIN: &str = concat!("core=", env!("CARGO_BIN_EXE_f32-memory"));
const SCRATCH: &str = concat!("core=", env!("CARGO_BIN_EXE_f32-scratch"));

/// To bring values into another memory and back changes no bit.
#[test]
fn a_second_memory_changes_no_value() {
    let read = |name: &str, program: &str, file: &str| -> Tensor {
        let r = system(name, program, &[("x", &[5, 8]), ("w", &[8, 12]), ("b", &[12])]);
        let o = r.run("own", &["--device-program", file]);
        assert!(o.status.success(), "{}", text(&o));
        npy::read(&r.0.join("own/r.npy"), &[5, 12], &Format::f64()).unwrap()
    };
    let (with, without) = (read("with", WITH, SCRATCH), read("without", WITHOUT, PLAIN));
    assert!(with.same_bits(&without), "{with:?}\nis not\n{without:?}");
    assert!(with.data().iter().any(|x| *x != 0.0));
}

/// The topology promises 1 MiB, and the device has half of that. The first core that finds no place says so to the other.
#[test]
fn a_value_that_has_no_place_stops_the_run() {
    let program = "\nprogram\n  core:ld1: load x ← ext → x : {t:3, h:50000} f32 ^\n  core:cp1: copy x[t, h] → x.s : {t:3, h:50000} f32 ^ in scratch  after(core:ld1)\n  core:cp2: copy x.s[t, h] → y : {t:3, h:50000} f32 ^  after(core:cp1)\n  return y\n";
    let o = system("full", program, &[("x", &[3, 50000])]).run("own", &["--device-program", SCRATCH]);
    assert!(!o.status.success() && text(&o).contains("core:cp1: scratch has no 600000 free bytes next to each other"), "{}", text(&o));
}

/// Core 0 alone has `x` and `y`, of 20000 bytes each, and the result can take the place of one. The verifier counts what both cores have
/// together, so it lets all of these through.
#[test_case(80, "" ; "both have room in its half")]
#[test_case(64, "core:e1: dram has no room: a value needs 20000 bytes, and 20000 of the 32768 that each of 2 devices has are taken"; "the second value stops the run")]
#[test_case(32, "core:ld1: load: dram has no room: a value needs 20000 bytes, and 0 of the 16384 that each of 2 devices has are taken"; "the first value alone is too large, which is seen before the start")]
fn a_half_of_the_default_memory(kib: usize, why: &str) {
    let topology = TOPOLOGY.replace("size=1GiB", &format!("size={kib}KiB")).replace("  memory scratch of core  scratchpad size=1MiB  from dram bw=32\n", "");
    let more = "  core:e1: silu x[h] → y : {h:5000} f32 @core:0  after(core:ld1)\n  core:e2: add x[h], y[h] → z : {h:5000} f32 @core:0  after(core:ld1, core:e1)\n  return z\n";
    let program = format!("\nprogram\n  core:ld1: load x ← ext → x : {{h:5000}} f32 @core:0\n{}", if kib == 32 { "  return x\n" } else { more });
    let r = system_on(&topology, &format!("half-{kib}"), &program, &[("x", &[5000])]);
    let o = r.run("own", &["--device-program", PLAIN]);
    assert_eq!(o.status.success(), why.is_empty(), "{}", text(&o));
    assert!(text(&o).contains(why), "{}", text(&o));
}

/// The device has 512 KiB, but keeps to what the topology says. The verifier would refuse the first of these, so it is read as a device program.
#[test_case(256, "core:cp2: scratch has no 160000 free bytes next to each other; this device has 262144 in all"; "less than the device has")]
#[test_case(512, ""; "as much as the device has")]
#[test_case(1024, ""; "more than the device has, but it needs less")]
fn a_second_memory_of_the_topology(kib: usize, why: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("second-{kib}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    npy::write(&dir.join("x.npy"), &input(&[40000], 1), &Format::f64()).unwrap();
    let text = format!("moonlet device program (provisional)
source fnv1a64:0000000000000000
levels core × 1
memory dram of core  dram size=1GiB
memory scratch of core  scratchpad size={}  from dram

program
  core:ld1: load x ← ext → x : {{a:40000}} f32 ^
  core:cp1: copy x[a] → s : {{a:40000}} f32 ^ in scratch  after(core:ld1)
  core:cp2: copy x[a] → t : {{a:40000}} f32 ^ in scratch  after(core:ld1)
  core:e1: add s[a], t[a] → r : {{a:40000}} f32 ^ in scratch  after(core:cp1, core:cp2)
  core:cp3: copy r[a] → y : {{a:40000}} f32 ^  after(core:e1)
  return y
", if kib == 1024 { "1MiB".to_string() } else { format!("{kib}KiB") });
    let (p, device) = (DeviceProgram::parse("test", &text).unwrap(), Single::with("scratch", 512 << 10));
    let made = Ready::new(&p, 0, &device, &dir).unwrap().run(&mut Nobody);
    assert_eq!(made.map_or_else(|e| e.to_string(), |_| String::new()), why);
}

/// The product needs 896 KiB in the second memory, which has 512. In four rounds it needs 416 at once. The device really has no more: with a
/// topology that promises enough, the same product stops for lack of a place.
#[test]
fn a_product_that_fits_only_in_pieces() {
    const ROUNDS: &str = include_str!("../../matmul-4-cores-rounds.system.moonlet");
    // the same without the loop: the lines of the round, with all of `tok`
    let whole: String = ROUNDS.lines().filter(|l| !l.contains(": loop ") && !l.contains("yield")).map(|l| l.strip_prefix("    core:").map_or(format!("{l}\n"), |l| format!("  core:{l}\n"))).collect();
    let edits = [("/i", ""), ("in scratch\n  core:m1", "in scratch  after(core:ld1)\n  core:m1"), ("after(core:cp2)", "after(core:cp1, core:cp2)"), ("product.i", "product.p"), ("after(core:lp1)", "after(core:cp3)")];
    let whole = edits.iter().fold(whole, |t, (old, new)| {
        assert!(t.contains(old), "{old}: {t}");
        t.replace(old, new)
    });
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("in-pieces");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    let (x, w) = (input(&[256, 512], 1), input(&[512, 512], 2));
    npy::write(&dir.join("inputs/x.npy"), &x, &Format::f64()).unwrap();
    npy::write(&dir.join("inputs/W.npy"), &w, &Format::f64()).unwrap();
    let r = Runs(dir);
    let file = |name: &str, text: &str| {
        std::fs::write(r.0.join(name), text).unwrap();
        r.at(name)
    };
    let o = moonlet(&["check", &file("whole.system.moonlet", &whole)]);
    assert!(!o.status.success() && text(&o).contains("ME4"), "{}", text(&o));

    let run = |system: &str, parts: &str| {
        let o = moonlet(&["split", system, "-o", &r.at(parts)]);
        assert!(o.status.success(), "{}", text(&o));
        moonlet(&["run", &r.at(parts), "--inputs", &r.at("inputs"), "--results", &r.at(&format!("{parts}-results")), "--device-program", SCRATCH])
    };
    let o = run(&file("promised.system.moonlet", &whole.replace("size=512KiB", "size=1MiB")), "promised");
    assert!(!o.status.success() && text(&o).contains("scratch has no 524288 free bytes next to each other"), "{}", text(&o));

    let o = run(&file("rounds.system.moonlet", ROUNDS), "rounds");
    assert!(o.status.success(), "{}", text(&o));
    let y = npy::read(&r.0.join("rounds-results/product.npy"), &[256, 512], &Format::f64()).unwrap();
    // some rows, computed here in f64; a sum of 512 products of numbers below 1
    for t in [0, 63, 64, 255] {
        for o in 0..512 {
            let want: f64 = (0..512).map(|h| x.data()[t * 512 + h] * w.data()[h * 512 + o]).sum();
            let found = y.data()[t * 512 + o];
            assert!((found - want).abs() < 3e-5, "row {t}, column {o}: {found}, not {want}");
        }
    }
}

/// Refused by the device itself: nobody has checked these programs.
fn alone(lines: &str) -> DeviceProgram {
    let text = "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels core × 2\n\nprogram\n  core:ld1: load x ← ext → x : {a:2} f32 ^\n";
    DeviceProgram::parse("test", &format!("{text}{lines}\n")).unwrap()
}

#[test_case("  core:cp1: copy x[a] → s : {a:2} f32 ^ in l1  after(core:ld1)" => "core:cp1: copy: s is in l1, and besides the default memory this device has only scratch"; "a memory that it does not have")]
#[test_case(MIXED => "core:e1: add: add is computed only in scratch, not with {a:2} f32 ^"; "an operand in the default memory")]
fn refused_before_the_start(lines: &str) -> String {
    let refused = Unsupported::of(&alone(lines), 0, &Single::with("scratch", 64));
    assert_eq!(refused.len(), 1);
    refused[0].to_string()
}

const MIXED: &str = "  core:cp1: copy x[a] → s : {a:2} f32 ^ in scratch  after(core:ld1)\n  core:e1: add s[a], x[a] → y : {a:2} f32 ^ in scratch  after(core:cp1)";

/// Lets every line through, so only the memory itself can notice.
struct Trusting(Single);

impl Device for Trusting {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }
    fn memories(&self) -> &[moonlet::Name] {
        self.0.memories()
    }
    fn open<'a>(&'a self, shares: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
        self.0.open(shares)
    }
}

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

#[test]
fn an_operand_in_the_wrong_memory_is_noticed_where_it_is() {
    let inputs = Path::new(env!("CARGO_TARGET_TMPDIR")).join("wrong-memory");
    let _ = std::fs::remove_dir_all(&inputs);
    std::fs::create_dir_all(&inputs).unwrap();
    npy::write(&inputs.join("x.npy"), &input(&[2], 1), &Format::f64()).unwrap();
    let (p, device) = (alone(MIXED), Trusting(Single::with("scratch", 64)));
    let e = Ready::new(&p, 0, &device, &inputs).unwrap().run(&mut Nobody).unwrap_err();
    assert_eq!(e.to_string(), "core:e1: add got a value that is not in scratch");
}

/// Two chips, and an axis with an upper bound. The last line has none.
const STAYS: &str = "topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {t:..5} f32 ^
  chip:ld2: load w ← ext → w : {h:4} f32 ^
  chip:e1: silu x[t] → y : {t:..5} f32 ^  after(chip:ld1)
  chip:e2: silu w[h] → z : {h:4} f32 ^  after(chip:ld2)
  return y, z
";

/// Starts the program of this example for all devices of a system.
fn started<'a>(text: &str, device: &'a Single) -> Result<Running<'a>, moonlet_device::Error> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(std::thread::current().name().unwrap().replace("::", "-"));
    let _ = std::fs::remove_dir_all(&dir);
    let dir = dir.to_str().unwrap();
    write_folder(dir, &moonlet_split::split(text).unwrap())?;
    let parts = Parts::read(dir, &read_folder(dir)?)?;
    parts.start(dir, device, |_| Start::Program(env!("CARGO_BIN_EXE_f32-memory").into()), BTreeMap::new(), vec![], Duration::from_secs(60))
}

/// Starts the devices once, and runs them with 2 and with 5 cells. Returns why it cannot, and whether that was at the start.
#[test_case("", "" => None; "all that it can")]
#[test_case("silu w[h]", "sqrt w[h]" => Some((true, "chip:e2: sqrt: this device has no 'sqrt'".into())); "a line whose sizes are known")]
#[test_case("silu x[t]", "sqrt x[t]" => Some((false, "chip:e1: sqrt: this device has no 'sqrt'".into())); "a line whose size is not")]
#[test_case("y : {t:..5} f32", "y : {t:..5} f64" => Some((true, "chip:e1: convert: the memory of this device has only f32, not f64".into())); "another type at any size")]
fn what_a_device_that_stays_refuses(old: &str, new: &str) -> Option<(bool, String)> {
    let mut text = STAYS.replacen(old, new, 1);
    if new.contains("f64") {
        text = text.replace("silu x[t]", "convert x[t]");
    }
    let last = |e: moonlet_device::Error| e.to_string().lines().last().unwrap().trim().to_string();
    let device = Single::default();
    let mut all = match started(&text, &device) {
        Ok(all) => all,
        Err(e) => return Some((true, last(e))),
    };
    for n in [2, 5] {
        let given = [("x", input(&[n], 1)), ("w", input(&[4], 2))].map(|(name, x)| (name.to_string(), x));
        match all.run(&given.into()) {
            Ok(found) => assert_eq!(found[0].shape(), [n]),
            Err(e) => return Some((false, last(e))),
        }
    }
    None
}

/// Only device 1 cannot do its lines. Device 0 does not wait for it until the time is over.
#[test]
fn one_device_refuses_and_the_others_end() {
    let text = "topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {t:4} f32 @chip:0
  nvswitch:sd1: send x group=chip from=0 to=1 → x.to1 : {t:4} f32 @chip:1  after(chip:ld1)
  chip:e1: sqrt x.to1[t] → y : {t:4} f32 @chip:1  after(nvswitch:sd1)
  nvswitch:sd2: send y group=chip from=1 to=0 → y.to0 : {t:4} f32 @chip:0  after(chip:e1)
  return y.to0
";
    let begin = Instant::now();
    let said = started(text, &Single::default()).err().unwrap().to_string();
    assert_eq!(said, "device 1: 1 instructions cannot run on the backend 'f32-memory':\n  chip:e1: sqrt: this device has no 'sqrt'");
    assert!(begin.elapsed() < Duration::from_secs(30), "{:?}", begin.elapsed());
}
