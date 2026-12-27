mod common;

use common::*;
use moonlet::SystemFile;
use moonlet_codegen::{Library, Sources};
use moonlet_runtime::{npy, whole_shape, Format, Tensor};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use test_case::test_case;

/// One test at a time, because of the processes of a run.
fn alone() -> MutexGuard<'static, ()> {
    static GATE: Mutex<()> = Mutex::new(());
    GATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Stage by stage with devices that a stage does not list: they keep their value.
const UNLISTED: &str = "\
topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:3, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:5} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:3, ffn:5} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip[{0 1}] op=sum order=[0 1] → y.p1 : {tok:3, ffn:5} f64 +chip  after(chip:m1)
  nvswitch:ar2: all_reduce y.p1 group=chip[{2 3}] op=sum order=[0 1] → y.p2 : {tok:3, ffn:5} f64 +chip  after(nvswitch:ar1)
  nvswitch:ar3: all_reduce y.p2 group=chip[{0 2}{1 3}] op=sum order=[0 1] → y : {tok:3, ffn:5} f64 ^  after(nvswitch:ar2)
  return y
";

/// Reads rows of a table that is split, so that every device has a part of the sum.
const TABLE: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load table ← ext → table : {row:5, h:4} f64 ^
  chip:pd1: pad table axis=row 5→6 → table.pd : {row:5▹6/chip, h:4} f64  after(chip:ld1)
  chip:ld2: load ids ← ext → ids : {z:3, t:4} i32 ^
  chip:e1: lookup table.pd[row/chip, h], ids[z, t] axis=row → y.p : {z:3, t:4, h:4} f64 +chip  after(chip:ld2, chip:pd1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {z:3, t:4, h:4} f64 ^  after(chip:e1)
  return y
";

/// Padded ids, a new name for an axis, and a product with an axis that both operands keep.
const IDS: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load table ← ext → table : {h:4, row:5} f64 ^
  chip:ld2: load ids ← ext → ids : {z:3, t:4} i32 ^
  chip:pd1: pad ids axis=z 3→4 → ids.pd : {z:3▹4/chip, t:4} i32  after(chip:ld2)
  chip:e1: lookup table[h, row], ids.pd[z/chip, t] axis=row → a : {z:3▹4/chip, t:4, h:4} f64  after(chip:ld1, chip:pd1)
  chip:e2: rename a[z/chip, t, h] t→u → b : {z:3▹4/chip, u:4, h:4} f64  after(chip:e1)
  chip:m1: matmul a[z/chip, t, h], b[z/chip, u, h] contract=h → y.s : {z:3▹4/chip, t:4, u:4} f64  after(chip:e1, chip:e2)
  nvswitch:ag1: all_gather y.s group=chip axis=z order=[0 1] → y.g : {z:3▹4, t:4, u:4} f64 ^  after(chip:m1)
  chip:tr1: trim y.g axis=z → y : {z:3, t:4, u:4} f64 ^  after(nvswitch:ag1)
  return y
";

/// New rows for a table in pieces of both axes, whose own axes are in another order than those of the result.
const WRITTEN: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
  chip:ld1: load table ← ext → table : {row:5, h:4} f64 ^
  chip:pd1: pad table axis=row 5→6 → table.pd : {row:5▹6/node, h:4} f64 ^chip  after(chip:ld1)
  chip:ld2: load x ← ext → x : {h:4/chip, t:3} f64 ^node
  chip:ld3: load ids ← ext → ids : {t:3} i32 ^
  chip:e1: update table.pd[row/node, h/chip], ids[t], x[h/chip, t] axis=row → y : {row:5▹6/node, h:4/chip} f64  after(chip:pd1, chip:ld2, chip:ld3)
  return y
";

/// A whole table, which the executable writes into: first a copy, because `x` is read later under another name, then the place of `a`,
/// and then a copy, because `b` is read later.
const WRITTEN_TWICE: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {row:5, h:4/chip} f32
  chip:ld2: load k ← ext → k : {t:3, h:4/chip} f32
  chip:ld3: load ids ← ext → ids : {t:3} i32 ^
  chip:e1: rename x[row, h/chip] h→g → r : {row:5, g:4/chip} f32  after(chip:ld1)
  chip:e2: update x[row, h/chip], ids[t], k[t, h/chip] axis=row → a : {row:5, h:4/chip} f32  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e3: scale k[t, h/chip] by=3 → k3 : {t:3, h:4/chip} f32  after(chip:ld2)
  chip:e4: update a[row, h/chip], ids[t], k3[t, h/chip] axis=row → b : {row:5, h:4/chip} f32  after(chip:e2, chip:e3, chip:ld3)
  chip:e5: rename r[row, g/chip] g→h → old : {row:5, h:4/chip} f32  after(chip:e1)
  chip:e7: update b[row, h/chip], ids[t], k[t, h/chip] axis=row → d : {row:5, h:4/chip} f32  after(chip:e4, chip:ld2, chip:ld3)
  chip:e6: sub b[row, h/chip], old[row, h/chip] → c : {row:5, h:4/chip} f32  after(chip:e4, chip:e5)
  chip:e8: add c[row, h/chip], d[row, h/chip] → y : {row:5, h:4/chip} f32  after(chip:e6, chip:e7)
  return y
";

/// Each device has the whole table and makes only its part of the new one, so it cannot write into the table.
const WRITTEN_IN_PART: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {row:6, h:4} f64 ^
  chip:ld2: load k ← ext → k : {t:3, h:4} f64 ^
  chip:ld3: load ids ← ext → ids : {t:3} i32 ^
  chip:e1: update x[row/chip, h], ids[t], k[t, h] axis=row → y : {row:6/chip, h:4} f64  after(chip:ld1, chip:ld2, chip:ld3)
  return y
";

/// The result still has its padding, where the formulas would give 1/2. One device has nothing else.
const PADDED: &str = "\
topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:5} f64 ^
  chip:pd1: pad x axis=h 5→8 → x.pd : {h:5▹8/chip} f64  after(chip:ld1)
  chip:ld2: load b ← ext → b : {t:2, h:5} f64 ^
  chip:pd2: pad b axis=h 5→8 → b.pd : {t:2, h:5▹8/chip} f64  after(chip:ld2)
  chip:e1: add b.pd[t, h/chip], x.pd[h/chip] → a : {t:2, h:5▹8/chip} f64  after(chip:pd1, chip:pd2)
  chip:e2: softmax a[t, h/chip] over=t → y : {t:2, h:5▹8/chip} f64  after(chip:e1)
  return y
";

/// What `pad` writes is returned as it is.
const ONLY_PADDED: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:3} f64 ^
  chip:pd1: pad x axis=h 3→4 → y : {h:3▹4/chip} f64  after(chip:ld1)
  return y
";

/// Cells by themselves, and lines of them. `h` is split, and `t` is padded, so devices have different numbers of cells.
const CELLS: &str = "f(x : {t:5, h:4}, w : {h, k:6}, b : {k}):
  a = silu(x *[h] w)
  c = softmax(a + b, over=k)
  d = rotate_half(c * a, axis=k)
  e = rmsnorm(d + b, over=k, eps=1e-6)
  g = maximum(a, b) * minimum(c, 0.1) + sqrt(maximum(b, 0)) - minimum(a, d)
  return e * b - a / (c + 2) * 0.3 + cos(a) * sin(d) * exp(c) * erf(b) + 3 / c + minimum(maximum(log(exp(c) + 2), -inf), inf) + g
";

/// About half of the roots are NaN, and so are the cells made of them.
const ROOTS: &str = "f(x : {t:5, h:4}, w : {h}):
  return minimum(maximum(minimum(maximum(sqrt(x), 0), 2), w), w)
";

/// Each `t` sees the `u` up to itself, with -∞ before a softmax and an amax, and 0 before a sum.
const CAUSAL: &str = "f(x : {t:5, h:4}):
  s = x *[h] rename(x, t -> u where u <= t)
  return softmax(s, over=u) *[u] rename(x, t -> u) + (s + 1) *[u] rename(x, t -> u) + amax(exp(s) * -1, over=u)
";

/// The largest along the last axis and along one in the middle, many of which are equal, and their numbers.
const LARGEST: &str = "f(x : {t:5, h:4, e:7}):
  v, i = topk(maximum(x, 0), over=e, k=a:5)
  w, j = topk(x, over=h, k=b:2)
  return outer(v * convert(i, to=f32), rename(w, e -> g)) - outer(v, rename(convert(j, to=f32), e -> g))
";

/// Products of two values that both have an axis of their own.
const PAIRS: &str = "f(a : {t:5, h:3}, b : {t, k:4}):
  return outer(cos(a), b) - outer(a, silu(b))
";

/// The numbers of an axis that is padded, of which a device can have only padding, and of one that nothing divides.
const POSITIONS: &str = "f(x : {t:5, h:4}):
  p = convert(position(t), to=f32)
  return x * p + outer(p, convert(position(h), to=f32))
";

/// Sums over `h`, which is padded, after instructions that make something else than 0 out of 0.
const SUMS: &str = "f(x : {t:4, h:5}):
  a = softmax(x, over=t)
  b = maximum(a, 1) + silu(x)
  c = rmsnorm(a, over=h)
  return maximum(c, 1) *[h] rename(b, t -> u) + sum(b, over=h)
";

struct Case {
    name: String,
    dir: PathBuf,
    parts: PathBuf,
    inputs: PathBuf,
    matrices: Vec<(String, Tensor)>,
    shape: Vec<usize>,
    returns: String,
    devices: usize,
}

fn case(name: &str, text: &str) -> Case {
    let dir = folder(&format!("build-{name}"));
    let (inputs, matrices) = inputs(&dir, text, 11);
    let sys = SystemFile::parse(name, text).unwrap();
    let returned = sys.sections.iter().find_map(|s| s.program.instrs.iter().map(|p| &p.instr.out).find(|v| s.returns.contains(&v.name))).unwrap();
    let parts = split(&dir, text);
    let devices = std::fs::read_to_string(parts.join("devices.txt")).unwrap().lines().filter(|l| l.starts_with("device ")).count();
    Case { name: name.to_string(), shape: whole_shape(&returned.ty).unwrap(), returns: returned.name.to_string(), dir, parts, inputs, matrices, devices }
}

impl Case {
    fn new(name: &str) -> Case {
        case(name, &system(name))
    }

    fn path(&self, f: &str) -> String {
        s(&self.dir.join(f)).to_string()
    }

    /// The compiler must have nothing to say.
    fn build(&self) -> String {
        let built = self.path("built");
        let (code, out, err) = moonlet(&["build", s(&self.parts), "-o", &built]);
        assert_eq!((code, err.as_str()), (0, ""), "{}: {out}", self.name);
        built
    }

    fn run(&self, results: &str, more: &[&str]) -> Result<BTreeMap<String, Vec<u8>>, String> {
        let results = self.path(results);
        let args = [&["run", s(&self.parts), "--inputs", s(&self.inputs), "--results", &results, "--timeout", PATIENCE], more].concat();
        let (code, _, err) = moonlet(&args);
        if code != 0 { Err(err) } else { Ok(files(&results)) }
    }

    fn is_the_product(&self, results: &str) -> Result<(), String> {
        let y = npy::read(&self.dir.join(results).join(format!("{}.npy", self.returns)), &self.shape, &Format::f64()).unwrap();
        let factors = match self.name.as_str() {
            "prep-train" => &["raw", "P", "W"][..],
            "sections" => &["p", "A", "B", "C"],
            name => factors(name),
        };
        compare(&y, &self.matrices, factors)
    }

    fn device(&self, device: usize, built: bool, results: &str) -> Command {
        let mut c = if built {
            let plan = std::fs::read_to_string(self.parts.join("devices.txt")).unwrap();
            let line = plan.lines().find(|l| l.starts_with(&format!("device {device} ")));
            // a device that does not exist gets the first program
            Command::new(self.dir.join("built").join(line.map_or("p0", |l| l.rsplit(' ').next().unwrap())))
        } else {
            let mut c = Command::new(MOONLET);
            c.args(["run", s(&self.parts)]);
            c
        };
        c.args(["--inputs", s(&self.inputs), "--results", &self.path(results), "--device", &device.to_string()]);
        c
    }
}

fn files(folder: &str) -> BTreeMap<String, Vec<u8>> {
    let each = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path());
    each.map(|p| (p.file_name().unwrap().to_str().unwrap().to_string(), std::fs::read(&p).unwrap())).collect()
}

#[test]
fn executables_give_the_same_bits_as_the_interpreter() {
    let _g = alone();
    let cases = PRODUCTS.iter().chain(&PIPELINES).map(|name| Case::new(name)).chain([case("unlisted", UNLISTED), case("prep-train", PREP_TRAIN), case("sections", THERE_AND_BACK)]);
    for c in cases {
        let built = c.build();
        let interpreted = c.run("interpreted", &[]).unwrap();
        let joint = c.run("joint", &["--built", &built, "--record", &c.path("recording")]).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert!(joint == interpreted, "{}", c.name);
        c.is_the_product("joint").unwrap_or_else(|e| panic!("{}: {e}", c.name));
        // every executable alone, with what it received
        let mut alone = 0;
        for device in 0..c.devices {
            let (code, out, err) = output(c.device(device, true, "alone").args(["--replay", &c.path("recording")]));
            assert_eq!((code, err.as_str()), (0, ""), "{}", c.name);
            alone += !out.contains("returns nothing") as usize;
        }
        let whole = format!("{}.npy", c.returns);
        assert!(files(&c.path("alone")).iter().all(|(f, bytes)| joint[f] == *bytes));
        assert_eq!(alone, joint.keys().filter(|f| **f != whole).count(), "{}", c.name);
        std::fs::remove_dir_all(&c.dir).unwrap();
    }
}

const ROWS: [f64; 12] = [4.0, 0.0, 2.0, 2.0, 1.0, 3.0, 4.0, 0.0, 0.0, 3.0, 1.0, 4.0];

/// Puts these ids in the place of those that a case has.
fn put_ids(c: &Case, shape: &[usize], ids: &[f64]) {
    put(c, "ids", shape, ids);
}

fn put(c: &Case, input: &str, shape: &[usize], ids: &[f64]) {
    let file = c.inputs.join(format!("{input}.npy"));
    std::fs::remove_file(&file).unwrap();
    npy::write(&file, &Tensor::new(shape.to_vec(), ids.to_vec()), &Format::f64()).unwrap();
}

/// An axis is taken apart, and two that are not neighbours are put together. Then one entry is taken.
const REGROUP: &str = "f(x : {t:3, h:12}):\n  y = unflatten(x, h -> a:2, b:3, c)\n  return flatten(y, a, c -> d)[b=1]\n";

fn compiled(name: &str, model: &str, lines: &str) -> Case {
    let dir = folder(&format!("build-model-{name}"));
    std::fs::write(dir.join("f.logical.moonlet"), model).unwrap();
    std::fs::write(dir.join("g.topo.moonlet"), "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n").unwrap();
    std::fs::write(dir.join("p.place.moonlet"), format!("place f on G:\n{lines}")).unwrap();
    let (code, text, err) = compiles(&dir.join("p.place.moonlet"), &[]);
    assert_eq!(code, 0, "{err}");
    case(name, &text)
}

/// The interpreter is compared with other numbers in `run.rs`, and in the tests of `moonlet-cpu`.
#[test]
fn every_instruction_gives_the_same_bits_as_the_interpreter() {
    let _g = alone();
    let norm = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests/systems/norm.system.moonlet")).unwrap();
    let cases = [
        case("norm", &norm),
        case("norm-eps", &norm.replace("eps=1e-5", "eps=0.1")),
        case("table", TABLE),
        case("ids", IDS),
        case("written", WRITTEN),
        case("padded", PADDED),
        case("only-padded", ONLY_PADDED),
        compiled("cells", CELLS, "  node: t\n  chip: h\n"),
        compiled("roots", ROOTS, "  node,chip: t\n"),
        compiled("regroup", REGROUP, "  node: t\n  chip: h\n"),
        compiled("cells-t", CELLS, "  node,chip: t\n"),
        compiled("causal", CAUSAL, "  node,chip: t\n"),
        compiled("largest", LARGEST, "  node,chip: t\n"),
        compiled("largest-h", LARGEST, "  node: t\n  chip: h\n"),
        compiled("positions", POSITIONS, "  node,chip: t\n"),
        compiled("pairs", PAIRS, "  node: t\n  chip: k\n"),
        compiled("sums", SUMS, "  node,chip: h\n"),
        case("written-twice", WRITTEN_TWICE),
        case("written-in-part", WRITTEN_IN_PART),
        case("several-results", SEVERAL_RESULTS),
        case("cut-join", include_str!("../../moonlet/tests/corpus/valid/cut-join.system.moonlet")),
    ];
    let named = |name: &str| cases.iter().find(|c| c.name == name).unwrap();
    ["table", "ids"].iter().for_each(|c| put_ids(named(c), &[3, 4], &ROWS));
    ["written", "written-twice", "written-in-part"].iter().for_each(|c| put_ids(named(c), &[3], &[4.0, 0.0, 3.0]));
    put(named("several-results"), "slot", &[1], &[4.0]);
    let mut all = String::new();
    for c in &cases {
        let built = c.build();
        let interpreted = c.run("interpreted", &[]).unwrap();
        let joint = c.run("joint", &["--built", &built]).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert!(joint == interpreted, "{}", c.name);
        all += &std::fs::read_to_string(c.parts.join("p0.prog")).unwrap();
    }
    for name in ["matmul", "mul", "add", "sub", "div", "reciprocal", "scale", "offset", "maximum", "minimum", "clamp_min", "clamp_max", "sqrt", "silu", "exp", "log", "erf", "cos", "sin", "softmax", "rmsnorm", "amax", "topk", "sum", "sumsq", "rmsnorm_apply", "rotate_half", "rename", "unflatten", "flatten", "select", "cut", "join", "lookup", "update", "position", "causal_inf", "causal_zero", "pad", "trim"] {
        assert!(all.contains(&format!(": {name} ")), "{name} is in no case");
    }

    let roots = named("roots");
    let y = npy::read(&roots.dir.join(format!("joint/{}.npy", roots.returns)), &roots.shape, &Format::f64()).unwrap();
    assert!(y.data().iter().any(|v| v.is_nan()) && y.data().iter().any(|v| !v.is_nan()), "{y:?}");

    let y = npy::read(&named("padded").dir.join("joint/y.npy"), &[2, 8], &Format::f64()).unwrap();
    assert!(y.data().iter().enumerate().all(|(k, v)| (*v == 0.0) == (k % 8 >= 5)), "{y:?}");

    // the function can write into each table. The cells of x have another name that is read later, so they are copied then
    let source = std::fs::read_to_string(Path::new(&named("written-twice").path("built")).join("rust-source/src/p0.rs")).unwrap();
    let calls: Vec<&str> = source.lines().filter_map(|l| l.split_once("round(update_")?.1.split_once('(')?.1.split_once(',')).map(|x| x.0).collect();
    assert_eq!(calls, ["v.x.take()", "v.a.take()", "v.b.clone()"]);

    // an id that is no row: both say the same, also about the place in the whole value
    let c = named("ids");
    let mut ids = ROWS;
    ids[9] = 5.0;
    put_ids(c, &[3, 4], &ids);
    for more in [&[][..], &["--built", &c.path("built")]] {
        let e = c.run("wrong", more).unwrap_err();
        assert!(e.contains("chip:e1: the cell [2, 1] of ids.pd is 5, but the table or cache whose entry it names has only the entries 0 to 4"), "{e}");
    }
    // the same for a row that would be written twice, although each device has only some of the rows
    let c = named("written");
    put_ids(c, &[3], &[4.0, 0.0, 4.0]);
    for more in [&[][..], &["--built", &c.path("built")]] {
        let e = c.run("wrong", more).unwrap_err();
        assert!(e.contains("chip:e1: the cell [2] of ids is 4, as is one before it, but each row can be written only once"), "{e}");
    }
    cases.iter().for_each(|c| std::fs::remove_dir_all(&c.dir).unwrap());
}

#[test]
fn executables_and_interpreted_devices_work_together() {
    let _g = alone();
    for name in ["hidden-chip-3", "there-and-back"] {
        let c = Case::new(name);
        c.build();
        let mut want = c.run("interpreted", &[]).unwrap();
        want.remove(&format!("{}.npy", c.returns));
        for (k, built) in [[true, false, true], [false, true, false]].iter().enumerate() {
            let out = format!("mixed{k}");
            let mut host = c.device(0, built[0], &out).args(["--join", "127.0.0.1:0"]).stdout(Stdio::piped()).spawn().unwrap();
            let mut printed = BufReader::new(host.stdout.take().unwrap());
            let mut line = String::new();
            printed.read_line(&mut line).unwrap();
            let at = line.trim().strip_prefix("device 0 listens at ").unwrap();
            let others: Vec<_> = (1..c.devices).map(|d| c.device(d, built[d], &out).args(["--join", at]).stdout(Stdio::null()).spawn().unwrap()).collect();
            for mut child in others.into_iter().chain([host]) {
                assert!(child.wait().unwrap().success(), "{name}: {built:?}");
            }
            assert!(files(&c.path(&out)) == want, "{name}: {built:?}");
        }
    }
}

/// Every device of a kind can be an executable, the interpreter, or a program of its own.
#[test]
fn a_kind_with_its_own_program_does_not_need_an_executable() {
    let _g = alone();
    let c = case("prep-train", PREP_TRAIN);
    let built = c.build();
    let want = c.run("interpreted", &[]).unwrap();
    // the CPU runs p1
    let source = std::fs::read_to_string(c.dir.join("built/rust-source/src/p1.rs")).unwrap();
    assert!(source.contains("group: &[device, 0], device, format: Format::standard(\"f64\") }, &v.x.block(&[0..8, 0..2])") && source.contains("group: &[device, 1], device, format: Format::standard(\"f64\") }, &v.x.block(&[0..8, 2..4])"), "{source}");
    std::fs::remove_file(c.dir.join("built/p1")).unwrap();
    assert!(c.run("missing", &["--built", &built]).unwrap_err().contains("p1 is missing"));
    assert!(c.run("mixed", &["--built", &built, "--device-program", &format!("cpu={MOONLET}")]).unwrap() == want);
    // the inputs of both programs have the same name
    let text = PREP_TRAIN.replace("load P ← ext → P", "load W ← ext → W").replace("P[feat, hidden]", "W[feat, hidden]");
    let same = case("prep-train-names", &text);
    let built = same.build();
    assert!(same.run("joint", &["--built", &built]).unwrap() == same.run("interpreted", &[]).unwrap());
}

/// Source with a mistake in it must not pass the comparisons of these tests.
#[test]
fn wrong_source_is_noticed() {
    let _g = alone();
    let wrong = [
        ("hidden-chip", "1 => [0..8, 2..4]", "1 => [0..8, 0..2]"),              // the piece of another device
        ("hidden-chip", "+= a[", "= a["),                                        // no sum
        ("hidden-chip", "for i_hidden in 0..2", "for i_hidden in 0..1"),        // a part of the sum
        ("hidden-chip", "b[i_hidden * 16 + i_ffn]", "b[i_ffn / 8 * 16 + i_ffn]"), // other cells
        ("ffn-chip-3", "&[0, 1, 2], &", "&[1, 0, 2], &"),                       // pieces in another order
        ("hidden-node2-chip3", "3 => (3, 4)", "3 => (2, 3)"),                   // other cells next to the padding
        ("ffn-chip-3", "x[i0 * 18 + i1]", "x[i0 * 18 + i1 + 1]"),               // the wrong end of the padding is cut off
        ("stage-2", "0 | 2 => [0, 2],\n        1 | 3 => [1, 3]", "0 | 1 => [0, 1],\n        2 | 3 => [2, 3]"), // the wrong group
    ];
    let mut cases: BTreeMap<&str, (Case, Sources)> = BTreeMap::new();
    let mut all = None;
    for (k, (name, right, mistake)) in wrong.iter().enumerate() {
        let (_, sources) = cases.entry(name).or_insert_with(|| {
            let c = Case::new(name);
            let texts = files(s(&c.parts)).into_iter().map(|(f, text)| (f, String::from_utf8(text).unwrap())).collect();
            (c, Sources::of(&texts).unwrap())
        });
        let text = &sources.programs["p0"];
        assert!(text.contains(right), "{name} has no '{right}':\n{text}");
        let all = all.get_or_insert_with(|| Sources { system: sources.system, programs: BTreeMap::new() });
        all.programs.insert(format!("wrong{k}"), text.replacen(right, mistake, 1));
    }
    // all in one package: one call of cargo
    let dir = folder("build-wrong");
    all.as_ref().unwrap().write(&Library::find(None).unwrap(), &dir.join("package")).unwrap();
    all.as_ref().unwrap().compile(&dir.join("package"), &dir, Some(&work())).unwrap();
    for (k, (name, _, mistake)) in wrong.iter().enumerate() {
        let (c, _) = &cases[name];
        let (built, out) = (dir.join(format!("built{k}")), format!("out{k}"));
        std::fs::create_dir(&built).unwrap();
        std::fs::rename(dir.join(format!("wrong{k}")), built.join("p0")).unwrap();
        let result = c.run(&out, &["--built", s(&built)]).and_then(|_| c.is_the_product(&out));
        let e = result.expect_err(mistake);
        let noticed = ["the undivided product has", "should have the same copy"];
        assert!(noticed.iter().any(|n| e.contains(n)), "{name}, {mistake}: {e}");
        println!("{name}: {mistake}: {}", e.lines().next().unwrap());
    }
}

/// Two sources of one system. Cargo took the first executable for the second one too, because the first package is inside of the target folder.
#[test]
fn another_source_is_another_executable() {
    let _g = alone();
    let c = Case::new("hidden-chip");
    let texts = files(s(&c.parts)).into_iter().map(|(f, text)| (f, String::from_utf8(text).unwrap())).collect();
    let right = Sources::of(&texts).unwrap();
    let mut wrong = right.clone();
    let text = wrong.programs.get_mut("p0").unwrap();
    *text = text.replacen("+= a[", "= a[", 1);
    assert_ne!(right, wrong);
    let built = [("right", &right), ("wrong", &wrong), ("again", &right)].map(|(name, sources)| {
        let out = work().join(format!("sources-{name}"));
        let _ = std::fs::remove_dir_all(&out);
        sources.write(&Library::find(None).unwrap(), &out.join("package")).unwrap();
        sources.compile(&out.join("package"), &out, Some(&work())).unwrap();
        out
    });
    let of = |k: usize| {
        let out = format!("out{k}");
        c.run(&out, &["--built", s(&built[k])]).and_then(|_| c.is_the_product(&out))
    };
    of(0).unwrap();
    assert!(of(1).unwrap_err().contains("the undivided product has"));
    of(2).unwrap();
}

/// A mistake on the sending side of a `move` is noticed too: every receiver gets the block of the other one.
#[test]
fn wrong_blocks_for_another_program_are_noticed() {
    let _g = alone();
    let c = case("prep-train", PREP_TRAIN);
    let texts = files(s(&c.parts)).into_iter().map(|(f, text)| (f, String::from_utf8(text).unwrap())).collect();
    let mut sources = Sources::of(&texts).unwrap();
    let prep = sources.programs.get_mut("p1").unwrap();
    let wrong = prep.replace("[0..8, 0..2]", "@").replace("[0..8, 2..4]", "[0..8, 0..2]").replace('@', "[0..8, 2..4]");
    assert_ne!(*prep, wrong);
    *prep = wrong;
    let built = c.dir.join("built");
    sources.write(&Library::find(None).unwrap(), &built.join("package")).unwrap();
    sources.compile(&built.join("package"), &built, Some(&work())).unwrap();
    c.run("out", &["--built", s(&built)]).unwrap();
    assert!(c.is_the_product("out").unwrap_err().contains("the undivided product has"));
}

#[test]
fn executables_of_another_system_or_device_are_refused() {
    let _g = alone();
    let (a, b, two) = (Case::new("hidden-chip"), Case::new("x-hidden-chip"), Case::new("there-and-back"));
    let built = [&a, &b, &two].map(|c| c.build());
    let e = a.run("out", &["--built", &built[1]]).unwrap_err();
    assert!(e.contains("device 0: this executable was built from another plan: its fingerprint is fnv1a64:"), "{e}");
    assert!(!a.dir.join("out").exists());

    // started by hand, they notice it when they meet
    let mut host = a.device(0, true, "out").args(["--join", "127.0.0.1:0"]).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(host.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let mut other = b.device(1, true, "out");
    other.args(["--join", line.trim().strip_prefix("device 0 listens at ").unwrap()]);
    for (code, _, e) in [output(&mut other), { let o = host.wait_with_output().unwrap(); (o.status.code().unwrap(), String::new(), String::from_utf8(o.stderr).unwrap()) }] {
        assert!(code == 1 && e.contains("device 1 runs a program of another plan"), "{e}");
    }

    // the programs of two devices exchanged
    let p = |f: &str| two.dir.join("built").join(f);
    std::fs::rename(p("p0"), p("x")).unwrap();
    std::fs::rename(p("p1"), p("p0")).unwrap();
    let e = two.run("out", &["--built", &built[2]]).unwrap_err();
    assert!(e.contains("p1 is missing"), "{e}");
    std::fs::rename(p("x"), p("p1")).unwrap();
    let e = two.run("out", &["--built", &built[2]]).unwrap_err();
    assert!(e.contains("device 0: this executable is the program of other devices: 1"), "{e}");

    // mistakes that an executable finds before it meets the others
    let (code, _, e) = output(a.device(7, true, "out").args(["--join", "127.0.0.1:1"]));
    assert!(code == 1 && e.contains("device 7: there is no such device; there are 2"), "{e}");
    std::fs::remove_file(a.inputs.join("x.npy")).unwrap();
    let (code, _, e) = output(a.device(1, true, "out").args(["--join", "127.0.0.1:1"]));
    assert!(code == 1 && e.contains("device 1: 1 input cannot be used:") && e.contains("x.npy: No such file"), "{e}");
    let (code, _, e) = output(&mut a.device(1, true, "out"));
    assert!(code == 2 && e.starts_with("usage:"), "{e}");
}

/// An executable takes an input with the padding of a result before, as the interpreter does, and no other padding.
#[test_case("two", "  chip:ld1: load c ← ext → c : {a:3, b:2} f64 ^\n  chip:pd1: pad c axis=a 3→4 → c.pd : {a:3▹4/chip, b:2} f64  after(chip:ld1)\n  chip:e1: add c.pd[a/chip, b], c.pd[a/chip, b] → c.new : {a:3▹4/chip, b:2} f64  after(chip:pd1)\n"; "in a line of its own")]
#[test_case("one", "  chip:ld1: load c ← ext → c : {a:3▹4/chip, b:2} f64\n  chip:e1: add c[a/chip, b], c[a/chip, b] → c.new : {a:3▹4/chip, b:2} f64  after(chip:ld1)\n"; "in the load")]
fn an_input_with_padding(name: &str, lines: &str) {
    let _g = alone();
    let dir = folder(&format!("build-padded-{name}"));
    let top = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n";
    let text = format!("{top}{lines}  return c.new\n");
    let (parts, built) = (split(&dir, &text), s(&dir.join("built")).to_string());
    let (code, _, err) = moonlet(&["build", s(&parts), "-o", &built]);
    assert_eq!((code, err.as_str()), (0, ""));
    let f64s = Format::f64();
    let run = |name: &str, shape: &[usize], cells: &[f64]| {
        let inputs = dir.join(name);
        std::fs::create_dir(&inputs).unwrap();
        npy::write(&inputs.join("c.npy"), &Tensor::new(shape.to_vec(), cells.to_vec()), &f64s).unwrap();
        let out = dir.join(format!("{name}-out"));
        let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&out), "--built", &built, "--timeout", PATIENCE]);
        if code == 0 { Ok(npy::read(&out.join("c.new.npy"), &[4, 2], &f64s).unwrap()) } else { Err(err) }
    };
    let first = run("first", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert_eq!(first.data(), [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 0.0, 0.0]);
    let again = run("again", &[4, 2], first.data()).unwrap();
    assert_eq!(again.data(), [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 0.0, 0.0]);
    let wrong = run("wrong", &[4, 2], &[1.0; 8]).unwrap_err();
    assert!(wrong.contains("c.npy: axis 0 has 4 cells, and those after the first 3 are padding, which must be 0, but one is 1"), "{wrong}");
    // `same` reads the same folder
    let system = dir.join("s.system.moonlet");
    std::fs::write(&system, &text).unwrap();
    let (code, out, err) = moonlet(&["same", s(&system), s(&system), "--inputs", s(&dir.join("again"))]);
    assert!(code == 0 && out.lines().last().unwrap().contains("\"looks equal\""), "{out}{err}");
}

#[test]
fn what_cannot_be_built_is_refused_before_cargo_starts() {
    let _g = alone();
    let c = case("unknown", &unknown_at_the_end());
    let (parts, out) = (s(&c.parts), c.path("built"));
    let (code, _, e) = moonlet(&["build", parts, "-o", &out]);
    assert!(code == 1 && e.contains("1 instruction cannot be built:\n  p0.prog: chip:h1: hop: not implemented"), "{e}");
    let (code, _, e) = moonlet(&["build", parts, "-o", &out, "--moonlet", &c.path("nothing")]);
    assert!(code == 2 && e.contains("the source of Moonlet is not at") && e.contains("--moonlet <folder>"), "{e}");
    assert!(!Path::new(&out).exists());

    let good = Case::new("hidden-chip");
    let (code, _, e) = output(Command::new(MOONLET).args(["build", s(&good.parts), "-o", &good.path("built")]).env("CARGO", "/nowhere/cargo"));
    assert!(code == 1 && e.contains("cannot run `/nowhere/cargo`, which is needed to build") && !good.dir.join("built").exists(), "{e}");
    let (code, _, e) = moonlet(&["build", s(&good.parts), "-o", s(&good.inputs)]);
    assert!(code == 2 && e.contains("already exists"), "{e}");
}

/// Interpreted and built, the devices add in the order of the text. It is computed here once more from the parts.
#[test]
fn sums_are_made_in_the_order_of_the_text() {
    let _g = alone();
    let start = UNLISTED.split_once("  nvswitch:ar1").unwrap().0;
    let mut different = std::collections::BTreeSet::new();
    type Sum = fn([f64; 4]) -> f64;
    let orders: [(&str, &str, Sum); 5] = [
        ("up", "[0 1 2 3]", |[a, b, c, d]| ((a + b) + c) + d),
        ("any", "any", |[a, b, c, d]| ((a + b) + c) + d),
        ("down", "[2 3 1 0]", |[a, b, c, d]| ((d + c) + b) + a),
        ("pairs", "[[0 1] [2 3]]", |[a, b, c, d]| (a + b) + (c + d)),
        ("crossed", "[[0 2] [1 3]]", |[a, b, c, d]| (a + c) + (b + d)),
    ];
    for (name, order, sum) in orders {
        let c = case(&format!("order-{name}"), &format!("{start}  nvswitch:ar1: all_reduce y.p group=chip op=sum order={order} → y : {{tok:3, ffn:5}} f64 ^  after(chip:m1)\n  return y\n"));
        let read = |v: &str, shape: [usize; 2]| npy::read(&c.inputs.join(format!("{v}.npy")), &shape, &Format::f64()).unwrap();
        // every chip has one column of x and one row of W
        let (x, w) = (read("x", [3, 4]), read("W", [4, 5]));
        let want: Vec<f64> = (0..15).map(|i| sum([0, 1, 2, 3].map(|k| x.data()[i / 5 * 4 + k] * w.data()[k * 5 + i % 5]))).collect();
        for (results, built) in [("interpreted", None), ("executed", Some(c.build()))] {
            c.run(results, &built.iter().flat_map(|b| ["--built", b]).collect::<Vec<_>>()).unwrap();
            let y = npy::read(&c.dir.join(results).join("y.npy"), &[3, 5], &Format::f64()).unwrap();
            assert!(y.same_bits(&Tensor::new(vec![3, 5], want.clone())), "{name}, {results}");
        }
        different.insert(want.iter().map(|y| y.to_bits()).collect::<Vec<_>>());
    }
    assert_eq!(different.len(), 4, "the numbers do not show the order");
}

/// Interpreted, built, compared and timed on the CPU, whose memory stands for the two others. That is said once, apart from the results,
/// and bringing values there and back changes no bit.
#[test]
fn other_memories_are_imitated() {
    let _alone = alone();
    const NOTE: &str = "note: ordinary memory stands for l1, l2: the values are right, but sizes are not enforced and times are not real\n";
    let with = system("memories");
    // the same without the lines that only copy, and without the memories
    let mut without = String::new();
    for line in with.lines().filter(|l| !l.contains(": copy ") && !l.starts_with("  memory ") && !l.starts_with("  compute ")) {
        without += &format!("{line}\n");
    }
    let after = [("core:cp1", "core:pd1"), ("core:cp3", "core:ld2"), ("core:cp5", "core:ld3"), ("core:cp7", "core:e1")];
    for (old, new) in [(" in l1", ""), (" in l2", ""), (".l1", ""), ("all_gather z ", "all_gather z.p "), ("→ z :", "→ z.p :"), ("x.l2", "x.p"), ("matmul x[", "matmul x.p[")].into_iter().chain(after) {
        assert!(without.contains(old), "{old}: {without}");
        without = without.replace(old, new);
    }
    let dir = folder("other-memories");
    let file = |name: &str, text: &str| {
        std::fs::write(dir.join(name), text).unwrap();
        s(&dir.join(name)).to_string()
    };
    let (with_file, without_file) = (file("with.system.moonlet", &with), file("without.system.moonlet", &without));
    let (code, out, err) = moonlet(&["same", &without_file, &with_file, "--random", "1,2", "--tolerance", "0"]);
    assert_eq!((code, err.as_str()), (0, NOTE), "{out}");
    assert!(out.lines().last().unwrap().contains("\"same_bits\": true") && !out.contains("ordinary"), "{out}");
    let (code, out, err) = moonlet(&["run", "--times", &with_file, "--random", "1", "--repeat", "1"]);
    assert_eq!((code, err.as_str()), (0, NOTE), "{out}");
    assert!(out.lines().last().unwrap().starts_with('{') && !out.contains("ordinary"), "{out}");

    let (given, _) = inputs(&dir, &with, 3);
    let bytes = |parts: &str, to: &str, more: &[&str], note: &str| {
        let to = dir.join(to);
        let (code, out, err) = moonlet(&[&["run", parts, "--inputs", s(&given), "--results", s(&to)], more].concat());
        assert_eq!((code, err.as_str()), (0, note), "{out}");
        std::fs::read(to.join("r.npy")).unwrap()
    };
    let parts = |name: &str, file: &str| {
        let to = s(&dir.join(name)).to_string();
        assert_eq!(moonlet(&["split", file, "-o", &to]).0, 0);
        to
    };
    let (with_parts, without_parts, built) = (parts("with", &with_file), parts("without", &without_file), dir.join("built"));
    let (code, out, err) = moonlet(&["build", &with_parts, "-o", s(&built)]);
    assert!(code == 0 && err.matches("ordinary memory").count() == 1 && err.contains(NOTE), "{out}{err}");
    let want = bytes(&without_parts, "a", &[], "");
    assert!(want == bytes(&with_parts, "b", &[], NOTE) && want == bytes(&with_parts, "c", &["--built", s(&built)], NOTE));
    // what another program does with memories, it says itself
    assert!(want == bytes(&with_parts, "d", &["--device-program", &format!("core={MOONLET}")], ""));
}

#[test]
fn a_system_file_needs_no_split() {
    let _g = alone();
    let c = case("whole", &system("hidden-chip"));
    let (file, tmp) = (c.path("whole.system.moonlet"), folder("build-whole-tmp"));
    std::fs::write(&file, system("hidden-chip")).unwrap();
    let run = |args: &[&str]| {
        let (code, out, err) = output(tool(args).env("TMPDIR", &tmp));
        assert_eq!((code, std::fs::read_dir(&tmp).unwrap().count()), (0, 0), "{out}{err}");
    };
    run(&["build", &file, "-o", &c.path("built")]);
    let expected = c.run("from-parts", &[]).unwrap();
    for (results, more) in [("plain", &[][..]), ("executables", &["--built", &c.path("built")])] {
        run(&[&["run", &file, "--inputs", s(&c.inputs), "--results", &c.path(results)], more].concat());
        assert!(files(&c.path(results)) == expected, "{results}");
    }
    // also if it fails
    let (code, _, err) = output(tool(&["run", &file, "--inputs", "nothing", "--results", &c.path("failed")]).env("TMPDIR", &tmp));
    assert_eq!((code, std::fs::read_dir(&tmp).unwrap().count()), (1, 0), "{err}");
    // the kind of the file is looked at first
    std::fs::write(c.path("m.logical.moonlet"), "f(x : {t:8}):\n  return silu(x)\n").unwrap();
    for args in [&["run", &c.path("m.logical.moonlet"), "--inputs", "i", "--results", "r"][..], &["build", &c.path("m.logical.moonlet"), "-o", "o"]] {
        let (code, _, err) = moonlet(args);
        assert!(code == 2 && err.contains("m.logical.moonlet is a model, and not a plan or a folder of split"), "{err}");
    }
}
