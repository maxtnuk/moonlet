//! A device with memory of its own, in every system of the repository, against the CPU backend: the same bits.
//!
//! Its memory is stricter than a real one. What nobody has written is not a number, and to use a place that was given back is an error.

mod common;

use common::*;
use moonlet::dtype::Elem;
use moonlet::ops::Attr;
use moonlet::{Name, Size, SystemFile, Type};
use moonlet_cpu::Cpu;
use moonlet_device::Parts;
use moonlet_runtime::{npy, standard_codec, Along, Backend, Buffer, Compute, Device, Format, Reason, Share, Store, Tensor, View, Watch};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use test_case::test_case;

/// Computes as the CPU backend does, but only with what it is given.
struct Strict {
    /// Whether it takes cells that are not neighbours.
    strided: bool,
    /// How many places it had to find.
    made: AtomicUsize,
    /// How many values the program returns, whose places are still there in the end.
    returned: AtomicUsize,
    memories: [Name; 2],
}

impl Strict {
    fn new(strided: bool) -> Strict {
        Strict { strided, made: AtomicUsize::new(0), returned: AtomicUsize::new(1), memories: ["l1", "l2"].map(|n| Name::new(n).unwrap()) }
    }
}

struct Memory<'a>(&'a Strict, Vec<Option<Vec<f64>>>, Vec<(Elem, Option<Name>)>);

impl Device for Strict {
    fn name(&self) -> &str {
        "strict"
    }
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        let known = ["matmul", "mul", "add", "sub", "div", "reciprocal", "scale", "offset", "maximum", "minimum", "clamp_min", "clamp_max", "sqrt", "silu", "exp", "log", "erf", "cos", "sin", "convert", "softmax", "rmsnorm", "rotate_half", "amax", "join", "topk", "sum", "sumsq", "rmsnorm_apply", "lookup", "update", "position", "causal_inf", "causal_zero"];
        if known.contains(&c.op.mnemonic()) { Ok(()) } else { Err("unknown".into()) }
    }
    fn memories(&self) -> &[Name] {
        &self.memories
    }
    fn open<'a>(&'a self, _: &[Share<'a>]) -> Result<Box<dyn Store + 'a>, Reason> {
        Ok(Box::new(Memory(self, vec![], vec![])))
    }
}

impl Memory<'_> {
    fn cells(&self, v: &View) -> Vec<f64> {
        let all = self.1[v.buffer.0 as usize].as_ref().expect("a place that is in use");
        v.places().into_iter().map(|p| all[p]).collect()
    }
}

/// All places are given back in the end, but for those of the returned values.
impl Drop for Memory<'_> {
    fn drop(&mut self) {
        let left = self.1.iter().flatten().count();
        assert!(std::thread::panicking() || left <= self.0.returned.load(Ordering::Relaxed), "{left} places are left");
    }
}

impl Store for Memory<'_> {
    fn allocate(&mut self, cells: usize, ty: &Type) -> Result<Buffer, Reason> {
        self.0.made.fetch_add(1, Ordering::Relaxed);
        self.1.push(Some(vec![f64::NAN; cells]));
        self.2.push((ty.elem.clone(), ty.memory.clone()));
        Ok(Buffer(self.1.len() as u32 - 1))
    }
    fn free(&mut self, b: Buffer) {
        self.1[b.0 as usize].take().expect("given back only once");
    }
    fn write(&mut self, to: &View, x: &Tensor) -> Result<(), Reason> {
        assert_eq!(x.shape(), to.shape());
        let all = self.1[to.buffer.0 as usize].as_mut().expect("a place that is in use");
        to.places().into_iter().zip(x.data()).for_each(|(p, x)| all[p] = *x);
        Ok(())
    }
    fn read(&mut self, from: &View) -> Result<Tensor, Reason> {
        Ok(Tensor::new(from.shape(), self.cells(from)))
    }
    /// All that it can do: `run` below reads everything before it writes.
    fn reusable_inputs(&self, c: &Compute) -> Vec<usize> {
        (0..c.inputs.len()).collect()
    }
    fn supports_strided(&self, _: &Compute) -> bool {
        self.0.strided
    }
    fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
        assert!(self.0.strided || x.iter().chain(y).all(|v| v.is_dense()), "{}", c.op);
        // what a device could ask before the run
        let shapes = |all: &[View]| all.iter().map(View::shape).collect::<Vec<_>>();
        assert_eq!(c.shapes()?, [shapes(x), shapes(y)], "{}", c.op);
        // a cell of another type has another size
        assert_eq!(self.2[y[0].buffer.0 as usize].0, c.out.elem, "{}", c.op);
        // every value is really in the memory that its type says
        let types = c.inputs.iter().map(|v| &v.ty).chain([c.out]);
        types.zip(x.iter().chain(&y[..1])).for_each(|(ty, v)| assert_eq!(self.2[v.buffer.0 as usize].1, ty.memory, "{}", c.op));
        let (made, numbers) = Line { memory: self, c, x, y: &y[0] }.compute()?;
        let made = Format::new(c.out, standard_codec(&*c.out.elem.dtype)?).round(Tensor::new(y[0].shape(), made))?;
        self.write(&y[0], &made)?;
        y.get(1).map_or(Ok(()), |y| self.write(y, &Tensor::new(y.shape(), numbers)))
    }
}

struct Line<'l> {
    memory: &'l Memory<'l>,
    c: &'l Compute<'l>,
    x: &'l [View],
    y: &'l View,
}

type Cells = Result<Vec<f64>, Reason>;

impl Line<'_> {
    /// The cells of the result, and those of the second one if there are two.
    fn compute(&self) -> Result<(Vec<f64>, Vec<f64>), Reason> {
        let c = self.c;
        let made = match c.op.mnemonic() {
            "topk" => return self.topk(),
            "matmul" => {
                let axes = self.with(c.op.axes("contract")?);
                let n: usize = axes[self.y.axes.len()..].iter().map(|a| a.size).product();
                let products: Vec<f64> = self.over(0, &axes)?.iter().zip(self.over(1, &axes)?).map(|(a, b)| a * b).collect();
                (0..self.y.cells()).map(|k| products[k * n..(k + 1) * n].iter().fold(0.0, |s, x| s + x)).collect()
            }
            "amax" => self.of_lines(|x| x.iter().copied().fold(f64::NEG_INFINITY, f64::max))?,
            "sum" => self.of_lines(|x| x.iter().fold(0.0, |s, x| s + x))?,
            "sumsq" => self.of_lines(|x| x.iter().fold(0.0, |s, x| s + x * x))?,
            "position" => c.block(c.out)?[0].clone().take(self.y.cells()).map(|k| k as f64).collect(),
            "causal_inf" => self.causal(f64::NEG_INFINITY)?,
            "causal_zero" => self.causal(0.0)?,
            "mul" => self.zip(|a, b| a * b)?,
            "add" => self.zip(|a, b| a + b)?,
            "sub" => self.zip(|a, b| a - b)?,
            "div" => self.zip(|a, b| a / b)?,
            // here no cell is NaN
            "maximum" => self.zip(f64::max)?,
            "minimum" => self.zip(f64::min)?,
            "clamp_min" => self.each_by(f64::max)?,
            "clamp_max" => self.each_by(f64::min)?,
            "scale" => self.each_by(|x, by| x * by)?,
            "offset" => self.each_by(|x, by| x + by)?,
            "sqrt" => self.each(f64::sqrt)?,
            "silu" => self.each(|x| x / (1.0 + (-x).exp()))?,
            "exp" => self.each(f64::exp)?,
            "log" => self.each(f64::ln)?,
            "reciprocal" => self.each(f64::recip)?,
            "erf" => self.each(moonlet_runtime::erf)?,
            "cos" => self.each(f64::cos)?,
            "sin" => self.each(f64::sin)?,
            "convert" => self.each(|x| x)?,
            "rmsnorm_apply" => {
                let (n, eps) = (c.inputs[0].ty.axes.iter().find(|a| Ok(&a.name) == c.op.axis("over")).and_then(|a| a.size.actual()).unwrap() as f64, c.op.decimal("eps")?);
                self.over(0, &self.y.axes)?.iter().zip(self.over(1, &self.y.axes)?).map(|(x, s)| x / (s / n + eps).sqrt()).collect()
            }
            "softmax" => self.line("over", |x| {
                let largest = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum = x.iter().fold(0.0, |s, v| s + (v - largest).exp());
                x.iter().map(|v| (v - largest).exp() / sum).collect()
            })?,
            "rmsnorm" => {
                let eps = c.op.decimal("eps")?;
                self.line("over", |x| {
                    let size = (x.iter().fold(0.0, |s, v| s + v * v) / x.len() as f64 + eps).sqrt();
                    x.iter().map(|v| v / size).collect()
                })?
            }
            "rotate_half" => self.line("axis", |x| x[x.len() / 2..].iter().map(|v| -v).chain(x[..x.len() / 2].iter().copied()).collect())?,
            "lookup" => self.lookup()?,
            "update" => self.update()?,
            "join" => self.join()?,
            other => unreachable!("{other}"),
        };
        Ok((made, vec![]))
    }

    /// The cells of operand k for loops over some axes.
    fn over(&self, k: usize, axes: &[Along]) -> Cells {
        Ok(self.memory.cells(&self.x[k].over(axes)?))
    }

    /// The axes of the result, and then those of `last`, which are taken from the first operand.
    fn with(&self, last: &[Name]) -> Vec<Along> {
        let first = self.y.axes.iter().filter(|a| !last.contains(&a.name)).cloned();
        first.chain(last.iter().map(|n| self.x[0].axes.iter().find(|a| a.name == *n).unwrap().clone())).collect()
    }

    /// Where the cells of the result are in a value whose axes are in the order of `axes`.
    fn places(&self, axes: impl IntoIterator<Item = Along>) -> Result<Vec<usize>, Reason> {
        Ok(View::whole(Buffer(0), axes.into_iter().map(|a| (a.name, a.size))).over(&self.y.axes)?.places())
    }

    fn each(&self, f: impl Fn(f64) -> f64) -> Cells {
        Ok(self.over(0, &self.y.axes)?.into_iter().map(f).collect())
    }

    fn each_by(&self, f: impl Fn(f64, f64) -> f64) -> Cells {
        let by = self.c.op.decimal("by")?;
        self.each(|x| f(x, by))
    }

    fn zip(&self, f: impl Fn(f64, f64) -> f64) -> Cells {
        Ok(self.over(0, &self.y.axes)?.into_iter().zip(self.over(1, &self.y.axes)?).map(|(a, b)| f(a, b)).collect())
    }

    /// One cell of each line along `over`.
    fn of_lines(&self, f: impl Fn(&[f64]) -> f64) -> Cells {
        let axes = self.with(std::slice::from_ref(self.c.op.axis("over")?));
        let (n, x) = (axes.last().unwrap().size, self.over(0, &axes)?);
        // no `chunks`: a device that has only padding there has lines of 0 cells
        Ok((0..self.y.cells()).map(|k| f(&x[k * n..(k + 1) * n])).collect())
    }

    /// A line of each line along the axis in this attribute.
    fn line(&self, axis: &str, f: impl Fn(&[f64]) -> Vec<f64>) -> Cells {
        let axes = self.with(std::slice::from_ref(self.c.op.axis(axis)?));
        let cells: Vec<f64> = self.over(0, &axes)?.chunks(axes.last().unwrap().size).flat_map(f).collect();
        Ok(self.places(axes)?.into_iter().map(|p| cells[p]).collect())
    }

    fn causal(&self, outside: f64) -> Cells {
        let axes = &self.y.axes;
        let cells = self.over(0, axes)?.into_iter().zip(self.over(1, axes)?).zip(self.over(2, axes)?);
        Ok(cells.map(|((s, pos), t)| if t <= pos { s } else { outside }).collect())
    }

    fn topk(&self) -> Result<(Vec<f64>, Vec<f64>), Reason> {
        let (new, k) = self.c.op.new_axis("k")?;
        // `with` also gives the new axis, which the operand does not have
        let axes: Vec<Along> = self.with(std::slice::from_ref(self.c.op.axis("over")?)).into_iter().filter(|a| a.name != *new).collect();
        let largest = |x: &[f64]| {
            let mut x: Vec<(usize, f64)> = x.iter().copied().enumerate().collect();
            x.sort_by(|a, b| b.1.total_cmp(&a.1));
            x.truncate(k);
            x
        };
        let cells: Vec<(usize, f64)> = self.over(0, &axes)?.chunks(axes.last().unwrap().size).flat_map(largest).collect();
        let (last, first): (Vec<Along>, Vec<Along>) = self.y.axes.iter().cloned().partition(|a| a.name == *new);
        let places = self.places(first.into_iter().chain(last))?;
        Ok((places.iter().map(|p| cells[*p].1).collect(), places.iter().map(|p| cells[*p].0 as f64).collect()))
    }

    fn lookup(&self) -> Cells {
        let (c, x) = (self.c, self.x);
        let axis = c.op.axis("axis")?;
        let at = x[0].axes.iter().position(|a| a.name == *axis).unwrap();
        // the number of the first row that is here
        let first = c.block(&c.inputs[0].ty)?[at].start + c.reads(&c.op.operands()[0])?[at].start;
        let row = x[0].axes[at].clone();
        let mut table = x[0].clone();
        table.axes.remove(at);
        let (table, ids) = (table.over(&self.y.axes)?.places(), self.over(1, &self.y.axes)?);
        let all = self.memory.1[x[0].buffer.0 as usize].as_ref().unwrap();
        Ok(table.iter().zip(ids).map(|(p, id)| (id as usize).checked_sub(first).filter(|r| *r < row.size).map_or(0.0, |r| all[p + r * row.step])).collect())
    }

    fn update(&self) -> Cells {
        let (c, y) = (self.c, self.y);
        let axis = c.op.axis("axis")?;
        let mut made = self.over(0, &y.axes)?;
        let at = y.axes.iter().position(|a| a.name == *axis).unwrap();
        let (first, held) = (c.block(c.out)?[at].start, y.axes[at].size);
        // for each number, the cells that take its place, in the order of those of a row
        let rest = || y.axes.iter().filter(|a| a.name != *axis).cloned();
        let new = self.over(2, &self.x[1].axes.iter().cloned().chain(rest()).collect::<Vec<_>>())?;
        let places = self.in_rows(axis)?;
        let n = places.len() / held;
        for (id, cells) in self.memory.cells(&self.x[1]).into_iter().zip(new.chunks(n)) {
            if let Some(r) = (id as usize).checked_sub(first).filter(|r| *r < held) {
                places[r * n..].iter().zip(cells).for_each(|(p, x)| made[*p] = *x);
            }
        }
        Ok(made)
    }

    fn join(&self) -> Cells {
        let Attr::Join { from, to } = self.c.op.attr("")? else { unreachable!("the attribute of a join") };
        let mut cells = vec![];
        for (k, axis) in from.iter().enumerate() {
            let own = self.x[k].axes.iter().find(|a| a.name == *axis).unwrap().clone();
            let rest = self.y.axes.iter().filter(|a| a.name != *to).cloned();
            cells.extend(self.over(k, &[own].into_iter().chain(rest).collect::<Vec<_>>())?);
        }
        let mut made = vec![0.0; self.y.cells()];
        self.in_rows(to)?.into_iter().zip(cells).for_each(|(p, x)| made[p] = x);
        Ok(made)
    }

    /// The places of the cells of the result, one entry of `axis` after the other.
    fn in_rows(&self, axis: &Name) -> Result<Vec<usize>, Reason> {
        let (rows, rest): (Vec<Along>, Vec<Along>) = self.y.axes.iter().cloned().partition(|a| a.name == *axis);
        Ok(View::whole(Buffer(0), self.y.axes.iter().map(|a| (a.name.clone(), a.size))).over(&[rows, rest].concat())?.places())
    }
}

/// Those that only need the standard instructions.
fn systems() -> Vec<PathBuf> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let folders = ["tools/tests/cases", "compiler/compile/tests/systems", "moonlet/tests/corpus/valid", "moonlet/tests/corpus/sections"];
    let files = folders.iter().flat_map(|f| std::fs::read_dir(crates.join(f)).unwrap()).map(|e| e.unwrap().path());
    let mut all: Vec<_> = files.filter(|p| s(p).ends_with(".system.moonlet") && !s(p).ends_with("ops-innet.system.moonlet")).collect();
    all.sort();
    assert!(all.len() > 40, "{}", all.len());
    all
}

/// Whole numbers are rows of a table. An axis with an upper bound gets `n` entries, or as many as it can have.
fn given(dir: &Path, text: &str, n: usize) -> PathBuf {
    let (folder, mut random) = (dir.join("inputs"), Random(1));
    for section in SystemFile::parse("test", text).unwrap().sections {
        for p in &section.program.instrs {
            let Some(moonlet::Loaded { source, ty, .. }) = p.instr.loaded() else { continue };
            let ty = &ty;
            let format = Format::new(ty, standard_codec(&*ty.elem.dtype).unwrap());
            let whole = ty.elem.dtype.precision() == moonlet::dtype::Precision::Integer;
            let mut cell = || if whole { (random.number().abs() * 4.0).floor() } else { random.number() };
            let size = |s: &Size| match s {
                Size::Exact(n) => *n,
                Size::UpTo(max) => n.min(*max),
                _ => panic!("the inputs have no padding"),
            };
            let shape: Vec<usize> = ty.axes.iter().map(|a| size(&a.size)).collect();
            let x = format.round(Tensor::new(shape.clone(), (0..shape.iter().product()).map(|_| cell()).collect())).unwrap();
            let folder = section.name().map_or(folder.clone(), |n| folder.join(n.as_str()));
            std::fs::create_dir_all(&folder).unwrap();
            let file = folder.join(format!("{source}.npy"));
            // several lines can each read one entry of an input
            if !file.exists() {
                npy::write(&file, &x, &format).unwrap();
            }
        }
    }
    folder
}

/// By device, line, and number of the result.
type Made = std::collections::BTreeMap<(usize, usize, usize), Tensor>;

struct Keep<'a>(usize, &'a Mutex<Made>);

impl Watch for Keep<'_> {
    fn before(&mut self, _: usize) {}
    fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason> {
        self.1.lock().unwrap().extend(made.iter().enumerate().map(|(k, x)| ((self.0, line, k), x.clone())));
        Ok(())
    }
}

/// Both devices run a system. The values of every line are the same bits, also in the padded cells, and so are the results.
fn same(dir: &Path, text: &str, device: &Strict, n: usize) -> Result<(), String> {
    let inputs = given(dir, text, n);
    let parts = Parts::read("test", &moonlet_split::split(text).unwrap()).unwrap();
    let parts = parts.with_sizes(&parts.sizes(&inputs).unwrap()).unwrap();
    let programs: Vec<_> = parts.devices.into_iter().map(|d| d.program).collect();
    let run = |device: &(dyn Device + Sync), made: &Mutex<Made>| run_watched(&programs, device, &inputs, |_, net| net, |d| Keep(d, made)).into_iter().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string());
    let [a, b] = [(); 2].map(|_| Mutex::new(Made::new()));
    let (want, found) = (run(&Cpu, &a)?, run(device, &b)?);
    let (a, b) = (a.into_inner().unwrap(), b.into_inner().unwrap());
    if let Some((at, x)) = a.iter().find(|(at, x)| b.get(at).is_none_or(|y| !x.same_bits(y))) {
        return Err(format!("(device, line, result) {at:?}: {x:?}\nis not\n{:?}", b.get(at)));
    }
    assert_eq!(a.len(), b.len());
    let same = want.iter().zip(&found).all(|(a, b)| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.same_bits(b)));
    if same { Ok(()) } else { Err(format!("{want:?}\nis not\n{found:?}")) }
}

#[test_case(true; "that takes cells apart from each other")]
#[test_case(false; "that takes only neighbours")]
fn a_device_with_memory_of_its_own(strided: bool) {
    let dir = folder(&this_test());
    let wrong = |(k, p): (usize, &PathBuf)| {
        let dir = dir.join(k.to_string());
        std::fs::create_dir(&dir).unwrap();
        let (text, device) = (std::fs::read_to_string(p).unwrap(), Strict::new(strided));
        let returned = SystemFile::parse("test", &text).unwrap().sections.iter().map(|s| s.returns.len()).max().unwrap();
        device.returned.store(returned, Ordering::Relaxed);
        same(&dir, &text, &device, 5).err().map(|e| format!("{}: {e}", p.display()))
    };
    let wrong: Vec<_> = systems().iter().enumerate().filter_map(wrong).collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// Heads are taken apart and put together again.
const ATTENTION: &str = "f(x : {t:3, h:8}, wq : {h, q:8}, wk : {h, k:8}, wv : {h, v:8}, wo : {o:8, y:5}):
  q = unflatten(x *[h] wq, q -> head:4, hd)
  k = rename(unflatten(x *[h] wk, k -> head, hd), t -> s)
  v = rename(unflatten(x *[h] wv, v -> head, hd), t -> s)
  a = softmax(q *[hd] k, over=s)
  return flatten(a *[s] v, head, hd -> o) *[o] wo
";
/// The axes that are put together are not neighbours.
const MOVES: &str = "f(x : {t:3, h:12}):
  y = unflatten(x, h -> a:2, b:3, c)
  return flatten(silu(y), a, c -> d)
";
const HEADS: &str = "f(x : {t:3, head:4, hd:2}):
  return flatten(silu(x), head, hd -> h)
";
const APART: &str = "f(x : {t:3, h:14}, w : {head:7, hd:2}):
  return unflatten(x, h -> head, hd) *[head, hd] w
";
/// One entry of an axis in the middle.
const ENTRY: &str = "f(x : {t:8, a:3, h:4}):
  y = unflatten(x, t -> j, r:2)[r=1]
  return silu(y[a=2]) + y[a=0]
";

/// An axis with an upper bound, that stays in the result.
const BOUND: &str = "dim t: ..10, h:4

f(x : {t, h}, y : {t, h}, w : {h, o:3}):
  a = silu(silu(x) + y) *[h] w
  return softmax(a, over=o) + a
";

/// A compiled model. With 3 chips, heads are padded.
#[test_case(ATTENTION, 2, "wq.q, wk.k, wv.v, wo.o"; "heads")]
#[test_case(ATTENTION, 2, "h"; "a sum over the chips")]
#[test_case(MOVES, 2, "t"; "axes that are not neighbours, with padding")]
#[test_case(MOVES, 2, "h"; "axes that are not neighbours")]
#[test_case(HEADS, 3, "head"; "put together with padding")]
#[test_case(APART, 4, "h"; "taken apart with padding")]
#[test_case(ENTRY, 3, "h"; "one entry, with padding")]
fn compiled(model: &str, chips: usize, axis: &str) {
    let dir = folder(&this_test());
    same_on_both(&dir, &compile(&dir, model, chips, axis), 5);
}

/// Two rows are written, and a table in pieces of the axis of the rows, or of the other one.
const WRITTEN: &str = "f(c : {ctx:7, h:4}, i : {n:1} i32, k : {n, h}, j : {m:1} i32, l : {m, h}):
  return silu(silu(c[ctx=i <- k])[ctx=j <- l])
";

#[test_case("ctx"; "over the rows")]
#[test_case("h"; "over the other axis")]
fn rows_that_are_written(axis: &str) {
    let dir = folder(&this_test());
    let text = compile(&dir, WRITTEN, 2, axis);
    assert_eq!(text.matches(": update ").count(), 2, "{text}");
    same_on_both(&dir, &text, 5);
}

/// If nobody reads the old table later, the new one takes its place, and only the rows have to be written.
#[test_case("y", "", 3; "nobody reads the old one")]
#[test_case("z", "  chip:e2: add y[t, h], x[t, h] → z : {t:3, h:4} f32 ^  after(chip:e1, chip:ld1)\n", 4; "the old one is read later")]
fn the_place_of_a_table(returned: &str, more: &str, places: usize) {
    let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {{t:3, h:4}} f32 ^
  chip:ld2: load i ← ext → i : {{n:1}} i32 ^
  chip:ld3: load k ← ext → k : {{n:1, h:4}} f32 ^
  chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : {{t:3, h:4}} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)\n{more}  return {returned}\n");
    let device = Strict::new(false);
    same(&folder(&this_test()), &text, &device, 5).unwrap_or_else(|e| panic!("{text}\n{e}"));
    assert_eq!(device.made.load(Ordering::Relaxed), places, "{text}");
}

/// Counts the results of `update` that are where the table was, or never lets them be there.
struct Places {
    over: bool,
    same: AtomicUsize,
}

impl Backend for Places {
    fn name(&self) -> &str {
        "places"
    }
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        Backend::supports(&Cpu, c)
    }
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        Cpu.run(c, inputs)
    }
    fn run_reusing_inputs(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        if !self.over {
            return self.run_multi_output(c, &inputs.iter().collect::<Vec<_>>());
        }
        let place = inputs[0].data().as_ptr();
        let made = Cpu.run_reusing_inputs(c, inputs)?;
        self.same.fetch_add((c.op.mnemonic() == "update" && made[0].data().as_ptr() == place) as usize, Ordering::Relaxed);
        Ok(made)
    }
}

/// The CPU backend does the same with a table that nobody reads later. Everything else gets a copy, and the results do not change.
#[test_case("chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)", "y", 1; "nobody reads the old one")]
#[test_case("chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e2: sub y[t, h], x[t, h] → z : T ^  after(chip:e1, chip:ld1)", "z", 0; "the old one is read later")]
#[test_case("chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)", "x", 0; "the old one is returned")]
#[test_case("chip:e0: rename x[t, h] t→s → r : {s:3, h:4} f32 ^  after(chip:ld1)
  chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : T ^  after(chip:e0, chip:ld1, chip:ld2, chip:ld3)
  chip:m1: matmul y[t, h], r[s, h] contract=h → z : {t:3, s:3} f32 ^  after(chip:e0, chip:e1)", "z", 0; "the same cells under another name are read later")]
#[test_case("chip:e1: update x[t, h], i[n], k[n, h] axis=t → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e2: update y[t, h], i[n], k[n, h] axis=t → z : T ^  after(chip:e1, chip:ld2, chip:ld3)", "z", 2; "one after the other")]
#[test_case("chip:lp1: loop j:3 carry a=x → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:e1@j: silu a[t, h] → b@j : T ^
    chip:e2@j: update b@j[t, h], i[n], k[n, h] axis=t → c@j : T ^  after(chip:e1@j)
    yield c@j
  chip:e3: sub y[t, h], x[t, h] → z : T ^  after(chip:lp1, chip:ld1)", "z", 3; "made in every round")]
#[test_case("chip:lp1: loop j:3 carry a=x → y : T ^  after(chip:ld1, chip:ld2, chip:ld3)
    chip:e2@j: update a[t, h], i[n], k[n, h] axis=t → c@j : T ^
    yield c@j
  chip:e3: sub y[t, h], x[t, h] → z : T ^  after(chip:lp1, chip:ld1)", "z", 2; "carried, and the first one is read later")]
fn a_table_of_the_cpu(lines: &str, returned: &str, places: usize) {
    let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {{t:3, h:4}} f32 ^\n  chip:ld2: load i ← ext → i : {{n:1}} i32 ^\n  chip:ld3: load k ← ext → k : {{n:1, h:4}} f32 ^
  {}\n  return {returned}\n", lines.replace(" T ", " {t:3, h:4} f32 "));
    let inputs = given(&folder(&this_test()), &text, 5);
    let programs: Vec<_> = Parts::read("test", &moonlet_split::split(&text).unwrap()).unwrap().devices.into_iter().map(|d| d.program).collect();
    // what looks at the values would share their cells
    let run = |over| {
        let backend = Places { over, same: AtomicUsize::new(0) };
        let made = run_watched(&programs, &backend, &inputs, |_, net| net, |_| ()).remove(0).unwrap_or_else(|e| panic!("{text}\n{e}")).remove(0);
        (made, backend.same.into_inner())
    };
    let ((want, _), (found, same)) = (run(false), run(true));
    assert!(want.same_bits(&found), "{text}\n{want:?}\nis not\n{found:?}");
    assert_eq!(same, places, "{text}");
}

/// The size is found when the run starts: 1 entry, which leaves most chips with nothing but padding, some that do not divide, and some that do.
#[test_case(BOUND, "x.t, y.t"; "divided")]
#[test_case(BOUND, "h"; "another axis is divided")]
fn an_upper_bound(model: &str, axis: &str) {
    let dir = folder(&this_test());
    let text = compile(&dir, model, 4, axis);
    assert!(text.contains("t:..10"), "{text}");
    for n in [1, 6, 8, 10] {
        let dir = dir.join(n.to_string());
        std::fs::create_dir(&dir).unwrap();
        same_on_both(&dir, &text, n);
    }
}

/// A device that takes cells apart from each other, and one that does not.
fn same_on_both(dir: &Path, text: &str, n: usize) {
    for strided in [true, false] {
        let dir = dir.join(strided.to_string());
        std::fs::create_dir(&dir).unwrap();
        same(&dir, text, &Strict::new(strided), n).unwrap_or_else(|e| panic!("{n}: {text}\n{e}"));
    }
}

fn compile(dir: &Path, model: &str, chips: usize, axis: &str) -> String {
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    write("m.logical.moonlet", model);
    write("t.topo.moonlet", &format!("level chip device\nlevel node = chip × {chips}  nvswitch bw=900\n"));
    write("p.place.moonlet", &format!("place f on G:\n  chip: {axis}\n"));
    let out = dir.join("s.system.moonlet");
    let (code, _, err) = compiles(&dir.join("p.place.moonlet"), &["-o", s(&out)]);
    assert_eq!(code, 0, "{err}");
    std::fs::read_to_string(out).unwrap()
}

/// Which places are used again. `lines` are for one device that has x, and `places` are those that it needs.
#[test_case("y ← silu x[t, h]; z ← silu y[t, h]", "z", 1; "nobody reads the operand later")]
#[test_case("y ← mul x[t, h], x[t, h]", "y", 1; "both operands are the same value")]
#[test_case("y ← silu x[t, h]; z ← silu y[t, h]; w ← mul z[t, h], y[t, h]", "w", 2; "a value that is read later")]
#[test_case("y ← silu x[t, h]; z ← silu y[t, h]", "y", 2; "the returned value")]
#[test_case("r:s,h ← rename x[t, h] t→s; y:s,h ← silu r[s, h]; z ← silu x[t, h]", "z", 2; "the same cells under another name that is read later")]
#[test_case("r:s,h ← rename x[t, h] t→s; y:s,h ← silu r[s, h]", "x", 2; "the same cells under another name that is returned")]
#[test_case("p:h ← select x[t, h] axis=t index=0; q:h ← silu p[h]; z ← add x[t, h], q[h]", "z", 2; "a part of a value that is read later")]
#[test_case("p:h ← select x[t, h] axis=t index=1; q:h ← silu p[h]", "q", 1; "a part of a value that nobody reads later")]
#[test_case("p:h ← select x[t, h] axis=t index=1; y ← add x[t, h], p[h]", "y", 2; "a part that the same line reads")]
#[test_case("p:h ← select x[t, h] axis=t index=1; y:h,t ← add p[h], x[t, h]", "y", 2; "a part that the same line reads first")]
#[test_case("y ← convert x[t, h] to=bf16", "y", 2; "another element type")]
#[test_case("p:h ← select x[t, h] axis=t index=1; q:h ← silu p[h]; y:h,t ← add q[h], x[t, h]", "y", 3; "another shape, and another order of the axes")]
fn places_that_are_used_again(lines: &str, returned: &str, places: usize) {
    let mut text = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:3, h:4} f32 ^\n".to_string();
    let mut makers = vec![("x".to_string(), "chip:ld1".to_string())];
    for (k, line) in lines.split("; ").enumerate() {
        let (out, op) = line.split_once(" ← ").unwrap();
        let (name, axes) = out.split_once(':').unwrap_or((out, "t,h"));
        let axes: Vec<_> = axes.split(',').map(|a| format!("{a}:{}", if a == "h" { 4 } else { 3 })).collect();
        let elem = if op.contains("bf16") { "bf16" } else { "f32" };
        let mut after: Vec<_> = makers.iter().filter(|(v, _)| op.contains(&format!("{v}["))).map(|(_, id)| id.clone()).collect();
        after.dedup();
        let id = format!("chip:e{k}");
        text += &format!("  {id}: {} → {name} : {{{}}} {elem} ^  after({})\n", op.replace(" to=bf16", ""), axes.join(", "), after.join(", "));
        makers.push((name.to_string(), id));
    }
    text += &format!("  return {returned}\n");
    let dir = folder(&this_test());
    let device = Strict::new(false);
    same(&dir, &text, &device, 5).unwrap_or_else(|e| panic!("{text}\n{e}"));
    assert_eq!(device.made.load(Ordering::Relaxed), places, "{text}");
}
