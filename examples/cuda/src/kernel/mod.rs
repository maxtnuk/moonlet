//! What `kernels.json` says. The README in `kernels` describes it.
//!
//! `words` has the words of a description, `check` refuses one that does not say enough, and `loops` turns the axes of an instruction into
//! the loops of a kernel. Nothing here needs a GPU.

mod check;
mod loops;
mod words;

pub use loops::{Axes, Loop, Loops, Shape};
pub use words::{Arg, At, Grid, Of, Over, Rows, Type, Value};

use moonlet::error::OpError;
use moonlet::Op;
use moonlet_runtime::View;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("{}: {error}", .file.display())]
    Io { file: PathBuf, error: std::io::Error },
    #[error("{}: {error}", .file.display())]
    Json { file: PathBuf, error: serde_json::Error },
    #[error("{}: format {found}, but this program reads format 1", .file.display())]
    Format { file: PathBuf, found: u32 },
    #[error("the kernel '{kernel}': {text}")]
    Kernel { kernel: String, text: String },
}

/// One compiled function and how it is called.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kernel {
    pub name: String,
    pub file: String,
    pub entry: String,
    pub arch: u32,
    pub instruction: String,
    /// The element types of `x0`, `x1`, …, of `y`, and of `y1`, … if there are more results.
    pub types: BTreeMap<String, String>,
    /// The loops, and the axes that they go over.
    pub loops: BTreeMap<At, Over>,
    /// A loop behind whose cells zeros can follow without another result.
    pub zeros: Option<At>,
    pub args: Vec<Arg>,
    #[serde(default)]
    pub needs: BTreeMap<Value, i64>,
    pub grid: Vec<Grid>,
    pub block: [u32; 3],
    pub warps: u32,
    #[serde(default)]
    pub shared: u32,
    /// The operands whose place the result can take.
    #[serde(default)]
    pub over: Vec<usize>,
    /// The operand whose cells the result has before the kernel starts. The kernel does not get it.
    pub keeps: Option<usize>,
    pub rows: Option<Rows>,
}

impl Kernel {
    /// Reads `kernels.json` of a folder.
    pub fn read(folder: &Path) -> Result<Vec<Kernel>, KernelError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct All {
            format: u32,
            kernels: Vec<Kernel>,
        }
        let file = folder.join("kernels.json");
        let text = std::fs::read_to_string(&file).map_err(|error| KernelError::Io { file: file.clone(), error })?;
        let all: All = serde_json::from_str(&text).map_err(|error| KernelError::Json { file: file.clone(), error })?;
        if all.format != 1 {
            return Err(KernelError::Format { file, found: all.format });
        }
        all.kernels.iter().try_for_each(Kernel::check)?;
        // the device does this before it chooses one of them
        let other = |a: &Kernel| all.kernels.iter().any(|b| a.instruction == b.instruction && (a.keeps, &a.rows) != (b.keeps, &b.rows));
        if let Some(k) = all.kernels.iter().find(|k| other(k)) {
            return Err(k.error("another kernel for the same instruction has another `keeps` or `rows`"));
        }
        Ok(all.kernels)
    }

    /// Whether it computes this instruction with operands and results of these element types.
    pub fn computes(&self, instruction: &str, inputs: &[&str], results: &[&str]) -> bool {
        let of = (0..inputs.len()).map(Of::X).chain((0..results.len()).map(Of::Y));
        self.instruction == instruction
            && self.types.len() == inputs.len() + results.len()
            && of.zip(inputs.iter().chain(results)).all(|(of, t)| self.types.get(&format!("{of:?}")).is_some_and(|u| u == t))
    }

    /// How many operands it has.
    fn inputs(&self) -> usize {
        self.types.keys().filter(|k| k.starts_with('x')).count()
    }

    fn is_kept(&self, of: Of) -> bool {
        matches!(of, Of::X(k) if self.keeps == Some(k))
    }

    /// The operand itself, or the result if that has its cells.
    fn place_of(&self, of: Of) -> Of {
        if self.is_kept(of) { Of::Y(0) } else { of }
    }

    /// The operands and the results.
    pub fn all(&self) -> impl Iterator<Item = Of> + use<> {
        let inputs = self.inputs();
        (0..inputs).map(Of::X).chain((0..self.types.len() - inputs).map(Of::Y))
    }

    /// The loops for an instruction.
    pub fn shape(&self, op: &Op) -> Result<Shape, OpError> {
        let axes = |over: &Over| {
            Ok(match over {
                Over::Attr(key) => Axes::Named(op.axes(key)?.to_vec()),
                Over::In(these) => Axes::In(these.iter().map(|of| of.index(self.inputs())).collect::<BTreeSet<_>>().into_iter().collect()),
                Over::Rest => Axes::Rest,
            })
        };
        let line = |at: At| self.needs.get(&Value::Step(Of::Y(0), at)) == Some(&1);
        Ok(Shape { loops: self.loops.iter().map(|(at, over)| Ok((*at, (axes(over)?, line(*at))))).collect::<Result<_, OpError>>()? })
    }

    pub fn sizes_fit(&self, loops: &Loops) -> bool {
        self.args.iter().all(|a| if let Value::Size(at) = &a.value { loops.size(*at).is_multiple_of(a.multiple) } else { true })
            && self.needs.iter().all(|(v, n)| if let Value::Size(at) = v { loops.size(*at) as i64 == *n } else { true })
    }

    /// The loops with zeros behind the cells, if the kernel allows that.
    pub fn with_zeros(&self, mut loops: Loops) -> Option<Loops> {
        let at = self.zeros?;
        let Some(Over::In(these)) = self.loops.get(&at) else { return None };
        let has = |k: usize| usize::from(these.contains(&Of::X(k)));
        let l = loops.of.entry(at).or_insert_with(|| Loop { size: 1, steps: (0..self.types.len()).map(has).collect() });
        let size = self.args.iter().filter(|a| a.value == Value::Size(at)).map(|a| a.multiple).max().unwrap_or(1);
        l.size = l.size.next_multiple_of(size);
        Some(loops)
    }

    /// A place for a copy of an operand or of a result, in an order that the kernel can use, and how many cells it takes.
    pub fn near(&self, shape: &Shape, x: &[View], y: &[View], of: Of) -> (View, usize) {
        shape.near(x, y, of.index(x.len()), self.inner(of), self.multiple(of))
    }

    /// Whether it takes an instruction of these sizes when all cells are copied to where it needs them, and whether with zeros.
    pub fn takes(&self, shape: &Shape, x: &[View], y: &[View]) -> Option<bool> {
        let copies: Vec<View> = self.all().map(|of| self.near(shape, x, y, of).0).collect();
        let loops = || shape.loops(&copies[..x.len()], &copies[x.len()..]).ok();
        if self.sizes_fit(&loops()?) {
            return Some(false);
        }
        self.with_zeros(loops()?).filter(|l| self.sizes_fit(l)).map(|_| true)
    }

    /// Whether the cells of an operand, or of the result, are where the kernel can use them. `byte` is where the first one is.
    pub fn place_fits(&self, of: Of, loops: &Loops, inputs: usize, byte: impl Fn(&[usize]) -> usize) -> bool {
        let index = of.index(inputs);
        // a loop with one cell has no next one
        let needs = self.needs.iter().all(|(v, n)| !matches!(v, Value::Step(o, at) if *o == of && loops.of.contains_key(at) && loops.step(*at, index) as i64 != *n));
        let first = self.args.iter().filter(|a| a.value == Value::Cells(of)).map(|a| a.multiple).max().unwrap_or(1);
        // the kernel starts at another cell for every one of the loops that it does not have
        let far: Vec<usize> = loops.more.iter().map(|l| l.steps[index]).collect();
        let start = byte(&vec![0; far.len()]).is_multiple_of(first) && (0..far.len()).all(|k| (byte(&unit(far.len(), k, far[k])) - byte(&vec![0; far.len()])).is_multiple_of(first));
        needs && start && self.args.iter().all(|a| if let Value::Step(o, at) = a.value { o != of || loops.step(at, index).is_multiple_of(a.multiple) } else { true })
    }

    /// The loop whose cells have to follow each other in an operand, if there is one.
    pub fn inner(&self, of: Of) -> Option<At> {
        let of = self.place_of(of);
        let one = |(v, n): (&Value, &i64)| if let Value::Step(o, at) = v { (*o == of && *n == 1).then_some(*at) } else { None };
        self.needs.iter().find_map(one)
    }

    /// At how many cells the lines of a copy of an operand have to start, so that all steps fit and zeros have room behind the lines.
    pub fn multiple(&self, of: Of) -> usize {
        let of = self.place_of(of);
        let zeros = |at: At| self.zeros == Some(at) && self.inner(of) == Some(at);
        self.args.iter().filter(|a| matches!(a.value, Value::Step(o, _) if o == of) || matches!(a.value, Value::Size(at) if zeros(at))).map(|a| a.multiple).max().unwrap_or(1)
    }
}

/// `step` at place `k` and 0 elsewhere.
fn unit(len: usize, k: usize, step: usize) -> Vec<usize> {
    let mut all = vec![0; len];
    all[k] = step;
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use test_case::test_case;

    /// A kernel for `matmul` that works on 128 cells of `m` and `n`, and has `k` in lines in both operands.
    fn product() -> serde_json::Value {
        let ptr = |name: &str, value: &str| json!({ "name": name, "type": "ptr", "value": value, "multiple": 16 });
        let int = |value: &str, multiple: usize| json!({ "name": value, "type": "i32", "value": value, "multiple": multiple });
        json!({
            "name": "p", "file": "p.cubin", "entry": "p", "arch": 89, "instruction": "matmul", "types": { "x0": "bf16", "x1": "bf16", "y": "bf16" },
            "loops": { "m": "in x0 y", "n": "in x1 y", "k": "in x0 x1" }, "zeros": "k",
            "args": [ptr("a", "x0"), ptr("b", "x1"), ptr("c", "y"), int("size m", 1), int("size n", 1), int("size k", 16),
                int("step x0 m", 16), int("step x1 n", 16), int("step y m", 1)],
            "needs": { "step x0 k": 1, "step x1 k": 1, "step y n": 1 },
            "grid": [{ "loop": "m", "by": 128 }, { "loop": "n", "by": 128 }], "block": [256, 1, 1], "warps": 8
        })
    }

    fn kernel(change: impl Fn(&mut serde_json::Value)) -> Result<Kernel, String> {
        let mut k = product();
        change(&mut k);
        let k: Kernel = serde_json::from_value(k).map_err(|e| e.to_string())?;
        k.check().map_err(|e| e.to_string())?;
        Ok(k)
    }

    #[test_case(|k| k["loops"]["g"] = json!("rest") => "the kernel 'p': neither `args` nor `needs` has 'step x0 g', so the kernel may expect something that is not said"; "a loop that no argument mentions")]
    #[test_case(|k| drop(k["loops"].as_object_mut().unwrap().remove("n")) => "the kernel 'p': `loops` does not say which axes the loop n goes over"; "a loop without axes")]
    #[test_case(|k| k["loops"]["n"] = json!("in x0 y") => "the kernel 'p': the axes of the loop m are those of an operand or a result that there is not, or also those of another loop"; "two loops for the same axes")]
    #[test_case(|k| k["zeros"] = json!("n") => "the kernel 'p': `zeros` needs a loop 'in' operands but not y, whose cells are lines in all of them"; "zeros in the result")]
    #[test_case(|k| k["types"]["x3"] = json!("f32") => "the kernel 'p': `types` needs x0, x1, … without a gap, and y, and then y1, … if there are more results"; "a gap in the operands")]
    #[test_case(|k| k["types"]["y2"] = json!("i32") => "the kernel 'p': `types` needs x0, x1, … without a gap, and y, and then y1, … if there are more results"; "a gap in the results")]
    #[test_case(|k| (k["types"]["y1"], k["loops"]["m"]) = (json!("i32"), json!("in x0 y y1")) => "the kernel 'p': neither `args` nor `needs` has 'step y1 m', so the kernel may expect something that is not said"; "a second result that nobody mentions")]
    #[test_case(|k| k["args"][2]["value"] = json!("y1") => "the kernel 'p': there is no operand or result y1"; "no such result")]
    #[test_case(|k| k["args"][2]["value"] = json!("y0") => "'y0' is not the value of an argument"; "a second name for the first result")]
    #[test_case(|k| k["args"][0]["value"] = json!("x7") => "the kernel 'p': there is no operand or result x7"; "no such operand")]
    #[test_case(|k| k["args"][0]["value"] = json!("sise m") => "'sise m' is not the value of an argument"; "a value that nobody knows")]
    #[test_case(|k| k["args"][0]["type"] = json!("i32") => "the kernel 'p': the type or `multiple` of 'a' does not fit its value"; "an address in 32 bits")]
    #[test_case(|k| (k["args"][0]["type"], k["args"][0]["value"]) = (json!("i32"), json!("wrong")) => "the kernel 'p': the type or `multiple` of 'a' does not fit its value"; "what is wrong is said at an address")]
    #[test_case(|k| k["block"][0] = json!(128) => "the kernel 'p': `block` is not 32 threads for each of the `warps`"; "threads and warps")]
    #[test_case(|k| drop(k["needs"].as_object_mut().unwrap().remove("step x1 k")) => "the kernel 'p': neither `args` nor `needs` has 'step x1 k', so the kernel may expect something that is not said"; "a step that nobody mentions")]
    #[test_case(|k| k["args"][3]["value"] = json!("null") => "the kernel 'p': it does not get the size of the loop m, and does not start once for each of its cells"; "it would write behind the end")]
    #[test_case(|k| k["args"][5]["value"] = json!("null") => "the kernel 'p': it does not get the size of the loop k, and does not start once for each of its cells"; "a sum without an end")]
    #[test_case(|k| k["over"] = json!([2]) => "the kernel 'p': `over` names an operand that there is not"; "over nothing")]
    #[test_case(|k| k["keeps"] = json!(2) => "the kernel 'p': `keeps` or `rows` names an operand that there is not"; "keeps nothing")]
    #[test_case(|k| k["rows"] = json!({ "operand": 5, "of": "y", "axis": "axis" }) => "the kernel 'p': `keeps` or `rows` names an operand that there is not"; "numbers in nothing")]
    #[test_case(|k| k["rows"] = json!({ "operand": 1, "of": "x2", "axis": "axis" }) => "the kernel 'p': `keeps` or `rows` names an operand that there is not"; "rows of nothing")]
    #[test_case(|k| k["rows"] = json!({ "operand": 1, "of": "z", "axis": "axis" }) => "'z' is not an operand, such as x0, and not y"; "rows of a word")]
    #[test_case(|k| k["args"][6]["value"] = json!("first x2 axis") => "the kernel 'p': there is no operand or result x2"; "the first cell of nothing")]
    #[test_case(|k| k["args"][6]["value"] = json!("count x2 over") => "the kernel 'p': there is no operand or result x2"; "the size of nothing")]
    #[test_case(|k| k["keeps"] = json!(0) => "the kernel 'p': the result has the cells that it `keeps` already, so 'Cells(x0)' says nothing"; "a kept operand that is read")]
    #[test_case(|k| (k["loops"]["n"], k["needs"]["step x0 n"], k["args"][5]["value"]) = (json!("attr axis"), json!(0), json!("first y axis")) => "the kernel 'p': the type or `multiple` of 'size k' does not fit its value"; "a first cell with a multiple")]
    #[test_case(|k| (k["loops"]["n"], k["needs"]["step x0 n"], k["args"][6]["value"], k["args"][6]["multiple"]) = (json!("attr axis"), json!(0), json!("first y axis"), json!(1)) => "the kernel 'p': the loop of a `first` can only be the first of the `grid`"; "a first cell that would move")]
    #[test_case(|k| k["speed"] = json!(1) => "unknown field `speed`"; "an unknown word")]
    fn checked(change: fn(&mut serde_json::Value)) -> String {
        kernel(change).map_or_else(|e| e.split(", expected").next().unwrap_or("").to_string(), |_| "ok".to_string())
    }

    fn loops(k: usize, m: [usize; 3], n: [usize; 3]) -> Loops {
        let l = |size, steps: [usize; 3]| Loop { size, steps: steps.to_vec() };
        Loops { of: [(At('k'), l(k, [1, 1, 0])), (At('m'), l(5, m)), (At('n'), l(7, n))].into(), more: vec![] }
    }

    #[test]
    fn what_a_kernel_can_use() {
        let k = kernel(|_| ()).unwrap();
        assert!(k.sizes_fit(&loops(32, [32, 0, 7], [0, 32, 1])) && !k.sizes_fit(&loops(33, [48, 0, 7], [0, 48, 1])));
        let fits = |of, l: &Loops, first: usize| k.place_fits(of, l, 2, |more| (first + more.iter().sum::<usize>()) * 2);
        let good = loops(32, [32, 0, 7], [0, 32, 1]);
        assert!(fits(Of::X(0), &good, 8) && !fits(Of::X(0), &good, 4), "an address that is no multiple of 16 bytes");
        assert!(!fits(Of::X(0), &loops(32, [40, 0, 7], [0, 32, 1]), 0), "a step that is no multiple of 16 cells");
        assert!(fits(Of::Y(0), &good, 0) && !fits(Of::Y(0), &loops(32, [32, 0, 1], [0, 32, 5]), 0), "the cells of y are not in lines");
        // it starts again at another cell, which has to fit as well
        let more = |step| Loops { more: vec![Loop { size: 2, steps: vec![step, 0, 0] }], ..loops(32, [32, 0, 7], [0, 32, 1]) };
        assert!(fits(Of::X(0), &more(8), 0) && !fits(Of::X(0), &more(4), 0));
    }

    /// Attributes and sizes that were constants when the kernel was compiled.
    #[test]
    fn loops_for_an_instruction() {
        let k = kernel(|k| k["needs"]["size n"] = json!(64)).unwrap();
        assert!(k.sizes_fit(&loops(32, [32, 0, 7], [0, 32, 1])) == (7 == 64));
        let op: Op = "softmax x[a, b] over=b".parse().unwrap();
        let s = kernel(|k| k["loops"]["m"] = json!("attr over")).map(|k| k.shape(&op).unwrap());
        assert!(s.is_err(), "x1 can have the axis, and nobody says how far apart the cells are");
        let k = kernel(|k| (k["loops"]["m"], k["needs"]["step x1 m"]) = (json!("attr over"), json!(0))).unwrap();
        assert_eq!(k.shape(&op).unwrap().loops[&At('m')], (Axes::Named(vec![moonlet::Name::new("b").unwrap()]), false));
        assert!(k.shape(&"silu x[a]".parse().unwrap()).is_err());
    }

    #[test]
    fn zeros_behind_a_sum() {
        let k = kernel(|_| ()).unwrap();
        let size = |n| k.with_zeros(loops(n, [48, 0, 7], [0, 48, 1])).unwrap().of[&At('k')].size;
        assert_eq!((size(33), size(32), size(0)), (48, 32, 0));
        // a loop of one cell is not there
        assert_eq!(k.with_zeros(Loops::default()).unwrap().of[&At('k')], Loop { size: 16, steps: vec![1, 1, 0] });
        assert_eq!((k.multiple(Of::X(0)), k.multiple(Of::Y(0))), (16, 1));
        assert!(kernel(|k| k["zeros"] = json!(null)).unwrap().with_zeros(Loops::default()).is_none());
    }

    /// `update`: the result has the cells of `x0` before the kernel starts, so what is said about `y` holds for both.
    #[test]
    fn an_operand_that_is_kept() {
        let int = |value: &str| json!({ "name": value, "type": "i32", "value": value, "multiple": if value == "step y a" { 16 } else { 1 } });
        let k: Kernel = serde_json::from_value(json!({
            "name": "u", "file": "u.cubin", "entry": "u", "arch": 89, "instruction": "update", "types": { "x0": "f32", "x1": "i32", "x2": "f32", "y": "f32" },
            "loops": { "a": "attr axis", "i": "in x1 x2", "n": "rest" },
            "args": [int("size a"), int("size n"), int("first y axis"), int("step x1 i"), int("step x2 i"), int("step y a")],
            "needs": { "step x1 a": 0, "step x2 a": 0, "step x1 n": 0, "step x2 n": 1, "step y n": 1 },
            "grid": [{ "loop": "n", "by": 1024 }, { "loop": "i", "by": 1 }], "block": [128, 1, 1], "warps": 4, "keeps": 0
        })).unwrap();
        k.check().unwrap();
        for of in [Of::X(0), Of::Y(0)] {
            assert_eq!((k.inner(of), k.multiple(of)), (Some(At('n')), 16));
        }
        assert_eq!((k.inner(Of::X(2)), k.multiple(Of::X(2)), k.inner(Of::X(1))), (Some(At('n')), 1, None));
    }

    #[test]
    fn another_format() {
        let dir = std::env::temp_dir().join(format!("cuda-kernels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let read = |format: u32| {
            std::fs::write(dir.join("kernels.json"), json!({ "format": format, "kernels": [product()] }).to_string()).unwrap();
            Kernel::read(&dir).map(|k| k.len()).map_err(|e| e.to_string())
        };
        assert_eq!(read(1), Ok(1));
        assert!(read(2).unwrap_err().ends_with("format 2, but this program reads format 1"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
