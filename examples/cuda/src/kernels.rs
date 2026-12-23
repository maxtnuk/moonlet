//! What `kernels.json` says. See the README next to it.

use crate::loops::{At, Axes, Loop, Loops, Shape};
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct All {
    format: u32,
    kernels: Vec<Kernel>,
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

/// The cells of an operand are numbers of cells of another one, or of the result, along one axis. The kernel reads or writes there.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    pub operand: usize,
    pub of: Of,
    /// The attribute that names the axis.
    pub axis: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arg {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: Type,
    pub value: Value,
    #[serde(default = "one")]
    pub multiple: usize,
}

fn one() -> usize {
    1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Type {
    Ptr,
    I32,
    I64,
    F32,
}

impl Type {
    pub fn bytes(self) -> usize {
        match self {
            Type::Ptr | Type::I64 => 8,
            Type::I32 | Type::F32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    #[serde(rename = "loop")]
    pub at: At,
    pub by: usize,
}

impl At {
    fn parse(text: &str) -> Option<At> {
        let mut letters = text.chars();
        letters.next().filter(|c| c.is_ascii_lowercase() && letters.next().is_none()).map(At)
    }
}

impl<'de> Deserialize<'de> for At {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<At, D::Error> {
        let text = String::deserialize(d)?;
        At::parse(&text).ok_or_else(|| serde::de::Error::custom(format!("the loop '{text}' is not one small letter")))
    }
}

/// Which axes a loop goes over, before the instruction is known.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum Over {
    /// Those in this attribute.
    Attr(String),
    /// Those that exactly these have.
    In(Vec<Of>),
    Rest,
}

impl TryFrom<String> for Over {
    type Error = String;

    fn try_from(text: String) -> Result<Over, String> {
        let words: Vec<&str> = text.split(' ').collect();
        let over = match &words[..] {
            ["rest"] => Some(Over::Rest),
            ["attr", key] => Some(Over::Attr(key.to_string())),
            ["in", these @ ..] if !these.is_empty() => these.iter().map(|of| Of::parse(of)).collect::<Option<_>>().map(Over::In),
            _ => None,
        };
        over.ok_or_else(|| format!("'{text}' does not say which axes a loop goes over"))
    }
}

/// Where an argument comes from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(try_from = "String")]
pub enum Value {
    /// The first cell of an operand, or of the result.
    Cells(Of),
    Size(At),
    Step(Of, At),
    Attr(String),
    /// The number, in the whole value, of the first cell of an operand or of the result that is here, along the axis in this attribute.
    First(Of, String),
    /// How many cells the whole axis in this attribute has in an operand or in the result, on all devices and without padding.
    Count(Of, String),
    /// An `i32` that is 0. The kernel makes it 1 if the type of the result, one of whole numbers, does not have what comes out.
    Wrong,
    Null,
}

/// An operand, or a result: `y` is the first, and `y1` the one after it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(try_from = "String")]
pub enum Of {
    X(usize),
    Y(usize),
}

impl std::fmt::Debug for Of {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Of::X(k) => write!(f, "x{k}"),
            Of::Y(0) => write!(f, "y"),
            Of::Y(k) => write!(f, "y{k}"),
        }
    }
}

impl Of {
    fn parse(text: &str) -> Option<Of> {
        if text == "y" {
            return Some(Of::Y(0));
        }
        let another = |n: &usize| *n > 0; // `y0` would be a second name for `y`
        text.strip_prefix('x').and_then(|n| n.parse().ok()).map(Of::X).or_else(|| text.strip_prefix('y')?.parse().ok().filter(another).map(Of::Y))
    }

    /// Its place in [`crate::loops::Loop::steps`], where the results come after the operands.
    pub fn index(self, inputs: usize) -> usize {
        match self {
            Of::X(k) => k,
            Of::Y(k) => inputs + k,
        }
    }

    /// Its view.
    pub fn among<'a>(self, x: &'a [View], y: &'a [View]) -> &'a View {
        match self {
            Of::X(k) => &x[k],
            Of::Y(k) => &y[k],
        }
    }
}

impl TryFrom<String> for Of {
    type Error = String;

    fn try_from(text: String) -> Result<Of, String> {
        Of::parse(&text).ok_or_else(|| format!("'{text}' is not an operand, such as x0, and not y"))
    }
}

impl TryFrom<String> for Value {
    type Error = String;

    fn try_from(text: String) -> Result<Value, String> {
        let words: Vec<&str> = text.split(' ').collect();
        let value = match words[..] {
            ["null"] => Some(Value::Null),
            ["wrong"] => Some(Value::Wrong),
            ["size", l] => At::parse(l).map(Value::Size),
            ["step", of, l] => Of::parse(of).zip(At::parse(l)).map(|(of, l)| Value::Step(of, l)),
            ["attr", key] => Some(Value::Attr(key.to_string())),
            ["count", of, key] => Of::parse(of).map(|of| Value::Count(of, key.to_string())),
            ["first", of, key] => Of::parse(of).map(|of| Value::First(of, key.to_string())),
            [of] => Of::parse(of).map(Value::Cells),
            _ => None,
        };
        value.ok_or_else(|| format!("'{text}' is not the value of an argument"))
    }
}

impl Kernel {
    /// Reads `kernels.json` of a folder.
    pub fn read(folder: &Path) -> Result<Vec<Kernel>, KernelError> {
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

    fn error(&self, text: impl Into<String>) -> KernelError {
        KernelError::Kernel { kernel: self.name.clone(), text: text.into() }
    }

    fn check(&self) -> Result<(), KernelError> {
        let inputs = self.inputs();
        if !self.types.contains_key("y") || self.all().any(|of| !self.types.contains_key(&format!("{of:?}"))) {
            return Err(self.error("`types` needs x0, x1, … without a gap, and y, and then y1, … if there are more results"));
        }
        let known = |of: &Of| self.all().any(|o| o == *of);
        for value in self.args.iter().map(|a| &a.value).chain(self.needs.keys()) {
            if let Value::Cells(of) | Value::Step(of, _) | Value::First(of, _) | Value::Count(of, _) = value && !known(of) {
                return Err(self.error(format!("there is no operand or result {of:?}")));
            }
        }
        for a in &self.args {
            let fits = match a.value {
                Value::Cells(_) | Value::Wrong => a.ty == Type::Ptr,
                Value::Size(_) | Value::Step(..) => matches!(a.ty, Type::I32 | Type::I64),
                Value::Attr(_) => a.ty != Type::Ptr && a.multiple == 1,
                Value::First(..) | Value::Count(..) => matches!(a.ty, Type::I32 | Type::I64) && a.multiple == 1,
                Value::Null => true,
            };
            if !fits || a.multiple == 0 {
                return Err(self.error(format!("the type or `multiple` of '{}' does not fit its value", a.name)));
            }
        }
        if self.needs.iter().any(|(v, n)| *n < 0 || !matches!(v, Value::Step(..) | Value::Size(_))) {
            return Err(self.error("`needs` can only be about steps and sizes, and not less than 0"));
        }
        if self.block != [32 * self.warps, 1, 1] || self.warps == 0 {
            return Err(self.error("`block` is not 32 threads for each of the `warps`"));
        }
        if self.grid.is_empty() || self.grid.len() > 3 || self.grid.iter().any(|g| g.by == 0) {
            return Err(self.error("`grid` needs one to three loops, each divided by 1 or more"));
        }
        if self.keeps.iter().chain(self.rows.iter().map(|r| &r.operand)).any(|k| *k >= inputs) || self.rows.iter().any(|r| !known(&r.of)) {
            return Err(self.error("`keeps` or `rows` names an operand that there is not"));
        }
        if let Some(v) = self.args.iter().map(|a| &a.value).chain(self.needs.keys()).find(|v| matches!(v, Value::Cells(of) | Value::Step(of, _) if self.is_kept(*of))) {
            return Err(self.error(format!("the result has the cells that it `keeps` already, so '{v:?}' says nothing")));
        }
        // if there are too many cells for one start, the others are started from another first cell
        let moves = |key: &String| self.grid.iter().skip(1).any(|g| self.loops.get(&g.at) == Some(&Over::Attr(key.clone())));
        if self.args.iter().any(|a| matches!(&a.value, Value::First(_, key) if moves(key))) {
            return Err(self.error("the loop of a `first` can only be the first of the `grid`"));
        }
        let said = |v: &Value| self.args.iter().any(|a| a.value == *v) || self.needs.contains_key(v);
        let used = self.args.iter().map(|a| &a.value).chain(self.needs.keys()).filter_map(|v| if let Value::Size(at) | Value::Step(_, at) = v { Some(at) } else { None });
        if let Some(at) = used.chain(self.grid.iter().map(|g| &g.at)).find(|at| !self.loops.contains_key(at)) {
            return Err(self.error(format!("`loops` does not say which axes the loop {at:?} goes over")));
        }
        for (at, over) in &self.loops {
            if let Over::In(these) = over && (these.iter().any(|of| !known(of)) || self.loops.values().filter(|o| *o == over).count() > 1) {
                return Err(self.error(format!("the axes of the loop {at:?} are those of an operand or a result that there is not, or also those of another loop")));
            }
            for of in self.all() {
                // the others do not have the axes
                let has = !self.is_kept(of) && if let Over::In(these) = over { these.contains(&of) } else { true };
                let step = Value::Step(of, *at);
                if has && !said(&step) {
                    return Err(self.error(format!("neither `args` nor `needs` has 'step {of:?} {at:?}', so the kernel may expect something that is not said")));
                }
            }
            if !said(&Value::Size(*at)) && !self.grid.iter().any(|g| g.at == *at && g.by == 1) {
                return Err(self.error(format!("it does not get the size of the loop {at:?}, and does not start once for each of its cells")));
            }
        }
        if let Some(at) = self.zeros {
            let lines = matches!(self.loops.get(&at), Some(Over::In(these)) if these.iter().all(|of| matches!(of, Of::X(_))) && these.iter().all(|of| self.inner(*of) == Some(at)));
            if !lines {
                return Err(self.error("`zeros` needs a loop 'in' operands but not y, whose cells are lines in all of them"));
            }
        }
        if self.over.iter().any(|k| *k >= inputs) {
            return Err(self.error("`over` names an operand that there is not"));
        }
        Ok(())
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
        let size = |at: &At| loops.of.get(at).map_or(1, |l| l.size);
        self.args.iter().all(|a| if let Value::Size(at) = &a.value { size(at).is_multiple_of(a.multiple) } else { true })
            && self.needs.iter().all(|(v, n)| if let Value::Size(at) = v { size(at) as i64 == *n } else { true })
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

    /// Whether the cells of an operand, or of the result, are where the kernel can use them. `byte` is where the first one is.
    pub fn place_fits(&self, of: Of, loops: &Loops, inputs: usize, byte: impl Fn(&[usize]) -> usize) -> bool {
        let index = of.index(inputs);
        let step = |at: At| loops.of.get(&at).map_or(0, |l| l.steps[index]);
        // a loop with one cell has no next one
        let needs = self.needs.iter().all(|(v, n)| !matches!(v, Value::Step(o, at) if *o == of && loops.of.contains_key(at) && step(*at) as i64 != *n));
        let first = self.args.iter().filter(|a| a.value == Value::Cells(of)).map(|a| a.multiple).max().unwrap_or(1);
        // the kernel starts at another cell for every one of the loops that it does not have
        let far: Vec<usize> = loops.more.iter().map(|l| l.steps[index]).collect();
        let start = byte(&vec![0; far.len()]).is_multiple_of(first) && (0..far.len()).all(|k| (byte(&unit(far.len(), k, far[k])) - byte(&vec![0; far.len()])).is_multiple_of(first));
        needs && start && self.args.iter().all(|a| if let Value::Step(o, at) = a.value { o != of || step(at).is_multiple_of(a.multiple) } else { true })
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
