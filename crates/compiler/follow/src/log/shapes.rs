//! Whether the shapes of a line can be those of its operation. The rest of the crate finds cells by these shapes, and relies on it.
//!
//! ```text
//! aten::view(self=%1:float32[4,4]&1, size=[4, 3]) -> %2:float32[4,3]&1     12 entries are not 16
//! aten::mm(self=%1:float32[4,4]&1, mat2=%3:float32[3,2]&3) -> …            4 and 3 are not the same size
//! ```
//!
//! An operation that is not here, or that has an argument in a form that is not here, is not looked at: a run that is right must never stop here.

use crate::ShapeReason;
use crate::log::{Arg, Call};

type Shape = Vec<usize>;
/// The error is `None` if it is not known what the operation makes.
type Made<T> = Result<T, Option<ShapeReason>>;

/// Their result has the shape of the operand, or the one that all operands have once they are made as large as each other.
const EACH: [&str; 97] = [
    "add", "sub", "mul", "div", "rsub", "maximum", "minimum", "pow", "remainder", "fmod", "floor_divide", "atan2", "lt", "le", "gt", "ge", "eq", "ne", "bitwise_or",
    "bitwise_and", "bitwise_xor", "__or__", "__and__", "__xor__", "logical_or", "logical_and", "logical_xor", "where", "masked_fill", "clamp", "clamp_min", "clamp_max",
    "polar", "neg", "abs", "sqrt", "rsqrt", "exp", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "sinh", "cosh", "tanh", "erf", "erfinv", "sigmoid", "silu",
    "relu", "gelu", "leaky_relu", "elu", "softplus", "round", "floor", "ceil", "trunc", "sign", "reciprocal", "square", "bitwise_not", "logical_not", "isnan", "isinf", "clone",
    "detach", "alias", "contiguous", "_to_copy", "lift_fresh", "softmax", "_softmax", "_safe_softmax", "log_softmax", "_log_softmax", "cumsum", "cummax", "flip", "roll", "tril", "triu",
    "sort", "wait_tensor", "_wrap_tensor_autograd", "complex", "real", "imag", "_conj", "exp2", "hardtanh", "cumprod", "argsort",
];

/// The names that the operands of `EACH` can have.
const OPERANDS: [&str; 13] = ["self", "other", "exponent", "condition", "mask", "min", "max", "abs", "angle", "real", "imag", "tensor", "input"];

/// What is wrong with the shapes of the line, and `view gives [4, 3] from [4, 4]`.
pub(super) fn misfit(call: &Call, out: &Arg) -> Option<(String, ShapeReason)> {
    let (space, name) = call.op.split_once("::")?;
    if space != "aten" && !matches!(name, "wait_tensor" | "_wrap_tensor_autograd") {
        return None;
    }
    let outs: Vec<&Shape> = out.tensors().into_iter().map(|t| &t.0.shape).collect();
    if outs.is_empty() {
        return None;
    }
    let reason = match call.made(name, &outs) {
        Err(reason) => reason?,
        // the others are of other kinds, such as the mean and the deviation of a norm
        Ok(made) if made.iter().zip(&outs).all(|(a, b)| a == *b) && (made.len() == 1 || made.len() == outs.len()) => return None,
        Ok(made) => ShapeReason::Other(listed(&made.iter().collect::<Vec<_>>())),
    };
    let read: Vec<&Shape> = call.args.iter().flat_map(|a| a.1.tensors()).map(|t| &t.0.shape).collect();
    let from = if read.is_empty() { String::new() } else { format!(" from {}", listed(&read)) };
    Some((format!("{name} gives {}{from}", listed(&outs)), reason))
}

fn listed(all: &[&Shape]) -> String {
    all.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(" and ")
}

fn same(a: usize, b: usize) -> Made<()> {
    if a == b { Ok(()) } else { Err(Some(ShapeReason::Sizes(a, b))) }
}

/// `dim` can count from the end. A tensor without dimensions takes 0 and -1 too.
fn dimension(dim: i64, dims: usize) -> Made<usize> {
    let n = dims.max(1) as i64;
    if (-n..n).contains(&dim) { Ok(dim.rem_euclid(n) as usize) } else { Err(Some(ShapeReason::Dimension(dim))) }
}

/// `[4, 1]` and `[3]` are `[4, 3]` together.
fn together(a: &[usize], b: &[usize]) -> Made<Shape> {
    let n = a.len().max(b.len());
    let size = |s: &[usize], k: usize| (k + s.len()).checked_sub(n).map_or(1, |k| s[k]);
    (0..n).map(|k| match (size(a, k), size(b, k)) {
        (1, m) | (m, 1) => Ok(m),
        (m, o) => same(m, o).map(|()| m),
    }).collect()
}

impl Call {
    fn shape(&self, name: &str) -> Made<&Shape> {
        self.arg(name).tensor().map(|t| &t.shape).ok_or(None)
    }

    /// The shape of an argument that must have `dims` dimensions.
    fn shape_of(&self, name: &str, dims: usize) -> Made<&Shape> {
        self.shape(name).and_then(|s| if s.len() == dims { Ok(s) } else { Err(Some(ShapeReason::Dimensions(s.len(), dims))) })
    }

    fn wrong(&self, name: &str) -> Option<ShapeReason> {
        Some(ShapeReason::Argument(name.into()))
    }

    fn whole_of(&self, name: &str, arg: &Arg) -> Made<i64> {
        arg.whole().ok_or_else(|| if let Arg::Number(_) = arg { self.wrong(name) } else { None })
    }

    fn whole(&self, name: &str) -> Made<i64> {
        self.whole_of(name, self.arg(name))
    }

    fn size(&self, name: &str) -> Made<usize> {
        usize::try_from(self.whole(name)?).map_err(|_| self.wrong(name))
    }

    fn wholes(&self, name: &str) -> Made<Vec<i64>> {
        let Arg::List(all) = self.arg(name) else { return Err(None) };
        all.iter().map(|a| self.whole_of(name, a)).collect()
    }

    fn sizes(&self, name: &str) -> Made<Shape> {
        self.wholes(name)?.into_iter().map(|n| usize::try_from(n).map_err(|_| self.wrong(name))).collect()
    }

    fn dim(&self, dims: usize) -> Made<usize> {
        dimension(self.whole("dim")?, dims)
    }

    /// `x` with another size along `dim`, or without that dimension.
    fn along(&self, x: &Shape, size: impl FnOnce(usize) -> Made<Option<usize>>) -> Made<Vec<Shape>> {
        let d = self.dim(x.len())?;
        let new = size(*x.get(d).ok_or(Some(ShapeReason::Dimension(d as i64)))?)?;
        Ok(vec![[&x[..d], new.as_slice(), &x[d + 1..]].concat()])
    }

    /// The shapes of what the operation makes. There is only one if all have the same, or if nothing is known of the others.
    fn made(&self, op: &str, outs: &[&Shape]) -> Made<Vec<Shape>> {
        let out = outs[0];
        let plain = op.trim_end_matches('_');
        // `__or__` ends with `_` too, and does not write to its operand
        let plain = if EACH.contains(&op) { op } else { plain };
        let x = || self.shape("self");
        Ok(match plain {
            _ if EACH.contains(&plain) => {
                let all = OPERANDS.iter().filter_map(|a| self.arg(a).tensor()).try_fold(None, |all: Option<Shape>, t| {
                    Ok::<_, Option<ShapeReason>>(Some(all.map_or_else(|| Ok(t.shape.clone()), |a| together(&a, &t.shape))?))
                })?;
                vec![all.ok_or(None)?]
            }
            "copy" => vec![together(x()?, self.shape("src")?)?],
            "zero" | "fill" | "empty_like" | "zeros_like" | "ones_like" | "full_like" | "scatter" | "scatter_add" | "index_put" | "embedding_renorm" => vec![x()?.clone()],
            "native_layer_norm" | "layer_norm" | "rms_norm" | "_fused_rms_norm" => vec![self.shape("input")?.clone()],
            "zeros" | "ones" | "empty" | "full" | "new_zeros" | "new_ones" | "new_empty" | "new_full" | "empty_strided" | "new_empty_strided" | "as_strided" | "resize" => vec![self.sizes("size")?],
            "scalar_tensor" => vec![vec![]],
            "eye" => {
                let n = self.size("n")?;
                vec![vec![n, if *self.arg("m") == Arg::None { n } else { self.size("m")? }]]
            }
            "linspace" => vec![vec![self.size("steps")?]],
            "arange" => vec![vec![self.counted()?]],
            "one_hot" => match self.whole("num_classes")? {
                // as many as the largest number in it says
                -1 => return Err(None),
                _ => vec![[&x()?[..], &[self.size("num_classes")?]].concat()],
            },
            "select_backward" => {
                let whole = self.sizes("input_sizes")?;
                let entry = self.along(&whole, |_| Ok(None))?;
                if entry[0] != *self.shape("grad_output")? {
                    return Err(Some(ShapeReason::Other(listed(&[&whole]))));
                }
                vec![whole]
            }
            "view" | "_unsafe_view" | "reshape" => vec![self.viewed(if plain == "reshape" { "shape" } else { "size" }, out)?],
            "flatten" | "unflatten" | "_reshape_alias" => vec![entries(x()?, out).map(|()| out.clone())?],
            "view_as_real" => vec![[&x()?[..], &[2]].concat()],
            "view_as_complex" => {
                let (last, rest) = x()?.split_last().ok_or(Some(ShapeReason::Dimension(-1)))?;
                same(*last, 2)?;
                vec![rest.to_vec()]
            }
            "t" => match x()?[..] {
                [a, b] => vec![vec![b, a]],
                _ => vec![x()?.clone()],
            },
            "transpose" => {
                let mut x = x()?.clone();
                let (a, b) = (dimension(self.whole("dim0")?, x.len())?, dimension(self.whole("dim1")?, x.len())?);
                if !x.is_empty() {
                    x.swap(a, b);
                }
                vec![x]
            }
            "permute" => {
                let (x, dims) = (x()?, self.wholes("dims")?);
                let dims: Vec<usize> = dims.iter().map(|d| dimension(*d, x.len())).collect::<Made<_>>()?;
                let mut sorted = dims.clone();
                sorted.sort_unstable();
                if !sorted.into_iter().eq(0..x.len()) {
                    return Err(Some(ShapeReason::Dimensions(x.len(), dims.len())));
                }
                vec![dims.iter().map(|d| x[*d]).collect()]
            }
            "diagonal" => vec![self.diagonal()?],
            "unsqueeze" => {
                let mut x = x()?.clone();
                x.insert(self.dim(x.len() + 1)?, 1);
                vec![x]
            }
            "squeeze" => {
                let (x, dims) = (x()?, self.dims(x()?.len())?);
                vec![(0..x.len()).filter(|d| x[*d] != 1 || !dims.contains(d)).map(|d| x[d]).collect()]
            }
            "expand" => vec![self.expanded()?],
            "repeat" => {
                let (x, by) = (x()?, self.sizes("repeats")?);
                let new = by.len().checked_sub(x.len()).ok_or(Some(ShapeReason::Dimensions(x.len(), by.len())))?;
                vec![by.iter().enumerate().map(|(k, n)| if k < new { *n } else { n.saturating_mul(x[k - new]) }).collect()]
            }
            "select" => {
                let at = self.whole("index")?;
                self.along(x()?, |n| if (-(n as i64)..n as i64).contains(&at) { Ok(None) } else { Err(Some(ShapeReason::Entry(at, n))) })?
            }
            "slice" => self.along(x()?, |n| self.slice_len(n as i64).map(Some))?,
            "narrow" => {
                let len = self.size("length")?;
                self.along(x()?, |n| if len <= n { Ok(Some(len)) } else { Err(Some(ShapeReason::Entry(len as i64 - 1, n))) })?
            }
            "split" | "split_with_sizes" | "chunk" | "unbind" => self.parts(plain, outs.len())?,
            "cat" => vec![self.joined()?],
            "stack" => {
                let all = self.all("tensors")?;
                let mut x = all.first().ok_or(None)?.to_vec();
                for y in &all {
                    alike(&x, y, None)?;
                }
                x.insert(self.dim(x.len() + 1)?, all.len());
                vec![x]
            }
            "mm" | "bmm" | "mv" | "dot" | "addmm" | "baddbmm" => vec![self.product(plain)?],
            "outer" => vec![[&self.shape_of("self", 1)?[..], self.shape_of("vec2", 1)?].concat()],
            "linalg_solve_triangular" => vec![self.solved()?],
            "searchsorted" => {
                let (rows, x) = (self.shape("sorted_sequence")?, x()?);
                if let ([before @ .., _], [own @ .., _]) = (&rows[..], &x[..])
                    && !before.is_empty()
                {
                    alike(&before.to_vec(), &own.to_vec(), None)?;
                }
                vec![x.clone()]
            }
            _ if plain.starts_with("_scaled_dot_product_") && !plain.ends_with("backward") => vec![self.attended()?],
            "embedding" => vec![[self.shape("indices")?, &self.shape_of("weight", 2)?[1..]].concat()],
            // these take a tensor without dimensions as one of a single cell
            "index_select" | "topk" if x()?.is_empty() => vec![vec![]],
            "index_select" => {
                let n = self.shape("index")?.iter().product();
                self.along(x()?, |_| Ok(Some(n)))?
            }
            "gather" => vec![self.shape("index")?.clone()],
            "index_add" | "index_copy" | "log_sigmoid_forward" => vec![x()?.clone()],
            "index" => vec![self.indexed()?],
            "max" | "min" if self.arg("other").tensor().is_some() => vec![together(x()?, self.shape("other")?)?],
            // no dimension at all, and not all of them as in a `sum`
            "all" | "any" if *self.arg("dim") == Arg::List(vec![]) => vec![x()?.clone()],
            "sum" | "mean" | "prod" | "amax" | "amin" | "max" | "min" | "argmax" | "argmin" | "std" | "var" | "norm" | "linalg_vector_norm" | "logsumexp" | "all" | "any" | "aminmax" => {
                let (x, dims) = (x()?, self.dims(x()?.len())?);
                let keep = *self.arg("keepdim") == Arg::Bool(true);
                vec![(0..x.len()).filter(|d| keep || !dims.contains(d)).map(|d| if dims.contains(&d) { 1 } else { x[d] }).collect()]
            }
            "topk" => {
                let k = self.size("k")?;
                self.along(x()?, |n| if k <= n { Ok(Some(k)) } else { Err(Some(ShapeReason::Entry(k as i64 - 1, n))) })?
            }
            "constant_pad_nd" => vec![self.padded()?],
            "convolution" if *self.arg("transposed") == Arg::Bool(false) => {
                let (x, w) = (self.shape("input")?, self.shape("weight")?);
                alike(&vec![0; x.len()], &vec![0; w.len()], None)?;
                let [batch, channels, rest @ ..] = &x[..] else { return Err(None) };
                same(*channels, w[1].saturating_mul(self.size("groups")?))?;
                vec![[&[*batch, w[0]], &self.windows(rest, &w[2..])?[..]].concat()]
            }
            "max_pool2d_with_indices" | "max_pool3d_with_indices" | "avg_pool2d" | "avg_pool3d" if *self.arg("ceil_mode") == Arg::Bool(false) => {
                let (x, kernel) = (x()?, self.sizes("kernel_size")?);
                let dims = if plain.contains("2d") { 2 } else { 3 };
                let first = x.len().checked_sub(dims).ok_or(Some(ShapeReason::Dimensions(x.len(), dims)))?;
                vec![[&x[..first], &self.windows(&x[first..], &kernel)?].concat()]
            }
            _ => return Err(None),
        })
    }

    fn all(&self, name: &str) -> Made<Vec<&Shape>> {
        let Arg::List(all) = self.arg(name) else { return Err(None) };
        all.iter().map(|a| a.tensor().map(|t| &t.shape).ok_or(None)).collect()
    }

    /// The dimensions that the argument `dim` says: one, several, or all if it is `None`. A log without `dim` does not say which.
    fn dims(&self, dims: usize) -> Made<Vec<usize>> {
        match self.args.iter().find(|a| a.0 == "dim").map(|a| &a.1).ok_or(None)? {
            Arg::None => Ok((0..dims).collect()),
            Arg::List(all) if all.is_empty() => Ok((0..dims).collect()),
            Arg::List(_) => self.wholes("dim")?.iter().map(|d| dimension(*d, dims)).collect(),
            _ => Ok(vec![self.dim(dims)?]),
        }
    }

    /// `arange(0, 1, 0.3)` has 4 numbers.
    fn counted(&self) -> Made<usize> {
        let number = |name: &str, without: f64| if *self.arg(name) == Arg::None { Ok(without) } else { self.arg(name).number().ok_or(None) };
        let n = ((number("end", f64::NAN)? - number("start", 0.0)?) / number("step", 1.0)?).ceil();
        // above this an f64 does not have every whole number
        if n.is_nan() || n >= (1u64 << 53) as f64 {
            return Err(None);
        }
        if n < 0.0 { Err(self.wrong("end")) } else { Ok(n as usize) }
    }

    /// The diagonal of `[3, 4]` is `[3]`, and so is the one next to it on the right. It comes last, after the other dimensions.
    fn diagonal(&self) -> Made<Shape> {
        let x = self.shape("self")?;
        let or = |name: &str, without: i64| if *self.arg(name) == Arg::None { Ok(without) } else { self.whole(name) };
        let (a, b) = (dimension(or("dim1", 0)?, x.len())?, dimension(or("dim2", 1)?, x.len())?);
        if a == b {
            return Err(self.wrong("dim2"));
        }
        let offset = or("offset", 0)?;
        let left = |n: usize, by: i64| (n as i64).saturating_sub(by.max(0)).max(0) as usize;
        let mut rest: Shape = (0..x.len()).filter(|d| ![a, b].contains(d)).map(|d| x[d]).collect();
        rest.push(left(x[a], offset.saturating_neg()).min(left(x[b], offset)));
        Ok(rest)
    }

    fn solved(&self) -> Made<Shape> {
        let (a, b) = (self.shape("self")?, self.shape("B")?);
        let ([many @ .., n, m], [each @ .., rows, columns]) = (&a[..], &b[..]) else { return Err(Some(ShapeReason::Dimensions(a.len().min(b.len()), 2))) };
        same(*n, *m)?;
        same(*n, if *self.arg("left") == Arg::Bool(false) { *columns } else { *rows })?;
        Ok([together(many, each)?, vec![*rows, *columns]].concat())
    }

    fn attended(&self) -> Made<Shape> {
        let all = [self.shape("query")?, self.shape("key")?, self.shape("value")?];
        let [[a @ .., rows, q], [b @ .., n, k], [c @ .., m, size]] = all.map(|s| &s[..]) else {
            return Err(Some(ShapeReason::Dimensions(all.iter().map(|s| s.len()).min().unwrap_or(0), 2)));
        };
        same(*q, *k)?;
        same(*n, *m)?;
        let others = together(b, c)?;
        // several heads of the query can share one of the others: `[2, 8, 5, 4]` with `[2, 4, 6, 4]`
        let shared = match (a, &others[..]) {
            ([x @ .., heads], [y @ .., fewer]) => x == y && heads.checked_rem(*fewer) == Some(0),
            _ => false,
        };
        let before = if shared { a.to_vec() } else { together(a, &others)? };
        if let Ok(mask) = self.shape("attn_mask") {
            let scores = [&before[..], &[*rows, *n]].concat();
            alike(&together(mask, &scores)?, &scores, None)?;
        }
        Ok([before, vec![*rows, *size]].concat())
    }

    /// One size can be -1: `[2, -1]` of 12 cells is `[2, 6]`.
    fn viewed(&self, size: &str, out: &Shape) -> Made<Shape> {
        let (x, size) = (self.shape("self")?, self.wholes(size)?);
        entries(x, out)?;
        let (n, others) = (x.iter().product::<usize>(), size.iter().filter(|n| **n >= 0).fold(1, |a: usize, n| a.saturating_mul(*n as usize)));
        if others == 0 {
            // then -1 could be anything
            return Err(None);
        }
        Ok(size.iter().map(|k| if *k < 0 { n / others } else { *k as usize }).collect())
    }

    fn expanded(&self) -> Made<Shape> {
        let (x, size) = (self.shape("self")?, self.wholes("size")?);
        let new = size.len().checked_sub(x.len()).ok_or(Some(ShapeReason::Dimensions(x.len(), size.len())))?;
        size.iter().enumerate().map(|(k, n)| match (k.checked_sub(new).map(|k| x[k]), usize::try_from(*n)) {
            (Some(own), Err(_)) => Ok(own),
            (Some(1) | None, Ok(n)) => Ok(n),
            (Some(own), Ok(n)) => same(own, n).map(|()| n),
            (None, Err(_)) => Err(None),
        }).collect()
    }

    /// `x[start:end:step]`, where both ends can be outside of the tensor.
    fn slice_len(&self, n: i64) -> Made<usize> {
        let end = |name: &str, without: i64| match self.arg(name) {
            Arg::None => Ok(without),
            _ => self.whole(name).map(|k| if k < 0 { k.saturating_add(n) } else { k }.clamp(0, n)),
        };
        let len = (end("end", n)? - end("start", 0)?).max(0) as usize;
        match self.arg("step") {
            Arg::None => Ok(len),
            _ => self.size("step").and_then(|step| if step == 0 { Err(self.wrong("step")) } else { Ok(len.div_ceil(step)) }),
        }
    }

    /// `outs`: how many there are. A size of the log can say that there are more than fit in the memory.
    fn parts(&self, op: &str, outs: usize) -> Made<Vec<Shape>> {
        let count = |n: usize| if n == outs { Ok(()) } else { Err(Some(ShapeReason::Tensors(n))) };
        let x = self.shape("self")?;
        let d = if op == "unbind" || *self.arg("dim") != Arg::None { self.dim(x.len())? } else { 0 };
        let n = *x.get(d).ok_or(Some(ShapeReason::Dimension(d as i64)))?;
        if op == "unbind" {
            count(n)?;
            return Ok(vec![[&x[..d], &x[d + 1..]].concat(); n]);
        }
        let equal = |size: usize| {
            if size == 0 {
                return Err(None);
            }
            let all = n.div_ceil(size).max(1);
            count(all).map(|()| (0..all).map(|k| size.min(n - k * size)).collect())
        };
        let sizes = match op {
            "chunk" => equal(n.div_ceil(self.size("chunks")?.max(1)))?,
            "split_with_sizes" => self.sizes("split_sizes")?,
            _ => if let Ok(size) = self.size("split_size") { equal(size)? } else { self.sizes("split_size")? },
        };
        same(sizes.iter().fold(0, |a: usize, n| a.saturating_add(*n)), n)?;
        Ok(sizes.into_iter().map(|n| [&x[..d], &[n], &x[d + 1..]].concat()).collect())
    }

    fn joined(&self) -> Made<Shape> {
        // PyTorch leaves out a tensor of the shape [0], whatever the others have
        let all: Vec<&Shape> = self.all("tensors")?.into_iter().filter(|s| s[..] != [0]).collect();
        let mut x = all.first().ok_or(None)?.to_vec();
        let d = self.dim(x.len())?;
        for y in &all {
            alike(&x, y, Some(d))?;
        }
        *x.get_mut(d).ok_or(Some(ShapeReason::Dimension(d as i64)))? = all.iter().fold(0, |a: usize, s| a.saturating_add(s[d]));
        Ok(x)
    }

    fn product(&self, op: &str) -> Made<Shape> {
        let (x, y, dims) = match op {
            "mm" => ("self", "mat2", [2, 2]),
            "bmm" => ("self", "mat2", [3, 3]),
            "mv" => ("self", "vec", [2, 1]),
            "dot" => ("self", "tensor", [1, 1]),
            "addmm" => ("mat1", "mat2", [2, 2]),
            _ => ("batch1", "batch2", [3, 3]),
        };
        let (x, y) = (self.shape_of(x, dims[0])?, self.shape_of(y, dims[1])?);
        let (rows, columns) = (dims[0] - 1, dims[1].saturating_sub(2));
        same(x[rows], y[columns])?;
        if dims == [3, 3] {
            same(x[0], y[0])?;
        }
        let made = [&x[..rows], &y[(columns + 1).min(y.len())..]].concat();
        if op.starts_with("add") || op == "baddbmm" { together(&made, self.shape("self")?) } else { Ok(made) }
    }

    /// `x[:, i, j]`: the dimensions of the numbers take the place of those that they index, or come first if there are others between these.
    fn indexed(&self) -> Made<Shape> {
        let (x, Arg::List(at)) = (self.shape("self")?, self.arg("indices")) else { return Err(None) };
        let by: Vec<usize> = (0..at.len()).filter(|k| at[*k] != Arg::None).collect();
        let mut own = vec![];
        for k in &by {
            let t = at[*k].tensor().ok_or(None)?;
            // how many cells a mask has is not in its shape
            if matches!(t.dtype.as_str(), "bool" | "uint8") {
                return Err(None);
            }
            own = together(&own, &t.shape)?;
        }
        if at.len() > x.len() {
            return Err(Some(ShapeReason::Dimensions(x.len(), at.len())));
        }
        let (first, last) = (*by.first().ok_or(None)?, *by.last().ok_or(None)?);
        let mut rest: Shape = (0..x.len()).filter(|k| !by.contains(k)).map(|k| x[k]).collect();
        let place = if last - first + 1 == by.len() { first } else { 0 };
        rest.splice(place..place, own);
        Ok(rest)
    }

    /// Two numbers for each dimension, the last one first: `[1, 0, 0, 2]` of `[3, 4]` is `[5, 5]`. A number below 0 takes cells away.
    fn padded(&self) -> Made<Shape> {
        let (mut x, pad) = (self.shape("self")?.clone(), self.wholes("pad")?);
        let n = x.len();
        for (k, ends) in pad.chunks(2).enumerate() {
            let d = n.checked_sub(k + 1).ok_or(Some(ShapeReason::Dimensions(n, k + 1)))?;
            let size = ends.iter().fold(x[d] as i64, |a, b| a.saturating_add(*b));
            x[d] = usize::try_from(size).map_err(|_| self.wrong("pad"))?;
        }
        Ok(x)
    }

    /// How many windows there are along each dimension of `x`.
    fn windows(&self, x: &[usize], kernel: &[usize]) -> Made<Shape> {
        // one number is for all dimensions, and a stride that is left out is the kernel
        let each = |name: &str, all: Shape| match all[..] {
            [one] => Ok(vec![one; x.len()]),
            _ if all.len() == x.len() => Ok(all),
            _ => Err(self.wrong(name)),
        };
        let kernel = each("kernel_size", kernel.to_vec())?;
        let stride = self.sizes("stride")?;
        let stride = if stride.is_empty() { kernel.clone() } else { each("stride", stride)? };
        let padding = each("padding", self.sizes("padding")?)?;
        let dilation = if self.args.iter().any(|a| a.0 == "dilation") { each("dilation", self.sizes("dilation")?)? } else { vec![1; x.len()] };
        (0..x.len()).map(|d| {
            let whole = padding[d].saturating_mul(2).saturating_add(x[d]);
            let window = kernel[d].saturating_sub(1).saturating_mul(dilation[d]).saturating_add(1);
            let left = whole.checked_sub(window).ok_or(Some(ShapeReason::Entry(i64::try_from(window).unwrap_or(i64::MAX) - 1, whole)))?;
            Ok(left.checked_div(stride[d]).ok_or_else(|| self.wrong("stride"))? + 1)
        }).collect()
    }
}

fn entries(x: &Shape, out: &Shape) -> Made<()> {
    let [read, made] = [x, out].map(|s| s.iter().product());
    if read == made { Ok(()) } else { Err(Some(ShapeReason::Entries { made, read })) }
}

/// The same shape, but for the size along `but`.
fn alike(x: &Shape, y: &Shape, but: Option<usize>) -> Made<()> {
    if x.len() != y.len() {
        return Err(Some(ShapeReason::Dimensions(x.len(), y.len())));
    }
    (0..x.len()).filter(|k| Some(*k) != but).try_for_each(|k| same(x[k], y[k]))
}

#[cfg(test)]
mod tests {
    use super::EACH;
    use crate::log::Log;
    use std::collections::BTreeSet;
    use std::path::Path;
    use test_case::test_case;

    /// Names of operations in the code that need no rule.
    const WITHOUT: [(&str, &[&str]); 5] = [
        ("an argument, or an end of a name", &["angle", "backward", "dim", "indices", "ord", "pad", "reduce", "size", "sorted", "stride", "tensor", "threshold", "upper", "values"]),
        ("an instruction of a system. PyTorch takes this one apart before it is written", &["join", "matmul"]),
        ("an instruction of a system. In PyTorch only a dictionary has it", &["update"]),
        ("a collective, or a message", &["broadcast"]),
        ("how large the result is depends on numbers, or on other memory", &["nonzero", "repeat_interleave", "set"]),
    ];

    /// The texts of a line of code: `op` of `"op" => …`, and also of `"aten::op"`.
    fn names(line: &str) -> impl Iterator<Item = &str> {
        line.split('"').skip(1).step_by(2).map(|w| w.strip_prefix("aten::").unwrap_or(w).trim_end_matches('_'))
    }

    fn code(folder: &Path) -> Vec<(String, String)> {
        std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().path()).flat_map(|p| {
            if p.is_dir() {
                return code(&p);
            }
            let text = std::fs::read_to_string(&p).unwrap();
            let own = text.split("#[cfg(test)]").next().unwrap().lines().filter(|l| !l.trim_start().starts_with("//"));
            vec![(p.to_str().unwrap().replace('\\', "/"), own.collect::<Vec<_>>().join("\n"))]
        }).collect()
    }

    /// An operation that is computed from its shapes, and has no rule here, can end in a panic.
    #[test]
    fn every_operation_has_a_rule() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let torch = std::fs::read_to_string(root.join("tests/operations.txt")).unwrap();
        let torch: BTreeSet<&str> = torch.lines().skip(1).flat_map(|l| l.split(' ')).collect();
        let own = code(&root.join("src/log")).into_iter().find(|f| f.0.ends_with("log/shapes.rs")).unwrap().1;
        let made = own.split_once("fn made(").unwrap().1.split_once("\n    }\n").unwrap().0;
        let arms = made.lines().filter(|l| l.trim_start().starts_with('"')).flat_map(|l| names(l.split(" => ").next().unwrap().split(" if ").next().unwrap()));
        let rules: BTreeSet<&str> = arms.chain(EACH.map(|n| n.trim_end_matches('_'))).collect();
        let without: BTreeSet<&str> = WITHOUT.iter().flat_map(|w| w.1).copied().collect();
        assert_eq!(rules.intersection(&without).collect::<Vec<_>>(), Vec::<&&str>::new());
        let files: Vec<(String, String)> = ["compute", "replay", "run", "seen", "log"].iter().flat_map(|f| code(&root.join("src").join(f))).filter(|f| !["log/shapes.rs", "tests.rs"].iter().any(|e| f.0.ends_with(e))).collect();
        let used: BTreeSet<&str> = files.iter().flat_map(|f| f.1.lines()).flat_map(names).filter(|n| torch.contains(n)).collect();
        assert!(used.contains("complex") && used.contains("searchsorted"));
        assert_eq!(used.iter().filter(|n| !rules.contains(*n) && !without.contains(*n)).collect::<Vec<_>>(), Vec::<&&str>::new());
        assert_eq!(without.iter().filter(|n| !used.contains(*n)).collect::<Vec<_>>(), Vec::<&&str>::new());
    }

    fn read(line: &str) -> String {
        Log::parse("rank1.rec", &format!("moonlet recording 1\nrank 1 of 2\naten::{line} @ f.py:1\nfinished\n")).map_or_else(|e| e.to_string(), |_| "read".into())
    }

    #[test_case("view(self=%1:float32[4,4]&1, size=[4, 3]) -> %2:float32[4,3]&1" => "rank1.rec:3: view gives [4, 3] from [4, 4]: 12 entries are not 16"; "a view with other cells")]
    #[test_case("cat(tensors=[%1:float32[4,2]&1, %2:float32[4,2]&2], dim=1) -> %3:float32[8,2]&3" => "rank1.rec:3: cat gives [8, 2] from [4, 2] and [4, 2]: it would be [4, 4]"; "pieces along another dimension")]
    #[test_case("mul(self=%1:float32[4,3]&1, other=%2:float32[4]&2) -> %3:float32[4,3]&3" => "rank1.rec:3: mul gives [4, 3] from [4, 3] and [4]: 3 and 4 are not the same size"; "each with each")]
    #[test_case("mm(self=%1:float32[4,3]&1, mat2=%2:float32[4,2]&2) -> %3:float32[4,2]&3" => "rank1.rec:3: mm gives [4, 2] from [4, 3] and [4, 2]: 3 and 4 are not the same size"; "a product")]
    #[test_case("select(self=%1:float32[4,3]&1, dim=2, index=0) -> %2:float32[4]&1" => "rank1.rec:3: select gives [4] from [4, 3]: there is no dimension 2"; "a dimension that is not there")]
    #[test_case("select(self=%1:float32[4,3]&1, dim=1, index=3) -> %2:float32[4]&1" => "rank1.rec:3: select gives [4] from [4, 3]: there is no entry 3 among 3"; "an entry that is not there")]
    #[test_case("slice(self=%1:float32[4]&1, dim=0, start=0, end=4, step=-1) -> %2:float32[4]&1" => "rank1.rec:3: slice gives [4] from [4]: step cannot be this number"; "a number that nothing can have")]
    #[test_case("split(self=%1:float32[99999999999]&1, split_size=1, dim=0) -> [%2:float32[1]&1]" => "rank1.rec:3: split gives [1] from [99999999999]: it would be 99999999999 tensors"; "more pieces than fit in the memory")]
    #[test_case("_scaled_dot_product_flash_attention_for_cpu(query=%1:float32[2,5,4]&1, key=%2:float32[2,3,4]&2, value=%2, attn_mask=%3:bool[5,5]&3) -> %4:float32[2,5,4]&4" => "rank1.rec:3: _scaled_dot_product_flash_attention_for_cpu gives [2, 5, 4] from [2, 5, 4] and [2, 3, 4] and [2, 3, 4] and [5, 5]: 5 and 3 are not the same size"; "a mask for more keys")]
    #[test_case("complex(real=%1:float32[4,2]&1, imag=%2:float32[4,2]&2) -> %3:complex64[5,2]&3" => "rank1.rec:3: complex gives [5, 2] from [4, 2] and [4, 2]: it would be [4, 2]"; "a complex number of two parts")]
    #[test_case("arange(start=0, end=1, step=0.3) -> %1:float32[3]&1" => "rank1.rec:3: arange gives [3]: it would be [4]"; "a number too few")]
    #[test_case("diagonal(self=%1:float32[3,4]&1, offset=2, dim1=0, dim2=1) -> %2:float32[3]&1" => "rank1.rec:3: diagonal gives [3] from [3, 4]: it would be [2]"; "a diagonal that is too long")]
    #[test_case("neg(self=%1:float32[4294967296,4294967296]&1) -> %2:float32[4]&2" => "rank1.rec:3: this line is not in a form that is known"; "more cells than there are numbers")]
    #[test_case("aminmax(self=%1:float32[4,2]&1, dim=1, keepdim=false) -> [%2:float32[2]&2, %3:float32[2]&3]" => "rank1.rec:3: aminmax gives [2] and [2] from [4, 2]: it would be [4]"; "the least and the most of each row")]
    #[test_case("index_add(self=%1:float32[4,2]&1, dim=0, index=%2:int64[3]&2, source=%3:float32[3,2]&3, alpha=1) -> %4:float32[3,2]&4" => "rank1.rec:3: index_add gives [3, 2] from [4, 2] and [3] and [3, 2]: it would be [4, 2]"; "as large as what is added")]
    fn shapes_that_do_not_fit(line: &str) -> String {
        read(line)
    }

    /// PyTorch writes lines such as these, but for the last two.
    #[test_case("cat(tensors=[%1:float32[0]&1, %2:float32[4,2]&2], dim=1) -> %3:float32[4,2]&3"; "an empty tensor counts for nothing")]
    #[test_case("topk(self=%1:float32[]&1, k=1, dim=-1, largest=true, sorted=true) -> [%2:float32[]&2, %3:int64[]&3]"; "one cell without a dimension")]
    #[test_case("all(self=%1:float32[4]&1, dim=[], keepdim=false) -> %2:bool[4]&2"; "along no dimension")]
    #[test_case("sum(self=%1:float32[4]&1, dim=[], keepdim=false, dtype=none) -> %2:float32[]&2"; "a sum along none is over all")]
    #[test_case("slice(self=%1:float32[5]&1, dim=-1, start=-4, end=9223372036854775807, step=3) -> %2:float32[2]&1"; "an end far outside")]
    #[test_case("index(self=%1:float32[7,4,5,6]&1, indices=[none, %2:int64[3]&2, none, %3:int64[2,1]&3]) -> %4:float32[2,3,7,5]&4"; "numbers with another dimension between them")]
    #[test_case("index(self=%1:float32[4,5]&1, indices=[%2:bool[4]&2]) -> %4:float32[3,5]&4"; "a mask")]
    #[test_case("view(self=%1:float32[4]&1, dtype=?dtype) -> %2:int16[8]&1"; "another type of the same bytes")]
    #[test_case("sum(self=%1:float32[4,2]&1) -> %2:float32[4]&2"; "a line that leaves out its dimension")]
    #[test_case("_scaled_dot_product_flash_attention_for_cpu(query=%1:float32[2,8,5,4]&1, key=%2:float32[2,4,3,4]&2, value=%2) -> %4:float32[2,8,5,4]&4"; "two heads of the query for each of the others")]
    #[test_case("diagonal(self=%1:float32[3,4]&1, offset=-1, dim1=0, dim2=1) -> %2:float32[2]&1"; "a diagonal below")]
    #[test_case("one_hot(self=%1:int64[3]&1, num_classes=-1) -> %2:int64[3,7]&2"; "as many as the numbers need")]
    #[test_case("take(self=%1:float32[4,2]&1, index=?Tensor) -> %2:float32[7]&2"; "an operation that is not known here")]
    #[test_case("aminmax(self=%1:float32[4,2]&1, dim=none, keepdim=false) -> [%2:float32[]&2, %3:float32[]&3]"; "the least and the most of all")]
    #[test_case("log_sigmoid_forward(self=%1:float32[4,2]&1) -> [%2:float32[4,2]&2, %3:float32[0]&3]"; "a second result that is empty on a GPU")]
    fn shapes_that_can_be(line: &str) {
        assert_eq!(read(line), "read");
    }
}
