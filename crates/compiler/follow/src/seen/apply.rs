//! What one operation makes, if it is one whose result depends on nothing but its operands and its settings.
//!
//! Only the operations that are named here have a result. Random numbers, memory that nothing was written to, and whatever is not known are none
//! of them, because two ranks that do the same then need not have the same.

use crate::log::views::VIEWS;
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::seen::value::Values;

/// Why it is not known what a tensor is.
pub(super) type Known = Result<Piece, String>;

const EACH: [&str; 34] = [
    "silu", "gelu", "relu", "tanh", "sigmoid", "exp", "exp2", "expm1", "log", "log2", "log1p", "sqrt", "rsqrt", "cos", "sin", "abs", "sign", "square", "reciprocal", "floor", "ceil", "round", "trunc", "erf", "isnan", "isinf",
    "logical_not", "bitwise_not", "leaky_relu", "elu", "hardtanh", "softplus", "neg", "_to_copy",
];

const PAIRS: [&str; 24] = [
    "add", "sub", "rsub", "mul", "div", "pow", "maximum", "minimum", "clamp", "clamp_min", "clamp_max", "remainder", "fmod", "atan2", "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "bitwise_and", "bitwise_or",
];

/// Their result has no other name than what they did with which cells.
const ALONE: [&str; 35] = [
    "tril", "triu", "index", "index_select", "gather", "scatter", "argmax", "argmin", "max", "min", "topk", "sort", "argsort", "flip", "roll", "outer", "one_hot", "layer_norm", "native_layer_norm", "rms_norm", "_fused_rms_norm",
    "repeat_interleave", "std", "var", "norm", "linalg_vector_norm", "addmm", "baddbmm", "cumprod", "logical_xor", "bitwise_xor", "constant_pad_nd", "convolution",
    "max_pool2d_with_indices", "avg_pool2d",
];

/// Of a tensor they only look at the shape.
const CONSTANTS: [&str; 14] = ["arange", "zeros", "ones", "full", "eye", "linspace", "scalar_tensor", "zeros_like", "ones_like", "full_like", "new_zeros", "new_ones", "new_full", "lift_fresh"];

/// What each result is. `read` gives what an operand is.
pub(super) fn apply(values: &mut Values, call: &Call, outs: &[&Tensor], read: &dyn Fn(&Tensor) -> Known) -> Vec<Known> {
    let one = One { call, outs, read, how: settings(call, outs) };
    match one.results(values) {
        Ok(all) => all.into_iter().map(Ok).collect(),
        Err(e) => outs.iter().map(|_| Err(e.clone())).collect(),
    }
}

struct One<'a> {
    call: &'a Call,
    outs: &'a [&'a Tensor],
    read: &'a dyn Fn(&Tensor) -> Known,
    how: String,
}

/// All that is no tensor, and where the tensors are, whose numbers mean something else on every rank.
fn settings(call: &Call, outs: &[&Tensor]) -> String {
    let nobody = |_: &Tensor| Tensor { id: 0, dtype: String::new(), shape: vec![], memory: 0 };
    let args: Vec<_> = call.args.iter().map(|(n, a)| (n, a.mapped(&nobody))).collect();
    format!("{} {args:?} {:?}", call.plain(), outs.iter().map(|o| &o.dtype).collect::<Vec<_>>())
}

/// Whether the log does not show something that the cells depend on. The type is in the result, and the order in memory changes no cell.
fn hides(a: &Arg) -> bool {
    match a {
        Arg::Other(kind) => !matches!(kind.as_str(), "dtype" | "memory_format"),
        Arg::List(all) => all.iter().any(hides),
        _ => false,
    }
}

impl One<'_> {
    fn get(&self, arg: &str) -> Known {
        self.call.arg(arg).tensor().map_or_else(|| Err(format!("{} without {arg}", self.call.op)), |t| (self.read)(t))
    }

    fn alone(&self, values: &mut Values) -> Result<Vec<Piece>, String> {
        let reads = self.call.args.iter().flat_map(|a| a.1.tensors()).map(|(t, _)| (self.read)(t)).collect::<Result<Vec<_>, _>>()?;
        Ok(self.outs.iter().enumerate().map(|(k, o)| values.alone(&format!("{} {k}", self.how), &reads, &o.shape)).collect())
    }

    /// Or, if that cannot be said of whole values, what it is alone.
    fn or_alone(&self, values: &mut Values, made: Option<Piece>) -> Result<Vec<Piece>, String> {
        made.map_or_else(|| self.alone(values), |p| Ok(vec![p]))
    }

    fn constant(&self, values: &mut Values) -> Vec<Piece> {
        self.outs.iter().map(|o| values.alone(&self.how, &[], &o.shape)).collect()
    }

    /// Cell by cell. Dimensions are counted from the last one.
    fn elementwise(&self, values: &mut Values, op: &str, a: &Piece, b: &Piece) -> Option<Piece> {
        let n = a.dims.len().max(b.dims.len());
        let all: String = ('a'..='z').take(n).collect();
        let last = |p: &Piece| all[n - p.dims.len()..].to_string();
        values.pair(op, &self.how, a, b, [&last(a), &last(b), &all])
    }

    /// Dimensions by an argument that is a number, a list, or missing for all of them.
    fn dims(&self, x: &Piece) -> Option<Vec<usize>> {
        let n = x.dims.len().max(1) as i64;
        let one = |a: &Arg| Some(a.whole()?.rem_euclid(n) as usize);
        match self.call.arg("dim") {
            Arg::None => Some((0..x.dims.len()).collect()),
            Arg::List(all) if all.is_empty() => Some((0..x.dims.len()).collect()),
            Arg::List(all) => all.iter().map(one).collect(),
            a => Some(vec![one(a)?]),
        }
    }

    fn results(&self, values: &mut Values) -> Result<Vec<Piece>, String> {
        let (call, op) = (self.call, self.call.plain());
        let unknown = || Err(format!("{} is not known here", call.op));
        if !call.op.starts_with("aten::") && !matches!(op, "wait_tensor" | "_wrap_tensor_autograd") || call.args.iter().any(|a| hides(&a.1)) {
            return unknown();
        }
        let Some(out) = self.outs.first() else { return Ok(vec![]) };
        let plain = op.strip_suffix('_').unwrap_or(op);
        let same_type = |a: &str| call.arg(a).tensor().is_some_and(|x| x.dtype == out.dtype);
        let two = |x: &str, y: &str| Ok::<_, String>((self.get(x)?, self.get(y)?));
        match plain {
            "empty" | "empty_like" | "new_empty" | "empty_strided" | "new_empty_strided" => Err("nothing was written to it yet".into()),
            "lift_fresh" if *call.arg("value") == Arg::None => self.get("self").map(|p| vec![p]),
            "zero" => Ok(self.constant(values)),
            "fill" if call.arg("value").tensor().is_none() => Ok(self.constant(values)),
            _ if CONSTANTS.contains(&plain) && call.args.iter().all(|(n, a)| n == "self" || a.tensors().is_empty()) => Ok(self.constant(values)),
            "copy" => {
                let (to, from) = (call.arg("self").tensor(), call.arg("src").tensor());
                match to.zip(from) {
                    Some((to, from)) if to.shape == from.shape && to.dtype == from.dtype => Ok(vec![self.get("src")?]),
                    _ => Err("copy_ to another shape or element type".into()),
                }
            }
            _ if VIEWS.contains(&op) => {
                let x = call.args.first().and_then(|a| a.1.tensor()).filter(|x| x.dtype == out.dtype).ok_or("a view as another element type")?;
                let made = call.view_of(&(self.read)(x)?, out);
                self.or_alone(values, made)
            }
            "slice" | "select" | "split" | "split_with_sizes" | "unbind" | "narrow" => {
                let x = self.get("self")?;
                let keep = !matches!(plain, "select" | "unbind");
                let all = call.ranges(op, self.outs).ok().and_then(|r| r.each.iter().map(|(from, n)| x.taken(r.dim, *from, *n, keep)).collect());
                all.map_or_else(|| self.alone(values), Ok)
            }
            "cat" | "stack" => {
                let mut parts = call.arg("tensors").tensors().into_iter().map(|(t, _)| (self.read)(t)).collect::<Result<Vec<_>, _>>()?;
                let dim = call.arg("dim").whole().ok_or("cat without a dimension")?.rem_euclid(out.shape.len().max(1) as i64) as usize;
                if plain == "stack" {
                    parts.iter_mut().for_each(|p| p.dims.insert(dim, vec![]));
                }
                let made = Piece::joined(&parts.iter().collect::<Vec<_>>(), dim).ok().filter(|p| p.shape() == out.shape);
                self.or_alone(values, made)
            }
            "expand" | "repeat" => {
                let made = call.repeats_of(&self.get("self")?, out);
                self.or_alone(values, made)
            }
            "_to_copy" if same_type("self") => Ok(vec![self.get("self")?]),
            _ if EACH.contains(&plain) || PAIRS.contains(&plain) && call.args.iter().skip(1).all(|a| a.1.tensors().is_empty()) => {
                let x = self.get("self")?;
                // a sum of negatives is the negative of the sum, and there is no such rule for silu
                let adds = plain == "neg" || matches!(plain, "mul" | "div") && *call.arg("rounding_mode") == Arg::None && same_type("self");
                let made = (adds || x.sums.is_empty()).then(|| values.each(&self.how, &x));
                self.or_alone(values, made)
            }
            _ if PAIRS.contains(&plain) && call.arg("self").tensor().is_some() && call.arg("other").tensor().is_some() => {
                let (a, b) = two("self", "other")?;
                // a rank can add up two parts of a sum by itself
                let sum = (plain == "add" && *call.arg("alpha") == Arg::Number(1.0) && !a.sums.is_empty()).then(|| Piece::reduced(&[&a, &b]).ok()).flatten();
                let made = sum.or_else(|| self.elementwise(values, if *call.arg("rounding_mode") == Arg::None { plain } else { "rounded" }, &a, &b).filter(|p| p.shape() == out.shape));
                self.or_alone(values, made)
            }
            "where" | "masked_fill" => {
                let names = if plain == "where" { ["condition", "self", "other"] } else { ["self", "mask", "value"] };
                let all = names.iter().filter(|n| call.arg(n).tensor().is_some()).map(|n| self.get(n)).collect::<Result<Vec<_>, _>>()?;
                let mut made = all.first().filter(|_| all.iter().all(|p| p.sums.is_empty())).cloned();
                for p in all.iter().skip(1) {
                    made = made.and_then(|m| self.elementwise(values, plain, &m, p));
                }
                self.or_alone(values, made.filter(|p| all.len() > 1 && p.shape() == out.shape))
            }
            "mm" | "bmm" | "mv" | "dot" => {
                let (second, letters) = match plain {
                    "mm" => ("mat2", ["ik", "kj", "ij"]),
                    "bmm" => ("mat2", ["bik", "bkj", "bij"]),
                    "mv" => ("vec", ["ik", "k", "i"]),
                    _ => ("tensor", ["k", "k", ""]),
                };
                let (a, b) = two("self", second)?;
                let made = values.pair("matmul", &self.how, &a, &b, letters);
                self.or_alone(values, made)
            }
            "embedding" => {
                let (ids, table) = two("indices", "weight")?;
                let mut rows = table.clone();
                let row = rows.dims.remove(0);
                // which row a number asks for depends on where the piece of the table begins
                let whole = ids.sums.is_empty() && table.sums.is_empty() && !table.fixed.keys().any(|d| row.iter().any(|r| r.axis == d.axis)) && !row.is_empty();
                let all: String = ('a'..='z').take(out.shape.len()).collect();
                let (la, lb) = all.split_at(ids.dims.len());
                let made = whole.then(|| values.pair("embedding", &format!("{} {row:?}", self.how), &ids, &rows, [la, lb, &all])).flatten();
                self.or_alone(values, made)
            }
            "softmax" | "_softmax" | "log_softmax" | "_log_softmax" | "cumsum" => {
                let x = self.get("self")?;
                let dim = self.dims(&x).filter(|d| d.len() == 1 && x.sums.is_empty() && !x.dims.is_empty()).map(|d| x.dims[d[0]].clone());
                // which dimension that was does not matter after this, and which cells it has does
                let made = dim.map(|d| values.each(&format!("{plain} {} {d:?}", out.dtype), &x));
                self.or_alone(values, made)
            }
            "sum" | "mean" | "amax" | "amin" | "logsumexp" => {
                let x = self.get("self")?;
                let keep = *call.arg("keepdim") == Arg::Bool(true);
                let made = self.dims(&x).and_then(|d| values.along(&format!("{plain} {}", out.dtype), &x, &d, keep, plain == "sum" && same_type("self")));
                self.or_alone(values, made)
            }
            _ if ALONE.contains(&plain) => self.alone(values),
            _ if plain.starts_with("_scaled_dot_product_") && !plain.ends_with("backward") && call.arg("dropout_p").number() == Some(0.0) => self.alone(values),
            _ => unknown(),
        }
    }
}
