//! Whether something depends on the order in which `topk(…, sorted=False)` gives its cells, which PyTorch does not say.
//!
//! ```text
//! v, i = x.topk(2, sorted=False)     x[t, k] with the largest two of each row, in an order of its own for each t
//! p = v.softmax(-1)                  in the same order
//! w[i] * p[..., None]                goes together, since both have it
//! ….sum(1)                           the same for every order
//! v[:, 0]                            depends on it
//! v.sum(0)                           depends on it too: every row has another order
//! ```
//!
//! A run is followed as if the cells were sorted, which is one of the orders that PyTorch can give. That is right for the others if no exchange and
//! no result has an [`Order`]. An operation that has no rule here makes one that is lost for good.

use std::rc::Rc;
use crate::cells::number::{elem, is_whole};
use crate::compute::at;
use crate::compute::shapes::only_shapes;
use crate::compute::uneven::CELLWISE;
use crate::log::{Arg, Call, Tensor};
use crate::log::views::only_views;
use crate::piece::digit::{Digit, Dim, cut, merged, size};

/// The cells that a `topk` chose from one line.
const CHOSEN: &str = "k";
/// The lines, counted through. Each has an order of its own.
const LINE: &str = "line";

/// Where a tensor has the cells of a `topk` whose order is not known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Order {
    /// The line of the `topk`, and the tensor that it made first, which no other one has.
    pub(crate) place: String,
    topk: usize,
    /// What each dimension counts. Whatever is neither chosen cells nor lines is a copy here. An error says which operation made it unknown.
    dims: Result<Vec<Dim>, (String, String)>,
    /// How many cells were chosen from a line, and how many lines there are.
    sizes: [usize; 2],
    /// Whether these are the numbers of the cells, of which no line has one twice.
    distinct: bool,
}

fn has(dim: &[Digit], axis: &str) -> bool {
    dim.iter().any(|d| d.axis == axis)
}

fn is_free(dim: &[Digit]) -> bool {
    dim.iter().all(Digit::is_copy)
}

fn free(n: usize) -> Dim {
    merged([Digit::copies(n)])
}

/// How many numbers of an axis these dimensions count.
fn count<'a>(dims: impl IntoIterator<Item = &'a Dim>, axis: &str) -> usize {
    dims.into_iter().flatten().filter(|d| d.axis == axis).map(|d| d.count).product()
}

/// What an operation does with the order.
enum Kept {
    /// The order is gone, since all chosen cells of a line went into one.
    Gone,
    Dims(Vec<Dim>),
}

struct Operation<'c, 'a> {
    call: &'c Call,
    order: &'c dyn Fn(&Tensor) -> Option<&'a Order>,
}

/// The orders of the results. `order`: those of the operands.
pub(crate) fn after<'a>(call: &Call, outs: &[Rc<Tensor>], order: &dyn Fn(&Tensor) -> Option<&'a Order>) -> Vec<Option<Order>> {
    let plain = call.plain();
    let name = if only_shapes(plain) { plain } else { plain.strip_suffix('_').unwrap_or(plain) };
    let operands: Vec<&Rc<Tensor>> = call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).filter(|t| name != "copy" || call.arg("src").tensor().is_some_and(|s| s.id == t.id)).collect();
    // these read no cell
    let only_shape = name.ends_with("_like") || name.starts_with("new_");
    let Some(first) = operands.iter().filter(|_| !only_shape).find_map(|t| order(t)) else {
        return if name == "topk" && *call.arg("sorted") == Arg::Bool(false) { made(call, outs) } else { vec![None; outs.len()] };
    };
    let one = operands.iter().filter_map(|t| order(t)).all(|o| o.topk == first.topk && o.dims.is_ok());
    let operation = Operation { call, order };
    outs.iter().map(|out| {
        let kept = if one { operation.kept(name, &operands, out) } else { None };
        let dims = match kept {
            Some(Kept::Gone) => return None,
            Some(Kept::Dims(dims)) if first.is_whole(&dims) => Ok(dims),
            // what is said first is where the order was lost
            _ => Err(operands.iter().filter_map(|t| order(t)).find_map(|o| o.dims.clone().err()).unwrap_or_else(|| (plain.to_string(), call.place.clone()))),
        };
        // in a smaller type 256 can be 0
        let distinct = first.distinct && matches!(elem(&out.dtype), "i32" | "i64") && (only_views(name) || matches!(name, "_to_copy" | "clone" | "contiguous" | "detach" | "alias"));
        Some(Order { dims, distinct, ..first.clone() })
    }).collect()
}

/// The two results of `topk(sorted=False)`. One cell has only one order.
fn made(call: &Call, outs: &[Rc<Tensor>]) -> Vec<Option<Order>> {
    let shape = &outs[0].shape;
    let dim = call.arg("dim").whole().unwrap_or(-1).rem_euclid(shape.len().max(1) as i64) as usize;
    let Some(k) = shape.get(dim).copied().filter(|k| *k > 1) else { return vec![None; outs.len()] };
    let mut lines = 1;
    let mut dims: Vec<Dim> = shape.iter().enumerate().rev().map(|(d, n)| {
        if d == dim {
            return Digit::all(CHOSEN, k);
        }
        lines *= n;
        merged([Digit::new(LINE, lines / n.max(&1), *n)])
    }).collect();
    dims.reverse();
    (0..outs.len()).map(|which| Some(Order { place: call.place.clone(), topk: outs[0].id, dims: Ok(dims.clone()), sizes: [k, lines], distinct: which == 1 })).collect()
}

impl Order {
    /// What to say if `what` has it.
    pub(crate) fn text(&self, what: &str) -> String {
        let by = match &self.dims {
            Err((op, place)) if !op.is_empty() => format!(", and {op}{} can depend on it", at(place)),
            _ => String::new(),
        };
        format!("{what} comes from topk(sorted=False){}, whose cells have no order that PyTorch promises{by}. With sorted=True they have one", at(&self.place))
    }

    /// The same cells in a memory that was written to through another tensor.
    pub(crate) fn elsewhere(&self, call: &Call) -> Order {
        Order { dims: Err((call.plain().into(), call.place.clone())), ..self.clone() }
    }

    fn is_whole(&self, dims: &[Dim]) -> bool {
        [count(dims, CHOSEN), count(dims, LINE)] == self.sizes
    }

    /// Whether `dims` are all that count the chosen cells of a line.
    fn all_chosen<'a>(&self, dims: impl IntoIterator<Item = &'a Dim>) -> bool {
        count(dims, CHOSEN) == self.sizes[0]
    }
}

impl<'a> Operation<'_, 'a> {
    fn dims(&self, t: &Tensor) -> Option<&'a Vec<Dim>> {
        (self.order)(t)?.dims.as_ref().ok()
    }

    fn operand(&self, name: &str) -> Option<(&Tensor, Option<&'a Vec<Dim>>)> {
        let t = self.call.arg(name).tensor()?;
        Some((t, self.dims(t)))
    }

    fn place(&self, name: &str, n: usize) -> Option<usize> {
        Some(self.call.arg(name).whole()?.rem_euclid(n.max(1) as i64) as usize)
    }

    /// `None` if it can depend on the order, or if that is not known.
    fn kept(&self, op: &str, operands: &[&Rc<Tensor>], out: &Tensor) -> Option<Kept> {
        let one = || match operands {
            [x] => Some((&***x, self.dims(x)?)),
            _ => None,
        };
        let dims = match op {
            "copy" | "expand" => self.together(operands, &out.shape)?,
            _ if CELLWISE.contains(&op) => self.together(operands, &out.shape)?,
            "view" | "_unsafe_view" | "reshape" | "_reshape_alias" | "flatten" | "unflatten" | "squeeze" | "unsqueeze" | "squeeze_" | "unsqueeze_" => shaped(one()?.1, &out.shape)?,
            "t" => one()?.1.iter().rev().cloned().collect(),
            "transpose" => {
                let mut dims = one()?.1.clone();
                let (a, b) = (self.place("dim0", dims.len())?, self.place("dim1", dims.len())?);
                dims.swap(a, b);
                dims
            }
            "permute" => {
                let (x, Arg::List(order)) = (one()?.1, self.call.arg("dims")) else { return None };
                order.iter().map(|d| x.get(d.whole()?.rem_euclid(x.len() as i64) as usize).cloned()).collect::<Option<_>>()?
            }
            "slice" | "narrow" | "split" | "split_with_sizes" | "select" | "unbind" => {
                let mut dims = one()?.1.clone();
                let d = self.place("dim", dims.len())?;
                if matches!(op, "select" | "unbind") {
                    is_free(&dims.remove(d)).then_some(dims)?
                } else {
                    let n = *out.shape.get(d)?;
                    if n != size(&dims[d]) {
                        is_free(&dims[d]).then(|| dims[d] = free(n))?;
                    }
                    dims
                }
            }
            "softmax" | "_softmax" | "_safe_softmax" => {
                let (x, dims) = one()?;
                let order = (self.order)(x)?;
                let own = &dims[self.place("dim", dims.len())?];
                (is_free(own) || order.all_chosen([own])).then(|| dims.clone())?
            }
            "sum" | "amax" | "amin" | "mean" | "logsumexp" => return self.reduced(one()?.0),
            "mm" => return self.product(("self", "mat2"), ["ic", "cj", "ij"]),
            "bmm" => return self.product(("self", "mat2"), ["bic", "bcj", "bij"]),
            "mv" => return self.product(("self", "vec"), ["ic", "c", "i"]),
            "dot" => return self.product(("self", "tensor"), ["c", "c", ""]),
            "embedding" => self.rows("weight", "indices", 0)?,
            "index_select" => self.rows("self", "index", self.place("dim", self.operand("self")?.0.shape.len())?)?,
            "index" => {
                let Arg::List(all) = self.call.arg("indices") else { return None };
                let mut given = all.iter().enumerate().filter(|(_, a)| **a != Arg::None);
                let (Some((dim, at)), None) = (given.next(), given.next()) else { return None };
                self.rows_at("self", at.tensor()?, dim)?
            }
            "gather" => {
                let ((_, None), (_, Some(at))) = (self.operand("self")?, self.operand("index")?) else { return None };
                let d = self.place("dim", at.len())?;
                // along another dimension than `dim`, the order would say which cell of `self` is read
                (0..at.len()).all(|k| k == d || !has(&at[k], CHOSEN)).then(|| at.clone())?
            }
            "scatter" | "scatter_add" if *self.call.arg("reduce") == Arg::None => return self.scattered(op == "scatter_add"),
            _ => return None,
        };
        Some(Kept::Dims(dims))
    }

    /// Cell by cell, with dimensions paired from the last one on. All that have the order must have it in the same place, and a tensor without it
    /// only one cell there.
    fn together(&self, all: &[&Rc<Tensor>], shape: &[usize]) -> Option<Vec<Dim>> {
        let dim = |t: &Tensor, back: usize| t.shape.len().checked_sub(back + 1);
        (0..shape.len()).map(|d| {
            let back = shape.len() - 1 - d;
            let mut own = all.iter().filter_map(|t| self.dims(t).map(|x| dim(t, back).map_or(vec![], |k| x[k].clone())));
            let first = own.next()?;
            let same = |x: &Dim| is_free(x) && is_free(&first) || *x == first;
            if !own.all(|x| same(&x)) {
                return None;
            }
            if is_free(&first) {
                return Some(free(shape[d]));
            }
            let alone = |t: &Tensor| dim(t, back).is_none_or(|k| t.shape[k] == 1);
            (!has(&first, CHOSEN) || all.iter().all(|t| self.dims(t).is_some() || alone(t))).then_some(first)
        }).collect()
    }

    fn reduced(&self, x: &Tensor) -> Option<Kept> {
        let (order, dims) = ((self.order)(x)?, self.dims(x)?);
        let place = |d: &Arg| Some(d.whole()?.rem_euclid(dims.len().max(1) as i64) as usize);
        let gone: Vec<usize> = match self.call.arg("dim") {
            Arg::List(all) if !all.is_empty() => all.iter().map(place).collect::<Option<_>>()?,
            Arg::List(_) | Arg::None => (0..dims.len()).collect(),
            d => vec![place(d)?],
        };
        if order.all_chosen(gone.iter().map(|d| &dims[*d])) {
            return Some(Kept::Gone);
        }
        let keep = *self.call.arg("keepdim") == Arg::Bool(true);
        Some(Kept::Dims(dims.iter().enumerate().filter(|(k, _)| keep || !gone.contains(k)).map(|(k, d)| if gone.contains(&k) { vec![] } else { d.clone() }).collect()))
    }

    /// A sum over `c`. `names`: the dimensions of both operands and of the result.
    fn product(&self, (a, b): (&str, &str), names: [&str; 3]) -> Option<Kept> {
        let ((_, x), (_, y)) = (self.operand(a)?, self.operand(b)?);
        let of = |dims: Option<&'a Vec<Dim>>, names: &str, c: char| names.find(c).and_then(|k| Some(&dims?[k]));
        // the dimensions that both operands have
        for c in names[0].chars().filter(|c| names[1].contains(*c)) {
            match (of(x, names[0], c), of(y, names[1], c)) {
                (Some(p), Some(q)) => (p == q || is_free(p) && is_free(q)).then_some(())?,
                (Some(p), None) | (None, Some(p)) => (!has(p, CHOSEN)).then_some(())?,
                (None, None) => return None,
            }
        }
        let one = |c: char| of(x, names[0], c).or(of(y, names[1], c));
        // otherwise two lines meet, and each has its own order
        if x.is_some() && y.is_some() && !['i', 'j'].into_iter().filter_map(one).all(|d| is_free(d)) {
            return None;
        }
        let order = [a, b].into_iter().find_map(|n| (self.order)(self.call.arg(n).tensor()?))?;
        if order.all_chosen(one('c')) {
            return Some(Kept::Gone);
        }
        let sizes = |c: char| [(a, names[0]), (b, names[1])].into_iter().find_map(|(n, names)| self.call.arg(n).tensor()?.shape.get(names.find(c)?).copied());
        names[2].chars().map(|c| one(c).cloned().or_else(|| Some(free(sizes(c)?)))).collect::<Option<_>>().map(Kept::Dims)
    }

    fn rows(&self, table: &str, at: &str, dim: usize) -> Option<Vec<Dim>> {
        self.rows_at(table, self.call.arg(at).tensor()?, dim)
    }

    /// `table[:, at]`: each cell of `at` alone says what is in its place.
    fn rows_at(&self, table: &str, at: &Tensor, dim: usize) -> Option<Vec<Dim>> {
        let ((table, None), own) = (self.operand(table)?, self.dims(at)?) else { return None };
        if !is_whole(elem(&at.dtype)) {
            return None;
        }
        let around = |n: &[usize]| n.iter().map(|n| free(*n)).collect::<Vec<_>>();
        Some([around(table.shape.get(..dim)?), own.clone(), around(table.shape.get(dim + 1..)?)].concat())
    }

    /// `zeros.scatter(-1, i, v)`: every cell of `v` goes to a place that `i` says. If two go to one place, only their sum has no order.
    fn scattered(&self, adds: bool) -> Option<Kept> {
        let ((_, None), (at, Some(own))) = (self.operand("self")?, self.operand("index")?) else { return None };
        let d = self.place("dim", own.len())?;
        let order = (self.order)(at)?;
        let fits = match self.operand("src") {
            Some((src, Some(dims))) => src.shape == at.shape && (0..own.len()).all(|k| dims[k] == own[k] || is_free(&dims[k]) && is_free(&own[k])) && (adds || order.distinct),
            Some((_, None)) => false,
            // the same number goes to all of them
            None => true,
        };
        // with other cells in this dimension, one number is there several times
        let alone = own[d] == Digit::all(CHOSEN, order.sizes[0]);
        (fits && (alone || adds && order.all_chosen([&own[d]]) && !has(&own[d], LINE))).then_some(Kept::Gone)
    }
}

/// The same cells in a row in another shape.
fn shaped(dims: &[Dim], shape: &[usize]) -> Option<Vec<Dim>> {
    let (mut rest, mut out) = (dims.concat(), vec![]);
    for n in shape.iter().rev() {
        let (outer, inner) = cut(&rest, *n)?;
        out.push(merged(inner));
        rest = outer;
    }
    out.reverse();
    (size(&rest) == 1).then_some(out)
}

#[cfg(test)]
mod tests {
    use test_case::test_case;

    /// Each of three tokens takes the rows of two of four experts.
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, e:4} f32 ^
  chip:ld2: load w ← ext → w : {e:4, h:5} f32 ^
  chip:e1: topk x[t, e] over=e k=best:2 → v : {t:3, best:2} f32 ^, i : {t:3, best:2} i32 ^  after(chip:ld1)
  chip:e2: softmax v[t, best] over=best → p : {t:3, best:2} f32 ^  after(chip:e1)
  chip:e3: lookup w[e, h], i[t, best] axis=e → r : {t:3, best:2, h:5} f32 ^  after(chip:ld2, chip:e1)
";

    const TOPK: &str = "topk(self=%0, k=2, dim=-1, largest=true, sorted=false) -> [%2:float32[3,2]&2, %3:int64[3,2]&3]";
    const SOFTMAX: &str = "_softmax(self=%2, dim=-1, half_to_float=false) -> %4:float32[3,2]&4";
    const ROWS: &str = "index(self=%1, indices=[%3]) -> %5:float32[3,2,5]&5";
    const SHARE: &str = "unsqueeze(self=%4, dim=2) -> %6:float32[3,2,1]&4";

    /// `line`: the lines that make y in the system.
    fn said(line: &str, run: &[&str]) -> String {
        let run: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let log = format!("moonlet recording 1\nrank 0 of 1\ninput x %0:float32[3,4]&0 at [0,0]\ninput w %1:float32[4,5]&1 at [0,0]\n{run}result %9 @ f.py:2\nfinished\n");
        let mut after = "chip:ld1, chip:ld2, chip:e1, chip:e2, chip:e3".to_string();
        let lines: String = line.lines().enumerate().map(|(k, l)| {
            let line = format!("  chip:e{}: {l}  after({after})\n", k + 4);
            after += &format!(", chip:e{}", k + 4);
            line
        }).collect();
        let system = moonlet::System::parse("s", &format!("{SYSTEM}{lines}  return y\n")).unwrap();
        match crate::follow(&system, &[(String::new(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }.into()
    }

    const MIXED: &str = "matmul p[t, best], r[t, best, h] contract=best → y : {t:3, h:5} f32 ^";
    const MUL: &str = "mul(self=%5, other=%6) -> %7:float32[3,2,5]&7";

    /// The experts that a token takes are added up with their shares.
    #[test_case(&[SHARE, MUL, "sum(self=%7, dim=[1], keepdim=false, dtype=none) -> %9:float32[3,5]&9"] => "looks equal"; "times the share, and added up")]
    #[test_case(&["unsqueeze(self=%4, dim=1) -> %6:float32[3,1,2]&4", "bmm(self=%6, mat2=%5) -> %7:float32[3,1,5]&7", "squeeze(self=%7, dim=1) -> %9:float32[3,5]&7"] => "matches"; "as a product")]
    #[test_case(&["transpose(self=%5, dim0=1, dim1=2) -> %6:float32[3,5,2]&5", "unsqueeze(self=%4, dim=2) -> %7:float32[3,2,1]&4", "bmm(self=%6, mat2=%7) -> %8:float32[3,5,1]&8", "view(self=%8, size=[3, 5]) -> %9:float32[3,5]&8"] => "matches"; "as a product the other way round")]
    #[test_case(&[SHARE, "mul(self=%5, other=%5) -> %7:float32[3,2,5]&7", "sum(self=%7, dim=[1], keepdim=false, dtype=none) -> %9:float32[3,5]&9"] => "different"; "another factor")]
    #[test_case(&["select(self=%5, dim=1, index=0) -> %6:float32[3,5]&5", "select(self=%5, dim=1, index=1) -> %7:float32[3,5]&5", "select(self=%4, dim=1, index=0) -> %10:float32[3]&4", "select(self=%4, dim=1, index=1) -> %11:float32[3]&4", "unsqueeze(self=%10, dim=1) -> %12:float32[3,1]&4", "unsqueeze(self=%11, dim=1) -> %13:float32[3,1]&4", "mul(self=%6, other=%12) -> %14:float32[3,5]&14", "mul(self=%7, other=%13) -> %15:float32[3,5]&15", "add(self=%14, other=%15, alpha=1) -> %9:float32[3,5]&9"] => "unclear"; "one after the other, of which the order is not followed")]
    fn experts(run: &[&str]) -> String {
        said(MIXED, &[&[TOPK, SOFTMAX, ROWS], run].concat())
    }

    /// What depends on the order is what the plan has if the cells are sorted, and that is not promised.
    #[test_case("scale v[t, best] by=1 → y : {t:3, best:2} f32 ^", &["alias(self=%2) -> %9:float32[3,2]&2"]; "the cells themselves")]
    #[test_case("select v[t, best] axis=best index=0 → y : {t:3} f32 ^", &["select(self=%2, dim=1, index=0) -> %9:float32[3]&2"]; "the first of them")]
    #[test_case("select r[t, best, h] axis=best index=1 → y : {t:3, h:5} f32 ^", &[ROWS, "select(self=%5, dim=1, index=1) -> %9:float32[3,5]&5"]; "the row of the second")]
    #[test_case("sum v[t, best] over=t → y : {best:2} f32 ^", &["sum(self=%2, dim=[0], keepdim=false, dtype=none) -> %9:float32[2]&9"]; "a sum over the lines, each of which has an order of its own")]
    #[test_case("softmax v[t, best] over=t → a : {t:3, best:2} f32 ^\nsum a[t, best] over=best → y : {t:3} f32 ^", &["_softmax(self=%2, dim=0, half_to_float=false) -> %5:float32[3,2]&5", "sum(self=%5, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"]; "a softmax over the lines")]
    fn depends_on_the_order(line: &str, run: &[&str]) {
        let run = |sorted: &str| said(line, &[&[TOPK.replace("sorted=false", sorted).as_str()], run].concat());
        assert_eq!((run("sorted=true"), run("sorted=false")), ("matches".into(), "unclear".into()));
    }

    /// Whether the cells of `v` or `i` can be used so that the order has gone from %9. What the plan has does not matter.
    #[test_case(&["sum(self=%2, dim=none, dtype=none) -> %9:float32[]&9"] => true; "the sum of all")]
    #[test_case(&["view(self=%2, size=[6]) -> %4:float32[6]&2", "sum(self=%4, dim=[0], keepdim=false, dtype=none) -> %9:float32[]&9"] => true; "the sum of all in one row")]
    #[test_case(&["t(self=%2) -> %4:float32[2,3]&2", "amax(self=%4, dim=[0], keepdim=false) -> %9:float32[3]&9"] => true; "the largest, after a turn")]
    #[test_case(&["t(self=%2) -> %4:float32[2,3]&2", "amax(self=%4, dim=[1], keepdim=false) -> %9:float32[2]&9"] => false; "the largest of the lines")]
    #[test_case(&["mul(self=%2, other=%2) -> %4:float32[3,2]&4", "sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => true; "the squares")]
    #[test_case(&["slice(self=%2, dim=0, start=1, end=3, step=1) -> %4:float32[2,2]&2", "sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %9:float32[2]&9"] => false; "some lines, which are not followed")]
    #[test_case(&["slice(self=%0, dim=1, start=0, end=2, step=1) -> %4:float32[3,2]&0", "mul(self=%2, other=%4) -> %5:float32[3,2]&5", "sum(self=%5, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => false; "times other cells")]
    #[test_case(&["slice(self=%0, dim=1, start=0, end=1, step=1) -> %4:float32[3,1]&0", "mul(self=%2, other=%4) -> %5:float32[3,2]&5", "sum(self=%5, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => true; "times one cell for each line")]
    #[test_case(&["t(self=%2) -> %4:float32[2,3]&2", "mm(self=%2, mat2=%4) -> %9:float32[3,3]&9"] => false; "each line with each other one")]
    #[test_case(&["unsqueeze(self=%2, dim=1) -> %4:float32[3,1,2]&2", "mul(self=%4, other=%2) -> %5:float32[3,3,2]&5", "sum(self=%5, dim=[2], keepdim=false, dtype=none) -> %9:float32[3,3]&9"] => false; "each line with each other one, cell by cell")]
    #[test_case(&["unsqueeze(self=%2, dim=1) -> %4:float32[3,1,2]&2", "unsqueeze(self=%2, dim=2) -> %5:float32[3,2,1]&2", "bmm(self=%4, mat2=%5) -> %6:float32[3,1,1]&6", "view(self=%6, size=[3]) -> %9:float32[3]&6"] => true; "each line with itself")]
    #[test_case(&["slice(self=%1, dim=0, start=0, end=2, step=1) -> %4:float32[2,5]&1", "mm(self=%2, mat2=%4) -> %9:float32[3,5]&9"] => false; "a product with rows in another order")]
    #[test_case(&[TOPK2, "mul(self=%2, other=%7) -> %5:float32[3,2]&5", "sum(self=%5, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => false; "with another topk, which has its own order")]
    #[test_case(&["gather(self=%0, dim=1, index=%3) -> %4:float32[3,2]&4", "sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => true; "read again at the numbers")]
    #[test_case(&["t(self=%0) -> %5:float32[4,3]&0", "gather(self=%5, dim=0, index=%3) -> %4:float32[3,2]&4", "sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => false; "read at the numbers as rows")]
    #[test_case(&[ZEROS, "scatter_(self=!%5, dim=1, index=%3, src=%2) -> %5", ALIAS] => true; "each to its place")]
    #[test_case(&[ZEROS, "_to_copy(self=%3, dtype=?dtype) -> %4:int8[3,2]&4", "_to_copy(self=%4, dtype=?dtype) -> %6:int64[3,2]&6", "scatter_(self=!%5, dim=1, index=%6, src=%2) -> %5", ALIAS] => false; "to a place that went through a small type")]
    #[test_case(&[ZEROS, "_to_copy(self=%3, dtype=?dtype) -> %4:int32[3,2]&4", "_to_copy(self=%4, dtype=?dtype) -> %6:int64[3,2]&6", "scatter_(self=!%5, dim=1, index=%6, src=%2) -> %5", ALIAS] => true; "to a place that went through another type")]
    #[test_case(&[ZEROS, "scatter_(self=!%5, dim=1, index=%3, value=1.0) -> %5", ALIAS] => true; "a number to each place")]
    #[test_case(&[ZEROS, "slice(self=%0, dim=1, start=0, end=2, step=1) -> %4:float32[3,2]&0", "scatter_(self=!%5, dim=1, index=%3, src=%4) -> %5", ALIAS] => false; "other cells to these places")]
    #[test_case(&[ZEROS, "floor_divide(self=%3, other=2) -> %4:int64[3,2]&4", "scatter_(self=!%5, dim=1, index=%4, src=%2) -> %5", ALIAS] => false; "two to one place")]
    #[test_case(&[ZEROS, "mul(self=%3, other=0) -> %4:int64[3,2]&4", "scatter_(self=!%5, dim=1, index=%4, src=%2) -> %5", ALIAS] => false; "all to one place")]
    #[test_case(&[ZEROS, "mul(self=%3, other=0) -> %4:int64[3,2]&4", "scatter_add_(self=!%5, dim=1, index=%4, src=%2) -> %5", ALIAS] => true; "all to one place, where they are added up")]
    #[test_case(&[ZEROS, "slice(self=%5, dim=1, start=0, end=2, step=1) -> %4:float32[3,2]&5", "copy_(self=!%4, src=%2, non_blocking=false) -> %4", "sum(self=%5, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9"] => false; "written into a larger tensor")]
    #[test_case(&["amax(self=%2, dim=[0], keepdim=false) -> %4:float32[2]&4", "sum(self=%4, dim=[0], keepdim=false, dtype=none) -> %9:float32[]&9"] => false; "the largest of the lines, added up")]
    #[test_case(&["view(self=%2, size=[1, 1, 6]) -> %4:float32[1,1,6]&2", "expand(self=%4, size=[6, 1, 6]) -> %5:float32[6,1,6]&2", "view(self=%2, size=[6, 1, 1]) -> %6:float32[6,1,1]&2", "expand(self=%6, size=[6, 6, 1]) -> %7:float32[6,6,1]&2", "bmm(self=%5, mat2=%7) -> %9:float32[6,1,1]&9"] => false; "each cell with the sum of all")]
    #[test_case(&[ZEROS, "scatter_add_(self=!%5, dim=0, index=%3, src=%2) -> %5", ALIAS] => false; "added up along another dimension")]
    #[test_case(&["zeros(size=[2, 3], dtype=none) -> %5:float32[2,3]&5", "t(self=%5) -> %4:float32[3,2]&5", "copy_(self=!%4, src=%2, non_blocking=false) -> %4", "sum(self=%5, dim=[1], keepdim=false, dtype=none) -> %9:float32[2]&9"] => false; "written through a turned view")]
    #[test_case(&["cumsum(self=%2, dim=1) -> %4:float32[3,2]&4", "sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %9:float32[3]&9"] => false; "an operation without a rule")]
    #[test_case(&["zeros_like(self=%2) -> %9:float32[3,2]&9"] => true; "only the shape")]
    fn has_gone(run: &[&str]) -> bool {
        let text: String = [&[TOPK], run].concat().iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let text = format!("moonlet recording 1\nrank 0 of 1\ninput x %0:float32[3,4]&0 at [0,0]\ninput w %1:float32[4,5]&1 at [0,0]\n{text}result %9 @ f.py:2\nfinished\n");
        let system = moonlet::System::parse("s", &format!("{SYSTEM}  return p\n")).unwrap();
        let known = moonlet::ops::known();
        let (crate::Answer::Different(found) | crate::Answer::Unclear(found) | crate::Answer::LooksEqual(found)) = crate::follow(&system, &[(String::new(), text)], &known).unwrap() else { panic!() };
        !found.iter().any(|f| f.text.starts_with("the result comes from topk(sorted=False) at f.py:1, whose cells have no order"))
    }

    const TOPK2: &str = "topk(self=%0, k=2, dim=-1, largest=true, sorted=false) -> [%7:float32[3,2]&7, %8:int64[3,2]&8]";
    const ZEROS: &str = "zeros_like(self=%0) -> %5:float32[3,4]&5";
    const ALIAS: &str = "alias(self=%5) -> %9:float32[3,4]&5";

    /// One cell has one order.
    #[test]
    fn the_largest_alone() {
        assert_eq!(said("scale x[t, e] by=1 → z : {t:3, e:4} f32 ^\ntopk x[t, e] over=e k=one:1 → y : {t:3, one:1} f32 ^, j : {t:3, one:1} i32 ^", &["topk(self=%0, k=1, dim=-1, largest=true, sorted=false) -> [%9:float32[3,1]&2, %3:int64[3,1]&3]"]), "matches");
    }

    /// Two ranks that choose the same cells can have them in two orders.
    #[test_case("sorted=true" => "matches"; "sorted")]
    #[test_case("sorted=false" => "unclear"; "not sorted")]
    fn an_exchange(sorted: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2/chip, e:4} f32\n  chip:e1: topk x[t/chip, e] over=e k=best:2 → v : {t:2/chip, best:2} f32, i : {t:2/chip, best:2} i32  after(chip:ld1)\n  nvswitch:ag1: all_gather v group=chip axis=t order=[0 1] → a : {t:2, best:2} f32 ^  after(chip:e1)\n  chip:e2: sum a[t, best] over=best → y : {t:2} f32 ^  after(nvswitch:ag1)\n  return y\n";
        let log = |r: usize| (String::new(), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[1,4]&0 at [{r},0]\naten::topk(self=%0, k=2, dim=-1, largest=true, {sorted}) -> [%1:float32[1,2]&1, %2:int64[1,2]&2] @ f.py:1\nbegin 0 c10d::_allgather_base_(output_tensor=%3:float32[2,2]&3, input_tensor=%1) group 0 [0,1] @ f.py:2\nwaited 0\naten::sum(self=%3, dim=[1], keepdim=false, dtype=none) -> %4:float32[2]&4 @ f.py:3\nresult %4 @ f.py:4\nfinished\n"));
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches",
            crate::Answer::Unclear(found) if found[0].text.starts_with("the all_gather comes from topk(sorted=False) at f.py:1") => "unclear",
            other => panic!("{other:?}"),
        }.into()
    }
}
