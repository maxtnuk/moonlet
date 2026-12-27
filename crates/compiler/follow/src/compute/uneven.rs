//! Rows of a whole tensor, for pieces that are no equal part of an axis: 5 tokens on two ranks are 3 and 2, or 3 and 3 with a row of zeros.
//!
//! ```text
//! a = x[3:5]                rows 3 .. 5 of x
//! b = F.pad(a, (0,0,0,1))   rows 3 .. 6 of x, where row 5 is 0
//! c = F.silu(b)             rows 3 .. 6 of silu(x), where row 5 is 0
//! c.sum(0)                  the second part of the sum of silu(x) over its rows
//! w[3:5].T @ a              the second part of w.T @ x, which is a sum over the rows
//! ```
//!
//! What an operation makes is asked for the whole tensor, because one that does the same to every row can come before the cut or after it. One
//! that is not known to be of this kind makes nothing known.
//!
//! Of the padding only "all zero" is kept, or "all −∞" for a softmax: a sum needs zeros there, and a gather whose padding is cut off later does not.

use crate::compute::{Computer, Known, Lost, Made, Proof, Step};
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed};
use crate::system::Program;
use crate::system::chains::Reader;
use std::rc::Rc;

/// The rows `start .. start + len` of an axis with `size` cells. Those after its end are padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    /// `size`, if there is nothing but padding.
    pub(crate) start: usize,
    pub(crate) len: usize,
    pub(crate) size: usize,
    /// Whether all cells of the padding are 0. True without padding.
    pub(crate) zero: bool,
    /// Whether all cells of the padding are −∞, which a softmax over the rows makes 0.
    pub(super) low: bool,
}

impl Span {
    pub(crate) fn new(start: usize, len: usize, size: usize, zero: bool) -> Span {
        let start = if len == 0 { size } else { start.min(size) };
        Span { start, len, size, zero: zero || start + len <= size, low: false }
    }

    /// `3 to 5`, as in a slice.
    fn text(&self) -> String {
        format!("{} to {}", self.start, self.end())
    }

    /// The end of the rows that are no padding.
    pub(crate) fn end(&self) -> usize {
        (self.start + self.len).min(self.size)
    }

    /// Whether both are the same rows, whatever is in the padding.
    pub(crate) fn same_rows(&self, other: &Span) -> bool {
        (self.start, self.len, self.size) == (other.start, other.len, other.size)
    }

    /// Whether these are all rows, and maybe padding.
    pub(super) fn is_all(&self) -> bool {
        self.start == 0 && self.end() == self.size
    }

    fn is_padded(&self) -> bool {
        self.start + self.len > self.size
    }

    /// Both together, if the other one goes on where this one ends.
    fn and(&self, next: &Span) -> Option<Span> {
        let fits = self.size == next.size && next.start == self.end();
        match (self.len, next.len) {
            (_, 0) => Some(*self),
            (0, _) => Some(*next),
            _ => fits.then(|| Span::new(self.start, self.len + next.len, self.size, self.zero && next.zero)),
        }
    }
}

pub(super) type Rows<'t> = (&'t Rc<Tensor>, Uneven);

/// `dim` is the dimension of the rows.
#[derive(Debug, Clone)]
pub(crate) struct Uneven {
    /// The tensor with all rows and no padding.
    pub(crate) whole: Result<Vec<Piece>, Box<Step>>,
    pub(crate) dim: usize,
    pub(crate) span: Span,
    pub(crate) why: Lost,
}

impl Uneven {
    /// An even piece as rows of the whole axis.
    pub(crate) fn of(p: &Piece, dim: usize, axis: &str, size: usize, why: &Lost) -> Option<Uneven> {
        if size < 2 || p.dims.iter().enumerate().any(|(k, d)| k != dim && d.iter().any(|d| d.axis == axis)) {
            return None;
        }
        let mut whole = p.clone();
        whole.fixed.retain(|d, _| d.axis != axis);
        whole.dims[dim] = Digit::all(axis, size);
        let own: Vec<(&Digit, &usize)> = p.fixed.iter().filter(|(d, _)| d.axis == axis).collect();
        let (start, len) = match own[..] {
            [] if p.dims[dim] == whole.dims[dim] => (0, size),
            [(d, k)] if d.inner * d.count == size && p.dims[dim] == Digit::all(axis, d.inner) => (k * d.inner, d.inner),
            _ => return None,
        };
        Some(Uneven { whole: Ok(vec![whole]), dim, span: Span::new(start, len, size, true), why: why.clone() })
    }

    /// These rows, with the pieces of `other` too if that has the same rows.
    pub(crate) fn or(mut self, other: Uneven) -> Uneven {
        if let (true, Ok(all), Ok(more)) = (self.span == other.span, &mut self.whole, other.whole) {
            all.extend(more.into_iter().filter(|p| !all.contains(p)).collect::<Vec<_>>());
        }
        self
    }

    /// Even pieces as rows of the axis that this one has rows of. It can have several names, before and after a rename.
    pub(crate) fn even(&self, all: &[Piece], why: &Lost) -> Option<Uneven> {
        let axes: Vec<&str> = self.whole.as_ref().ok()?.iter().filter_map(|p| self.axis(p)).collect();
        all.iter().flat_map(|p| axes.iter().filter_map(|a| Uneven::of(p, self.dim, a, self.span.size, why))).reduce(Uneven::or)
    }

    /// The value itself if this has all of its rows, the piece if these rows are an equal part, and else these rows.
    pub(crate) fn plain(self) -> Made {
        let Span { start, len, size, .. } = self.span;
        if (start, len) == (0, size) {
            return self.whole.map_or_else(|s| Made::Step(*s), |all| Made::Value(Ok(all)));
        }
        if let Ok(all) = &self.whole {
            let even: Vec<Piece> = all.iter().filter_map(|p| p.taken(self.dim, start, len, true)).collect();
            if !even.is_empty() {
                return Made::Value(Ok(even));
            }
        }
        Made::Step(Step::Uneven(Box::new(self)))
    }

    /// The cut is the reason only if all that came after it is in the plan.
    pub(super) fn lost(&self, program: &Program, reader: Reader, place: &str) -> Lost {
        match &self.whole {
            Ok(_) => self.why.clone(),
            Err(step) => self.why.because_of(step.lost(program, reader, place)),
        }
    }

    /// Whether these are rows of a value of the system, which can have padding along another axis itself.
    fn is_value(&self) -> bool {
        self.whole.as_ref().map_or_else(|s| matches!(&**s, Step::Uneven(u) if u.is_value()), |_| true)
    }

    /// The axis of the rows, as each piece calls it.
    pub(crate) fn axis<'p>(&self, p: &'p Piece) -> Option<&'p str> {
        match &p.dims[self.dim][..] {
            [d] if d.inner == 1 && d.count == self.span.size && !d.is_copy() => Some(&d.axis),
            _ => None,
        }
    }

    /// These rows as those of dimension `dim` of a tensor. Two dimensions with one cell each can change places.
    pub(super) fn along(mut self, dim: usize, shape: &[usize]) -> Option<Uneven> {
        if dim != self.dim {
            if [shape.get(dim)?, &shape[self.dim]] != [&1, &1] {
                return None;
            }
            self.whole.as_mut().ok()?.iter_mut().for_each(|p| p.dims.swap(dim, self.dim));
            self.dim = dim;
        }
        Some(self)
    }

    pub(crate) fn joined(parts: Vec<Uneven>) -> Option<Uneven> {
        let mut parts = parts.into_iter();
        let mut all = parts.next()?;
        for p in parts {
            let (Ok(own), Ok(next)) = (&mut all.whole, &p.whole) else { return None };
            own.retain(|a| next.contains(a));
            if own.is_empty() || all.dim != p.dim {
                return None;
            }
            all.span = all.span.and(&p.span)?;
        }
        Some(all)
    }

    /// With `n` rows of padding after it, of zeros or of something else.
    fn padded(mut self, n: usize, zeros: bool) -> Option<Uneven> {
        let Span { start, len, size, zero, .. } = self.span;
        (n == 0 || self.span.end() == size).then(|| {
            self.span = Span::new(start, len + n, size, zero && zeros);
            self
        })
    }

    fn part(mut self, from: usize, n: usize) -> Uneven {
        let Span { start, size, zero, .. } = self.span;
        self.span = Span::new(start + from, n, size, zero);
        self
    }
}

impl Program {
    /// Which piece of the axis these rows are, for each way in which the system divides it. Ranks that have only padding can be any of the last
    /// ones, and then it is the one that the system gives this rank.
    pub(crate) fn numbers(&self, axis: &str, span: &Span, rank: usize) -> Vec<(Digit, usize)> {
        self.uneven.iter().filter(|(d, size)| d.axis == axis && *size == span.size).flat_map(|(d, size)| {
            let all: Vec<usize> = (0..d.count).filter(|k| ((k * d.inner).min(*size), ((k + 1) * d.inner).min(*size)) == (span.start, span.end())).collect();
            let own = self.own[rank].get(d).copied().filter(|k| all.contains(k));
            own.map_or(all, |k| vec![k]).into_iter().map(|k| (d.clone(), k))
        }).collect()
    }

    /// The same part of a sum over an axis, as the system counts the parts. Of 7 rows, the last one is also the last of three pieces of 3.
    pub(crate) fn counted_with_padding(&self, p: &Piece, rank: usize) -> Vec<Piece> {
        let digits = p.sums.iter().flatten().filter(|(d, _)| self.uneven.iter().any(|(u, size)| u.axis == d.axis && *size == d.inner * d.count));
        digits.flat_map(|(d, k)| self.numbers(&d.axis, &Span::new(k * d.inner, d.inner, d.inner * d.count, true), rank).into_iter().map(move |n| (d, n))).map(|(d, n)| {
            let sums = p.sums.iter().map(|s| s.iter().map(|(x, k)| if x == d { n.clone() } else { (x.clone(), *k) }).collect::<Fixed>());
            Piece { sums: sums.collect(), ..p.clone() }
        }).collect()
    }
}

/// Operations that do the same to each cell, or to two cells in the same place.
pub(crate) const CELLWISE: [&str; 37] = [
    "silu", "sigmoid", "tanh", "softplus", "gelu", "relu", "leaky_relu", "exp", "log", "erf", "cos", "sin", "sqrt", "abs", "neg", "square", "pow", "rsqrt", "reciprocal", "mul", "div", "add", "sub", "rsub", "maximum", "minimum", "clamp", "clamp_min", "clamp_max",
    "masked_fill", "where", "_to_copy", "clone", "contiguous", "detach", "alias", "lift_fresh",
];

pub(super) fn is_attention(op: &str) -> bool {
    op.starts_with("_scaled_dot_product_") && !op.ends_with("backward")
}

impl Computer<'_> {
    pub(super) fn uneven_of(&self, t: &Tensor) -> Option<Uneven> {
        if let Some(Step::Uneven(u)) = (self.step)(t) { Some(*u) } else { None }
    }

    pub(super) fn same(&self, t: &Tensor) -> Option<Made> {
        (self.step)(t).map(Made::Step).or_else(|| Some(Made::Value(Ok(self.known(t).ok()?))))
    }

    fn dimension(&self, name: &str, n: usize) -> Option<usize> {
        self.call.arg(name).whole().map(|d| d.rem_euclid(n.max(1) as i64) as usize)
    }

    /// What an operation makes of such rows. `None` if nothing is known of it.
    pub(super) fn uneven(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let op = self.op().strip_suffix('_').unwrap_or(self.op());
        match op {
            "slice" | "narrow" | "split" | "split_with_sizes" => self.rows_taken(outs).or_else(|| self.each_row(op, outs)),
            "cat" => self.rows_joined(outs[0]).or_else(|| self.each_row(op, outs)),
            "constant_pad_nd" => self.rows_padded(outs[0]),
            "masked_fill" => self.rows_hidden(outs[0]).or_else(|| self.each_row(op, outs)),
            "softmax" | "_softmax" | "_safe_softmax" => self.rows_weighed(outs).or_else(|| self.each_row(op, outs)),
            "sum" => self.rows_added(outs).or_else(|| self.each_row(op, outs)),
            "mm" | "mv" | "bmm" | "dot" => self.rows_multiplied(op, outs).or_else(|| self.each_row(op, outs)),
            _ if is_attention(op) => self.hidden_keys(outs).or_else(|| self.each_row(op, outs)),
            _ => self.each_row(op, outs),
        }
    }

    /// `x[3:5]`, of all rows or of some.
    fn rows_taken(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let x = self.call.arg("self").tensor()?;
        let ranges = self.ranges(self.op(), outs).ok()?;
        let made = outs.iter().zip(&ranges.each).map(|(o, (from, n))| {
            let u = match self.uneven_of(x) {
                Some(u) if u.dim == ranges.dim => {
                    let mut own = u.part(*from, *n);
                    if let Ok(all) = &own.whole {
                        own.why = self.no_equal_part(&own.span, &self.program.name(&all[0]));
                    }
                    own
                }
                Some(_) => return None,
                None => {
                    let size = x.shape[ranges.dim];
                    let whole = match (self.step)(x) {
                        Some(step) => Err(Box::new(step)),
                        None => {
                            let mut all = self.known(x).ok()?;
                            all.retain(|p| self.axis(p, ranges.dim as i64).is_some());
                            (!all.is_empty()).then_some(Ok(all))?
                        }
                    };
                    let name = whole.as_ref().map_or_else(|s| s.lost(self.program, Reader::Other, &self.call.place).why, |all: &Vec<Piece>| self.program.name(&all[0]));
                    let span = Span::new(*from, *n, size, true);
                    Uneven { whole, dim: ranges.dim, span, why: self.no_equal_part(&span, &name) }
                }
            };
            (o.dtype == x.dtype).then(|| u.plain())
        });
        made.collect()
    }

    fn no_equal_part(&self, span: &Span, name: &str) -> Lost {
        self.lost(false, format!("cells {} of {name}, which are no equal part of an axis", span.text()))
    }

    /// If `e` is only that the cells of an operand are no equal part of an axis: what this operation does that the plan does not. It is as sure as before.
    pub(super) fn why_not_of_rows(&self, outs: &[&Tensor], e: Lost) -> Lost {
        let tensors: Vec<&Rc<Tensor>> = self.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).collect();
        let uneven: Vec<Rows> = tensors.iter().filter_map(|t| Some((*t, self.uneven_of(t)?))).collect();
        let name = |u: &Uneven| u.whole.as_ref().ok().map(|all| format!("cells {} of {}", u.span.text(), self.program.name(&all[0])));
        let Some((_, u)) = uneven.iter().find(|(_, u)| u.whole.is_ok() && u.why == e) else { return e };
        // those that have a reason of their own are not asked
        let Some(names) = uneven.iter().map(|(_, u)| name(u)).collect::<Option<Vec<_>>>() else { return e };
        let op = self.op().trim_end_matches('_');
        let of = |t: &Tensor| uneven.iter().find(|(o, _)| o.id == t.id).map(|(_, u)| u.clone());
        if uneven.iter().any(|(_, o)| !o.span.same_rows(&u.span)) {
            return e.because_of(self.lost(false, format!("{op} of {}, which do not belong together", names.join(" and "))));
        }
        let at = self.rows_of_the_result(op, &tensors, &uneven, outs[0]);
        if at.is_none() && !self.adds_the_rows(op, outs, &uneven) {
            return e.because_of(self.unknown(&format!(" of {}", names[0])));
        }
        match self.of_the_whole(outs, at, &of).into_iter().next() {
            Some(Made::Value(Err(why))) => e.because_of(why),
            Some(Made::Step(step)) => e.because_of(step.lost(self.program, Reader::Other, &self.call.place)),
            _ => e,
        }
    }

    /// A tensor as rows of an axis. An even piece does not say of itself how many rows there are after it, but `like` can: another tensor that goes on
    /// along this axis.
    fn as_rows(&self, t: &Tensor, dim: usize, like: Option<&Uneven>) -> Option<Uneven> {
        if let Some(u) = self.uneven_of(t) {
            return (u.dim == dim).then_some(u);
        }
        let all = self.known(t).ok()?;
        let why = self.lost(false, format!("some cells of {}", self.program.name(&all[0])));
        if let Some(like) = like {
            return like.even(&all, &why);
        }
        let each = all.iter().filter_map(|p| {
            // a single row does not say of which axis it is
            let one = || p.fixed.keys().filter(|d| d.inner == 1 && self.program.uneven.iter().any(|(u, size)| (&u.axis, *size) == (&d.axis, d.count))).collect::<Vec<_>>();
            let axis = match (&p.dims[dim][..], &one()[..]) {
                ([d, ..], _) => &d.axis,
                ([], [d]) => &d.axis,
                _ => return None,
            };
            let (axis, size) = self.program.axes(p.of).into_iter().find(|a| a.0 == axis)?;
            Uneven::of(p, dim, axis, size, &why)
        });
        each.reduce(Uneven::or)
    }

    /// `F.pad` at the end of one dimension.
    fn rows_padded(&self, out: &Tensor) -> Option<Vec<Made>> {
        let (x, Arg::List(pads)) = (self.call.arg("self").tensor()?, self.call.arg("pad")) else { return None };
        let pads: Vec<usize> = pads.iter().map(|n| usize::try_from(n.whole()?).ok()).collect::<Option<_>>()?;
        // before and after, the last dimension first
        let more: Vec<usize> = (0..pads.len()).filter(|k| pads[*k] > 0).collect();
        if x.dtype != out.dtype {
            return None;
        }
        match more[..] {
            [] => self.same(x).map(|m| vec![m]),
            [k] if k % 2 == 1 => Some(vec![self.as_rows(x, x.shape.len().checked_sub(k / 2 + 1)?, None)?.padded(pads[k], self.number("value") == Some(0.0))?.plain()]),
            _ => None,
        }
    }

    /// Rows one after the other, and rows of zeros after the last one.
    fn rows_joined(&self, out: &Tensor) -> Option<Vec<Made>> {
        let Arg::List(all) = self.call.arg("tensors") else { return None };
        let all: Vec<&Rc<Tensor>> = all.iter().map(|a| a.tensor()).collect::<Option<_>>()?;
        let dim = self.dimension("dim", out.shape.len())?;
        if all.iter().any(|t| t.dtype != out.dtype || t.shape.len() != out.shape.len()) {
            return None;
        }
        let first = all.iter().find_map(|t| self.uneven_of(t).filter(|u| u.dim == dim));
        let zeros = |t: &Tensor| match (self.step)(t) {
            Some(Step::Constant(n)) => n == 0.0,
            Some(Step::Made(c)) => c.cells.iter().all(|c| *c == (0.0, 0.0)),
            _ => false,
        };
        let last = all.iter().rposition(|t| !zeros(t))?;
        let after = all[last + 1..].iter().map(|t| t.shape[dim]).sum();
        let rows = all[..=last].iter().map(|t| self.as_rows(t, dim, first.as_ref())).collect::<Option<Vec<_>>>()?;
        Some(vec![Uneven::joined(rows)?.padded(after, true)?.plain()])
    }

    /// What this operation makes of the tensors that have all rows. `at`: the dimension of the results that has the rows.
    pub(super) fn of_the_whole(&self, outs: &[&Tensor], at: Option<usize>, uneven: &dyn Fn(&Tensor) -> Option<Uneven>) -> Vec<Made> {
        let rows = self.call.args.iter().flat_map(|(_, a)| a.tensors()).find_map(|(t, _)| uneven(t)).map_or(0, |u| u.span.size);
        let long = |t: &Tensor, dim: Option<usize>| {
            let mut t = t.clone();
            dim.and_then(|d| t.shape.get_mut(d)).into_iter().for_each(|n| *n = rows);
            t
        };
        let call = Call { args: self.call.args.iter().map(|(n, a)| (n.clone(), a.mapped(&|t| long(t, uneven(t).map(|u| u.dim))))).collect(), ..self.call.clone() };
        let get = |t: &Tensor| -> Known {
            match uneven(t).map(|u| u.whole) {
                Some(Ok(all)) => Ok(all),
                Some(Err(step)) => Err(step.lost(self.program, Reader::Other, &self.call.place)),
                None => (self.get)(t),
            }
        };
        let step = |t: &Tensor| match uneven(t).map(|u| u.whole) {
            Some(Ok(_)) => None,
            Some(Err(step)) => Some(*step),
            None => (self.step)(t),
        };
        let outs: Vec<Tensor> = outs.iter().map(|o| long(o, at)).collect();
        Computer { call: &call, get: &get, step: &step, ..*self }.results(&outs.iter().collect::<Vec<_>>())
    }

    fn each_row(&self, op: &str, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let tensors: Vec<&Rc<Tensor>> = self.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).collect();
        let mut uneven: Vec<Rows> = tensors.iter().filter_map(|t| Some((*t, self.uneven_of(t)?))).collect();
        // some queries and all keys, which have padding: the queries come first, and what they make has the padding of the keys
        if uneven.iter().any(|(_, u)| !u.span.is_all()) {
            uneven.retain(|(_, u)| !u.span.is_all());
        }
        let all = self.with_made_rows(op, &tensors, uneven);
        let is_value = |made: &Vec<Made>| match made.first() {
            Some(Made::Step(Step::Uneven(u))) => u.is_value(),
            made => matches!(made, Some(Made::Value(Ok(_)))),
        };
        let mut made = all.iter().filter_map(|uneven| self.each_row_of(op, outs, &tensors, uneven));
        let first = made.next()?;
        if is_value(&first) { Some(first) } else { made.find(is_value).or(Some(first)) }
    }

    /// What `each_row` gives, if the tensors in `uneven` are these rows.
    fn each_row_of(&self, op: &str, outs: &[&Tensor], tensors: &[&Rc<Tensor>], uneven: &[Rows]) -> Option<Vec<Made>> {
        let (_, first) = uneven.first()?;
        if uneven.iter().any(|(_, u)| !u.span.same_rows(&first.span) || matches!(&u.whole, Err(s) if matches!(&**s, Step::Uneven(u) if !u.span.is_all()))) {
            return None;
        }
        let at = self.rows_of_the_result(op, tensors, uneven, outs[0])?;
        // the other results of an attention are not looked at
        if outs.iter().take(if is_attention(op) { 1 } else { outs.len() }).any(|o| o.shape.get(at) != Some(&first.span.len)) {
            return None;
        }
        let zero = uneven.iter().all(|(_, u)| u.span.zero) && (!first.span.is_padded() || self.keeps_zeros(op, tensors.len() == uneven.len()));
        let low = self.hides_the_padding(uneven, outs[0].shape.len() - at);
        let made = self.of_the_whole(outs, Some(at), &|t| uneven.iter().find(|(o, _)| o.id == t.id).map(|(_, u)| u.clone())).into_iter().map(|m| {
            let whole = match m {
                Made::Value(Ok(all)) => Ok(all),
                Made::Step(Step::Uneven(u)) if !u.span.is_all() => return Made::Value(Err(first.why.clone())),
                Made::Step(s) => Err(Box::new(s)),
                Made::Value(Err(e)) => return Made::Value(Err(Lost { proof: Proof::Open, ..e })),
            };
            Uneven { whole, dim: at, span: Span { zero, low, ..first.span }, why: first.why.clone() }.plain()
        });
        Some(made.collect())
    }

    /// The dimension of the result that has the rows, if the operation does the same to each of them.
    pub(super) fn rows_of_the_result(&self, op: &str, tensors: &[&Rc<Tensor>], uneven: &[Rows], out: &Tensor) -> Option<usize> {
        let (x, u) = &uneven[0];
        let (n, dim) = (x.shape.len(), u.dim);
        let is = |name: &str| self.call.arg(name).tensor().is_some_and(|t| t.id == x.id);
        // dimensions are paired from the last one on
        let after = |t: &Tensor, dim: usize| t.shape.len() - 1 - dim;
        let alone = uneven.len() == 1 && tensors.iter().filter(|t| t.id == x.id).count() == 1;
        match op {
            _ if CELLWISE.contains(&op) => {
                let far = after(x, dim);
                let fits = tensors.iter().all(|t| match uneven.iter().find(|(o, _)| o.id == t.id) {
                    Some((_, o)) => after(t, o.dim) == far,
                    None => t.shape.len().checked_sub(far + 1).is_none_or(|k| t.shape[k] == 1),
                });
                out.shape.len().checked_sub(far + 1).filter(|_| fits)
            }
            "softmax" | "_softmax" | "_safe_softmax" => (self.dimension("dim", n)? != dim).then_some(dim),
            "sum" | "amax" | "mean" => {
                let (gone, keep) = self.removed(out).ok()?;
                (gone != dim).then_some(if !keep && gone < dim { dim - 1 } else { dim })
            }
            "slice" | "narrow" | "split" | "split_with_sizes" => (self.dimension("dim", n)? != dim).then_some(dim),
            "select" | "unbind" => {
                let gone = self.dimension("dim", n)?;
                (gone != dim).then_some(if gone < dim { dim - 1 } else { dim })
            }
            "cat" => (uneven.len() == tensors.len() && uneven.iter().all(|(_, o)| o.dim == dim) && self.dimension("dim", n)? != dim).then_some(dim),
            "t" => Some(n - 1 - dim),
            "transpose" => {
                let (a, b) = (self.dimension("dim0", n)?, self.dimension("dim1", n)?);
                Some(if dim == a { b } else if dim == b { a } else { dim })
            }
            "permute" => {
                let Arg::List(order) = self.call.arg("dims") else { return None };
                order.iter().position(|d| d.whole().map(|d| d.rem_euclid(n as i64) as usize) == Some(dim))
            }
            "view" | "_unsafe_view" | "reshape" | "unsqueeze" | "squeeze" | "flatten" | "_reshape_alias" => {
                // it stays if as many cells are before it and after it
                let around = |shape: &[usize], d: usize| (shape[..d].iter().product::<usize>(), shape[d + 1..].iter().product::<usize>());
                (0..out.shape.len()).find(|d| out.shape[*d] == u.span.len && around(&out.shape, *d) == around(&x.shape, dim))
            }
            "expand" if alone => out.shape.len().checked_sub(after(x, dim) + 1),
            "mm" if alone => (is("self") && dim == 0 || is("mat2") && dim == 1).then_some(dim),
            "addmm" if alone => (is("mat1") && dim == 0 && self.call.arg("self").tensor().is_some_and(|b| b.shape.len() < 2 || b.shape[0] == 1)).then_some(0),
            // the columns of the product, and as many of what is added
            "addmm" if is("mat2") || uneven.len() > 1 => {
                let at = |name: &str| self.call.arg(name).tensor().map(|t| (t, uneven.iter().find(|(o, _)| o.id == t.id).map(|(_, u)| u.dim)));
                let ((b, own), (_, None), (_, Some(1))) = (at("self")?, at("mat1")?, at("mat2")?) else { return None };
                let last = b.shape.len().checked_sub(1);
                (if own.is_some() { own == last } else { last.is_none_or(|k| b.shape[k] == 1) }).then_some(1)
            }
            "mv" if alone => (is("self") && dim == 0).then_some(0),
            "bmm" if alone => (is("self") && dim == 1 || is("mat2") && dim == 2).then_some(dim),
            "embedding" if alone => is("indices").then_some(dim),
            // each row of the queries for itself. The mask of `is_causal` begins at the first row
            _ if is_attention(op) => {
                let others = ["key", "value"].iter().any(|a| self.call.arg(a).tensor().is_none_or(|t| uneven.iter().any(|(o, _)| o.id == t.id)));
                let first = *self.call.arg("is_causal") != Arg::Bool(true) || u.span.start == 0;
                (is("query") && dim + 2 == n && !others && first).then_some(dim)
            }
            _ => None,
        }
    }

    /// Whether rows of zeros are still zeros after this. `all`: every operand has such rows.
    fn keeps_zeros(&self, op: &str, all: bool) -> bool {
        let number = |a: &str| self.number(a).filter(|n| n.is_finite());
        match op {
            "relu" | "silu" | "gelu" | "tanh" | "neg" | "abs" | "sqrt" | "square" | "_to_copy" | "clone" | "contiguous" | "detach" | "alias" | "lift_fresh" | "sum" | "amax" | "mean" | "cat" | "expand" | "mm" | "mv" | "bmm" => true,
            "slice" | "narrow" | "split" | "split_with_sizes" | "select" | "unbind" | "t" | "transpose" | "permute" => true,
            "view" | "_unsafe_view" | "reshape" | "unsqueeze" | "squeeze" | "flatten" | "_reshape_alias" => true,
            // 0 times infinity is no number
            "mul" => ["self", "other"].iter().all(|a| match self.call.arg(a) {
                Arg::Tensor { tensor, .. } => self.cells(tensor).is_none_or(|c| c.cells.iter().all(|c| c.0.is_finite())),
                _ => number(a).is_some(),
            }),
            "leaky_relu" => number("negative_slope").is_some(),
            "div" => number("other").is_some_and(|n| n != 0.0) && *self.call.arg("rounding_mode") == Arg::None,
            "add" | "sub" => all && self.call.arg("other").tensor().is_some() && number("alpha").is_some(),
            "maximum" | "minimum" => all,
            "pow" => number("exponent").is_some_and(|n| n > 0.0),
            "clamp" | "clamp_min" | "clamp_max" => self.bounds().is_ok_and(|b| b.iter().all(|(name, n)| if *name == "clamp_min" { *n <= 0.0 } else { *n >= 0.0 })),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Answer, follow};
    use test_case::test_case;

    /// Two ranks divide the 5 rows of `x`. The system computes `line` with its piece, and returns all rows, or their sum. In several steps, as
    /// `erf x.s[t/chip, h] → b; mul x.s[t/chip, h], b[t/chip, h]`, all but the last have a name.
    fn system(line: &str, sum: bool) -> moonlet::System {
        let axis = if line.contains("matmul") { "k" } else { "h" };
        let end = if sum {
            "  chip:e2: sum a[t/chip, AXIS] over=t → y.p : {AXIS:4} f32 +chip  after(chip:e1)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {AXIS:4} f32 ^  after(chip:e2)\n"
        } else {
            "  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → y.g : {t:5▹6, AXIS:4} f32 ^  after(chip:e1)\n  chip:tr1: trim y.g axis=t → y : {t:5, AXIS:4} f32 ^  after(nvswitch:ag1)\n"
        };
        let (mut loads, mut after) = (String::new(), "chip:pd1".to_string());
        for (k, name, shape) in [(2, "w", "h:4"), (3, "v", "h:4, k:4")].into_iter().filter(|(_, n, _)| line.contains(&format!("{n}["))) {
            loads += &format!("  chip:ld{k}: load {name} ← ext → {name} : {{{shape}}} f32 ^\n");
            after += &format!(", chip:ld{k}");
        }
        let mut first = String::new();
        let (steps, line) = line.rsplit_once("; ").unwrap_or(("", line));
        for (k, step) in steps.split("; ").filter(|s| !s.is_empty()).enumerate() {
            first += &format!("  chip:st{k}: {step} : {{t:5▹6/chip, h:4}} f32  after({after})\n");
            after += &format!(", chip:st{k}");
        }
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:5, h:4}} f32 ^\n{loads}  \
            chip:pd1: pad x axis=t 5→6 → x.s : {{t:5▹6/chip, h:4}} f32  after(chip:ld1)\n{first}  chip:e1: {line} → a : {{t:5▹6/chip, AXIS:4}} f32  after({after})\n{end}  return y\n");
        moonlet::System::parse("s", &text.replace("AXIS", axis)).unwrap()
    }

    /// What is said of a run. `N`: the rows that the rank has, from `A` on and before `B`. `M`: how many are missing to 3.
    fn said(line: &str, sum: bool, run: &[&str]) -> String {
        let system = system(line, sum);
        let inputs: String = [("x", "input x %0:float32[5,4]&0 at [0,0]\n"), ("w", "input w %1:float32[4]&1 at [0]\n"), ("v", "input v %2:float32[4,4]&2 at [0,0]\n")].iter().filter(|(n, _)| *n == "x" || line.contains(&format!("{n}["))).map(|i| i.1).collect();
        let log = |r: usize| {
            let lines: String = run.iter().map(|l| if ["begin", "waited", "result"].iter().any(|w| l.starts_with(w)) { format!("{l}\n") } else { format!("aten::{l} @ f.py:1\n") }).collect();
            let lines = lines.replace("«A»", &(3 * r).to_string()).replace("«B»", &(3 + 2 * r).to_string()).replace("«N»", &(3 - r).to_string()).replace("«M»", &r.to_string());
            (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\n{inputs}{lines}finished\n"))
        };
        let text = |f: Vec<crate::Finding>| f[0].text.clone();
        match follow(&system, &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::Different(f) => format!("different: {}", text(f)),
            Answer::LooksEqual(f) => format!("looks equal: {}", text(f)),
            Answer::Unclear(f) => format!("unclear: {}", text(f)),
        }
    }

    fn word(said: String) -> String {
        said.split(':').next().unwrap().to_string()
    }

    const OWN: &str = "slice(self=%0, dim=0, start=«A», end=«B», step=1) -> %3:float32[«N»,4]&0";
    const PAD: &str = "constant_pad_nd(self=%3, pad=[0, 0, 0, «M»], value=0.0) -> %4:float32[3,4]&4";
    /// Of `%5`, which has three rows.
    const GATHER: [&str; 4] = ["begin 0 c10d::allgather_(output_tensors=[[%6:float32[3,4]&6, %7:float32[3,4]&7]], input_tensors=[%5]) group 0 [0,1] @ f.py:2", "waited 0", "cat(tensors=[%6, %7], dim=0) -> %8:float32[6,4]&8", "slice(self=%8, dim=0, start=0, end=5, step=1) -> %9:float32[5,4]&8"];
    const SUM: [&str; 3] = ["sum(self=%5, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9", "begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:2", "waited 0"];
    const END: &str = "result %9 @ f.py:3";
    const EXP: &str = "exp x.s[t/chip, h]";
    const GELU: &str = "scale x.s[t/chip, h] by=0.7071067811865476 → b; erf b[t/chip, h] → c; offset c[t/chip, h] by=1 → d; mul x.s[t/chip, h], d[t/chip, h] → e; scale e[t/chip, h] by=0.5";
    const GELU_TANH: &str = "mul x.s[t/chip, h], x.s[t/chip, h] → b; mul b[t/chip, h], x.s[t/chip, h] → c; scale c[t/chip, h] by=0.044715 → d; add x.s[t/chip, h], d[t/chip, h] → e; scale e[t/chip, h] by=1.5957691216057308 → f; scale f[t/chip, h] by=0 → g; exp g[t/chip, h] → i; scale f[t/chip, h] by=-1 → j; exp j[t/chip, h] → l; offset l[t/chip, h] by=1 → m; div i[t/chip, h], m[t/chip, h] → n; mul x.s[t/chip, h], n[t/chip, h]";
    const TANH: &str = "scale x.s[t/chip, h] by=-2 → b; exp b[t/chip, h] → c; offset c[t/chip, h] by=1 → d; scale x.s[t/chip, h] by=0 → e; exp e[t/chip, h] → f; div f[t/chip, h], d[t/chip, h] → g; scale g[t/chip, h] by=2 → i; offset i[t/chip, h] by=-1";
    const LEAKY: &str = "scale x.s[t/chip, h] by=0.1 → b; maximum x.s[t/chip, h], b[t/chip, h]";

    /// The padding is cut off after a gather, whatever is in it. A sum needs zeros there.
    #[test_case("silu x.s[t/chip, h]", &["silu(self=%4) -> %5:float32[3,4]&5"], "matches"; "silu")]
    #[test_case(GELU, &["gelu(self=%4, approximate='none') -> %5:float32[3,4]&5"], "matches"; "gelu")]
    #[test_case(GELU_TANH, &["gelu(self=%4, approximate='tanh') -> %5:float32[3,4]&5"], "matches"; "gelu with tanh")]
    #[test_case(TANH, &["tanh(self=%4) -> %5:float32[3,4]&5"], "matches"; "tanh")]
    #[test_case(LEAKY, &["leaky_relu(self=%4, negative_slope=0.1) -> %5:float32[3,4]&5"], "matches"; "leaky relu")]
    #[test_case(EXP, &["exp(self=%4) -> %5:float32[3,4]&5"], "different"; "exp of 0 is 1")]
    #[test_case("scale x.s[t/chip, h] by=2", &["mul(self=%4, other=2) -> %5:float32[3,4]&5"], "matches"; "a factor")]
    #[test_case("offset x.s[t/chip, h] by=2", &["add(self=%4, other=2, alpha=1) -> %5:float32[3,4]&5"], "different"; "a number that is added")]
    #[test_case("clamp_min x.s[t/chip, h] by=-1", &["clamp(self=%4, min=-1, max=none) -> %5:float32[3,4]&5"], "matches"; "a bound below 0")]
    #[test_case("clamp_min x.s[t/chip, h] by=1", &["clamp(self=%4, min=1, max=none) -> %5:float32[3,4]&5"], "different"; "a bound above 0")]
    #[test_case("clamp_max x.s[t/chip, h] by=1", &["clamp(self=%4, min=none, max=1) -> %5:float32[3,4]&5"], "matches"; "an upper bound above 0")]
    #[test_case("clamp_max x.s[t/chip, h] by=-1", &["clamp(self=%4, min=none, max=-1) -> %5:float32[3,4]&5"], "different"; "an upper bound below 0")]
    #[test_case("mul x.s[t/chip, h], w[h]", &["mul(self=%4, other=%1) -> %5:float32[3,4]&5"], "matches"; "times another value")]
    #[test_case("add x.s[t/chip, h], w[h]", &["add(self=%4, other=%1, alpha=1) -> %5:float32[3,4]&5"], "different"; "plus another value")]
    #[test_case("mul x.s[t/chip, h], x.s[t/chip, h]", &["mul(self=%4, other=%4) -> %5:float32[3,4]&5"], "matches"; "times itself")]
    #[test_case("add x.s[t/chip, h], x.s[t/chip, h]", &["add(self=%4, other=%4, alpha=1) -> %5:float32[3,4]&5"], "matches"; "plus itself")]
    #[test_case("softmax x.s[t/chip, h] over=h", &["_softmax(self=%4, dim=-1, half_to_float=false) -> %5:float32[3,4]&5"], "different"; "softmax")]
    #[test_case("matmul x.s[t/chip, h], v[h, k] contract=h", &["mm(self=%4, mat2=%2) -> %5:float32[3,4]&5"], "matches"; "a product")]
    #[test_case("silu x.s[t/chip, h]", &["t(self=%4) -> %10:float32[4,3]&4", "silu(self=%10) -> %11:float32[4,3]&11", "t(self=%11) -> %5:float32[3,4]&11"], "matches"; "turned")]
    #[test_case("silu x.s[t/chip, h]", &["view(self=%4, size=[3, 2, 2]) -> %10:float32[3,2,2]&4", "silu(self=%10) -> %11:float32[3,2,2]&11", "view(self=%11, size=[3, 4]) -> %5:float32[3,4]&11"], "matches"; "in another shape")]
    #[test_case("silu x.s[t/chip, h]", &["split(self=%4, split_size=2, dim=1) -> [%10:float32[3,2]&4, %11:float32[3,2]&4]", "silu(self=%10) -> %12:float32[3,2]&12", "silu(self=%11) -> %13:float32[3,2]&13", "cat(tensors=[%12, %13], dim=1) -> %5:float32[3,4]&5"], "matches"; "in columns")]
    fn an_operation_on_padded_rows(line: &str, run: &[&str], of_the_sum: &str) {
        assert_eq!(said(line, false, &[&[OWN, PAD], run, &GATHER, &[END]].concat()), "matches");
        assert_eq!(word(said(line, true, &[&[OWN, PAD], run, &SUM, &[END]].concat())), of_the_sum);
    }

    /// The own rows without padding, and then a function that is not that of the system, or is of other rows.
    #[test_case(GELU, OWN, "gelu(self=%3, approximate='none')" => "matches"; "gelu")]
    #[test_case(GELU, OWN, "gelu(self=%3, approximate='tanh')" => "different"; "that with tanh for the exact one")]
    #[test_case(GELU_TANH, OWN, "gelu(self=%3, approximate='tanh')" => "matches"; "gelu with tanh")]
    #[test_case(GELU_TANH, OWN, "gelu(self=%3, approximate='none')" => "different"; "the exact one for that with tanh")]
    #[test_case(TANH, OWN, "tanh(self=%3)" => "matches"; "tanh")]
    #[test_case(TANH, OWN, "gelu(self=%3, approximate='tanh')" => "different"; "gelu for tanh")]
    #[test_case(LEAKY, OWN, "leaky_relu(self=%3, negative_slope=0.1)" => "matches"; "leaky relu")]
    #[test_case(LEAKY, OWN, "leaky_relu(self=%3, negative_slope=0.2)" => "different"; "with another slope")]
    #[test_case(GELU, "slice(self=%0, dim=0, start=0, end=«N», step=1) -> %3:float32[«N»,4]&0", "gelu(self=%3, approximate='none')" => "different"; "gelu of the first rows on both ranks")]
    fn functions_of_own_rows(line: &str, own: &str, f: &str) -> String {
        word(said(line, true, &[&[own, &format!("{f} -> %5:float32[«N»,4]&5")], &SUM[..], &[END]].concat()))
    }

    /// What is said of a run that is too large to compute: the line that does something else, and not the cut. The answer is `unclear` as before.
    #[test_case(&["cumsum(self=%3, dim=0) -> %5:float32[«N»,4]&5"], "cumsum of cells 0 to 3 of x, which is not understood here"; "an operation over the rows")]
    #[test_case(&["silu(self=%3) -> %5:float32[«N»,4]&5"], "silu of x, which the plan does not compute"; "a function that the plan does not have")]
    #[test_case(&["slice(self=%3, dim=0, start=1, end=«N», step=1) -> %6:float32[«L»,4]&0", "exp(self=%6) -> %5:float32[«L»,4]&5"], "cells 1 to 3 of x, which are no equal part of an axis"; "a cut of the cut")]
    #[test_case(&["slice(self=%0, dim=0, start=1, end=3, step=1) -> %6:float32[2,4]&0", "slice(self=%3, dim=0, start=0, end=2, step=1) -> %7:float32[2,4]&0", "mul(self=%6, other=%7) -> %5:float32[2,4]&5"], "mul of cells 1 to 3 of x and cells 0 to 2 of x, which do not belong together"; "other rows")]
    fn the_line_that_is_the_reason(run: &[&str], want: &str) {
        let big = |s: &str| s.replace(",4]", ",4000000]").replace("[4]", "[4000000]").replace("h:4", "h:4000000");
        let system = moonlet::System::parse("s", &big(&system(EXP, true).to_string())).unwrap();
        let lines: String = run.iter().map(|l| format!("aten::{l} @ f.py:2\n")).collect();
        let log = |r: usize| (format!("{r}"), big(&format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[5,4]&0 at [0,0]\naten::{OWN} @ f.py:1\n{lines}aten::sum(self=%5, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:3\nbegin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:4\nwaited 0\nresult %9 @ f.py:5\nfinished\n")
            .replace("«A»", &(3 * r).to_string()).replace("«B»", &(3 + 2 * r).to_string()).replace("«N»", &(3 - r).to_string()).replace("«L»", &(2 - r).to_string())));
        let found = match follow(&system, &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Unclear(f) => f,
            other => panic!("{other:?}"),
        };
        assert!(found.iter().any(|f| f.place == "f.py:2" && f.text.starts_with(want)), "{found:?}");
    }

    /// The rows after the end are 1 until they are hidden.
    #[test_case("lt(self=%10, other=«N»)", "value=0.0" => "matches"; "all of them")]
    #[test_case("lt(self=%10, other=3)", "value=0.0" => "different"; "none of them")]
    #[test_case("lt(self=%10, other=2)", "value=0.0" => "different"; "one more")]
    #[test_case("lt(self=%10, other=«N»)", "value=1.0" => "different"; "with another number")]
    fn hidden_rows(seen: &str, value: &str) -> String {
        let mask = ["arange(end=3) -> %10:int64[3]&10", &format!("{seen} -> %11:bool[3]&11"), "unsqueeze(self=%11, dim=1) -> %12:bool[3,1]&11", "bitwise_not(self=%12) -> %13:bool[3,1]&13", &format!("masked_fill(self=%14, mask=%13, {value}) -> %5:float32[3,4]&5")];
        word(said(EXP, true, &[&[OWN, PAD, "exp(self=%4) -> %14:float32[3,4]&14"], &mask[..], &SUM, &[END]].concat()))
    }

    #[test]
    fn a_mask_that_is_forgotten() {
        // too large to compute: nothing but the reason is left
        let big = |s: &str| s.replace(",4]", ",4000000]").replace("h:4", "h:4000000");
        let system = moonlet::System::parse("s", &big(&system(EXP, true).to_string())).unwrap();
        let log = |r: usize| (format!("{r}"), big(&format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[5,4]&0 at [0,0]\naten::{OWN} @ f.py:1\naten::{PAD} @ f.py:1\naten::exp(self=%4) -> %5:float32[3,4]&5 @ f.py:2\naten::sum(self=%5, dim=[0], keepdim=true, dtype=none) -> %9:float32[1,4]&9 @ f.py:3\n\
            begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:4\nwaited 0\nresult %9 @ f.py:5\nfinished\n")
            .replace("«A»", &(3 * r).to_string()).replace("«B»", &(3 + 2 * r).to_string()).replace("«N»", &(3 - r).to_string()).replace("«M»", &r.to_string())));
        let Answer::Unclear(found) = follow(&system, &[log(0), log(1)], &moonlet::ops::known()).unwrap() else { panic!() };
        assert!(found[0].to_string().ends_with("f.py:3: a sum of a, with cells after its end that are not known to be 0. The all_reduce at f.py:4 gets what comes from this"), "{}", found[0]);
    }

    /// Without any padding, the sum is the same.
    #[test_case(&["sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9"] => "matches"; "own rows")]
    #[test_case(&["constant_pad_nd(self=%3, pad=[0, 0, «M», 0], value=0.0) -> %5:float32[3,4]&5", SUM[0]] => "looks equal"; "zeros in front")]
    #[test_case(&["constant_pad_nd(self=%3, pad=[0, 0, 0, «M»], value=1.0) -> %5:float32[3,4]&5", SUM[0]] => "different"; "padded with something else")]
    #[test_case(&["slice(self=%0, dim=0, start=0, end=«N», step=1) -> %5:float32[«N»,4]&0", SUM[0]] => "different"; "the first rows on both ranks")]
    fn the_sum_of_some_rows(run: &[&str]) -> String {
        let run: Vec<String> = run.iter().map(|l| l.to_string()).collect();
        let run: Vec<&str> = run.iter().map(|l| &**l).collect();
        word(said("scale x.s[t/chip, h] by=1", true, &[&[OWN], &run[..], &SUM[1..], &[END]].concat()))
    }

    #[test_case(&GATHER[2..] => "matches"; "in order")]
    #[test_case(&["cat(tensors=[%7, %6], dim=0) -> %8:float32[6,4]&8", GATHER[3]] => "different"; "in another order")]
    #[test_case(&[GATHER[2], "slice(self=%8, dim=0, start=1, end=6, step=1) -> %9:float32[5,4]&8"] => "different"; "without the first row")]
    #[test_case(&["slice(self=%7, dim=0, start=0, end=2, step=1) -> %8:float32[2,4]&7", "cat(tensors=[%6, %8], dim=0) -> %9:float32[5,4]&9"] => "matches"; "each piece without its padding")]
    #[test_case(&["slice(self=%6, dim=0, start=0, end=2, step=1) -> %8:float32[2,4]&6", "cat(tensors=[%8, %7], dim=0) -> %9:float32[5,4]&9"] => "different"; "the wrong piece without its last row")]
    fn rows_that_are_gathered(run: &[&str]) -> String {
        word(said(EXP, false, &[&[OWN, PAD, "exp(self=%4) -> %5:float32[3,4]&5"], &GATHER[..2], run, &[END]].concat()))
    }

    /// Rows in other shapes, and with other partners.
    #[test_case("silu x.s[t/chip, h]", &["t(self=%4) -> %10:float32[4,3]&4", "silu(self=%10) -> %11:float32[4,3]&11", "begin 0 c10d::allgather_(output_tensors=[[%6:float32[4,3]&6, %7:float32[4,3]&7]], input_tensors=[%11]) group 0 [0,1] @ f.py:2", "waited 0", "cat(tensors=[%6, %7], dim=1) -> %8:float32[4,6]&8",
        "slice(self=%8, dim=1, start=0, end=5, step=1) -> %12:float32[4,5]&8", "t(self=%12) -> %9:float32[5,4]&8"] => "matches"; "gathered as columns")]
    #[test_case("silu x.s[t/chip, h]", &["silu(self=%4) -> %11:float32[3,4]&11", "begin 0 c10d::_allgather_base_(output_tensor=%6:float32[6,4]&6, input_tensor=%11) group 0 [0,1] @ f.py:2", "waited 0", "slice(self=%6, dim=0, start=0, end=5, step=1) -> %9:float32[5,4]&6"] => "matches"; "gathered into one tensor")]
    #[test_case("silu x.s[t/chip, h]", &["silu(self=%4) -> %10:float32[3,4]&10", "t(self=%10) -> %11:float32[4,3]&10", "begin 0 c10d::_allgather_base_(output_tensor=%6:float32[8,3]&6, input_tensor=%11) group 0 [0,1] @ f.py:2", "waited 0", "view(self=%6, size=[6, 4]) -> %7:float32[6,4]&6", "slice(self=%7, dim=0, start=0, end=5, step=1) -> %9:float32[5,4]&6"] => "different"; "columns gathered as rows")]
    #[test_case("softmax x.s[t/chip, h] over=h", &["_softmax(self=%4, dim=0, half_to_float=false) -> %5:float32[3,4]&5", GATHER[0], GATHER[1], GATHER[2], GATHER[3]] => "different"; "softmax over the rows of a piece")]
    #[test_case("mul x.s[t/chip, h], x.s[t/chip, h]", &["slice(self=%0, dim=0, start=1, end=4, step=1) -> %10:float32[3,4]&0", "mul(self=%4, other=%10) -> %5:float32[3,4]&5", GATHER[0], GATHER[1], GATHER[2], GATHER[3]] => "different"; "with other rows")]
    fn rows_in_another_way(line: &str, run: &[&str]) -> String {
        word(said(line, false, &[&[OWN, PAD], run, &[END]].concat()))
    }

    /// `%0` is a tensor of the run whose cells are all `n`, and `%1` one of which nothing is known.
    #[test_case("mul(self=%1, other=%0)", 2.0 => true; "times a number")]
    #[test_case("mul(self=%1, other=%0)", f64::INFINITY => false; "times infinity in a tensor")]
    #[test_case("mul(self=%1, other=inf)", 0.0 => false; "times infinity")]
    #[test_case("div(self=%1, other=2)", 0.0 => true; "divided by a number")]
    #[test_case("div(self=%1, other=0)", 0.0 => false; "divided by 0")]
    #[test_case("div(self=%1, other=%1)", 0.0 => false; "divided by itself")]
    #[test_case("pow(self=%1, exponent=2)", 0.0 => true; "squares")]
    #[test_case("pow(self=%1, exponent=0)", 0.0 => false; "the power 0")]
    #[test_case("cos(self=%1)", 0.0 => false; "an operation that is not in the list")]
    fn zeros_that_stay(line: &str, n: f64) -> bool {
        let line = line.replace("%0", "%0:float32[3,4]&0").replacen("%1", "%1:float32[3,4]&1", 1);
        let log = crate::log::Log::parse("r", &format!("moonlet recording 1\nrank 0 of 1\naten::{line} -> %2:float32[3,4]&2 @ f.py:1\nfinished\n")).unwrap();
        let Some(crate::log::Event::Op { call, .. }) = log.events.first() else { panic!() };
        let program = Program::of(&system(EXP, true), &moonlet::ops::known()).unwrap();
        let get = |_: &Tensor| -> Known { Err(Lost::new(false, "", "")) };
        let step = |t: &Tensor| (t.id == 0).then_some(Step::Constant(n));
        let computer = Computer { program: &program, call, rank: 0, get: &get, step: &step, weighs: false };
        computer.keeps_zeros(call.op.trim_start_matches("aten::"), false)
    }

    /// Two ranks divide 4097 rows with 2049 columns, which are too many cells to compute. Two pieces have as many cells along one axis as along
    /// the other, so only the axes can tell that columns are gathered as rows.
    #[test_case("silu x.s[t/chip, h] → a : {t:4097▹4098/chip, h:2049} f32", "", ", h:2049", &["silu(self=%4) -> %5:float32[2049,2049]&5"], ",2049" => true; "rows")]
    #[test_case("silu x.s[t/chip, h] → a : {t:4097▹4098/chip, h:2049} f32", "", ", h:2049", &["silu(self=%4) -> %10:float32[2049,2049]&10", "t(self=%10) -> %5:float32[2049,2049]&10"], ",2049" => false; "columns")]
    #[test_case("sum x.s[t/chip, h] over=h → a : {t:4097▹4098/chip} f32", "", "", &["sum(self=%4, dim=[1], keepdim=false, dtype=none) -> %5:float32[2049]&5"], "" => true; "a sum of each row")]
    #[test_case("sum x.s[t/chip, h] over=h → a : {t:4097▹4098/chip} f32", "", "", &["t(self=%4) -> %10:float32[2049,2049]&4", "sum(self=%10, dim=[0], keepdim=false, dtype=none) -> %5:float32[2049]&5"], "" => true; "a sum of each row, turned")]
    #[test_case("sum x.s[t/chip, h] over=h → a : {t:4097▹4098/chip} f32", "", "", &["sum(self=%4, dim=[0], keepdim=false, dtype=none) -> %5:float32[2049]&5"], "" => false; "a sum of each column")]
    #[test_case("sum x.s[t/chip, h] over=h → a : {t:4097▹4098/chip} f32", "", "", &["t(self=%4) -> %10:float32[2049,2049]&4", "sum(self=%10, dim=[0], keepdim=true, dtype=none) -> %11:float32[1,2049]&11", "view(self=%11, size=[2049]) -> %5:float32[2049]&11"], "" => true; "a sum of each row, turned, that keeps the dimension")]
    #[test_case("sum e[t/chip, h] over=h → a : {t:4097▹4098/chip} f32", "offset x.s[t/chip, h] by=1 → e : {t:4097▹4098/chip, h:2049} f32", "", &["add(self=%4, other=1, alpha=1) -> %10:float32[2049,2049]&10", "sum(self=%10, dim=[0], keepdim=false, dtype=none) -> %5:float32[2049]&5"], "" => false; "a sum of each column of something else")]
    fn rows_that_are_as_long_as_there_are(line: &str, before: &str, axis: &str, run: &[&str], columns: &str) -> bool {
        let first = if before.is_empty() { String::new() } else { format!("  chip:e0: {before}  after(chip:pd1)\n") };
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4097, h:2049}} f32 ^\n  chip:pd1: pad x axis=t 4097→4098 → x.s : {{t:4097▹4098/chip, h:2049}} f32  after(chip:ld1)\n{first}  \
            chip:e1: {line}  after(chip:{})\n  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → y.g : {{t:4097▹4098{axis}}} f32 ^  after(chip:e1)\n  chip:tr1: trim y.g axis=t → y : {{t:4097{axis}}} f32 ^  after(nvswitch:ag1)\n  return y\n", if before.is_empty() { "pd1" } else { "e0" });
        let run: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let log = |r: usize| (format!("{r}"), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[4097,2049]&0 at [0,0]\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %3:float32[{},2049]&0 @ f.py:1\naten::constant_pad_nd(self=%3, pad=[0, 0, 0, {r}], value=0.0) -> %4:float32[2049,2049]&4 @ f.py:1\n{run}\
            begin 0 c10d::_allgather_base_(output_tensor=%6:float32[4098{columns}]&6, input_tensor=%5) group 0 [0,1] @ f.py:2\nwaited 0\naten::slice(self=%6, dim=0, start=0, end=4097, step=1) -> %9:float32[4097{columns}]&6 @ f.py:3\nresult %9 @ f.py:4\nfinished\n", 2049 * r, 2049 + 2048 * r, 2049 - r));
        matches!(follow(&moonlet::System::parse("s", &system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap(), Answer::Matches(_))
    }

    /// A factor does not make 0 of another number.
    #[test]
    fn padding_that_is_not_0_and_a_factor() {
        let run = ["constant_pad_nd(self=%3, pad=[0, 0, 0, «M»], value=1.0) -> %4:float32[3,4]&4", "mul(self=%4, other=2) -> %5:float32[3,4]&5"];
        assert_eq!(word(said("scale x.s[t/chip, h] by=2", true, &[&[OWN], &run[..], &SUM, &[END]].concat())), "different");
    }

    /// The first rows on the first rank can have `is_causal`, whose mask begins at the first row. `start`: which rank has that. Every rank needs all
    /// keys, and not only those of its own rows, `own`, which has no mask.
    #[test_case(0, false => "matches"; "the first rows")]
    #[test_case(3, false => "different"; "the others")]
    #[test_case(5, true => "different"; "own keys and values")]
    fn attention_of_some_rows(start: usize, own: bool) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load q ← ext → q : {h:2, tok:5, d:4} f32 ^\n  chip:ld2: load k ← ext → k : {h:2, t:5, d:4} f32 ^\n  chip:ld3: load v ← ext → v : {h:2, t:5, d:4} f32 ^\n  \
            chip:pd1: pad q axis=tok 5→6 → q.s : {h:2, tok:5▹6/chip, d:4} f32  after(chip:ld1)\n  chip:m1: matmul q.s[h, tok/chip, d], k[h, t, d] contract=d → a : {h:2, tok:5▹6/chip, t:5} f32  after(chip:pd1, chip:ld2)\n  chip:e1: scale a[h, tok/chip, t] by=0.5 → b : {h:2, tok:5▹6/chip, t:5} f32  after(chip:m1)\n  \
            chip:e2: position axis=tok → p : {tok:5▹6/chip} i32\n  chip:e3: position axis=t → r : {t:5} i32 ^\n  chip:e4: causal_inf b[h, tok/chip, t], p[tok/chip], r[t] → c : {h:2, tok:5▹6/chip, t:5} f32  after(chip:e1, chip:e2, chip:e3)\n  chip:e5: softmax c[h, tok/chip, t] over=t → e : {h:2, tok:5▹6/chip, t:5} f32  after(chip:e4)\n  \
            chip:m2: matmul e[h, tok/chip, t], v[h, t, d] contract=t → y : {h:2, tok:5▹6/chip, d:4} f32  after(chip:e5, chip:ld3)\n  return y\n";
        let all_seen = system.replace("chip:e4: causal_inf b[h, tok/chip, t], p[tok/chip], r[t] →", "chip:e4: scale b[h, tok/chip, t] by=1 →").replace("after(chip:e1, chip:e2, chip:e3)", "after(chip:e1)");
        let system = if own { &all_seen } else { system };
        // each rank has a mask of its own, but for the one that begins at `start`
        let log = |r: usize| {
            let (a, n) = (3 * r, 3 - r);
            let slice = |x: usize, y: usize| format!("aten::slice(self=%{x}, dim=1, start={a}, end={}, step=1) -> %{y}:float32[2,{n},4]&{x} @ f.py:1\n", a + n);
            let cut = if own { slice(1, 11) + &slice(2, 12) } else { String::new() };
            let (key, value) = if own { (11, 12) } else { (1, 2) };
            let hidden = if own { "attn_mask=none, dropout_p=0.0, is_causal=false".to_string() } else if a == start { "attn_mask=none, dropout_p=0.0, is_causal=true".into() } else { "attn_mask=%8, dropout_p=0.0, is_causal=false".into() };
            (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\ninput q %0:float32[2,5,4]&0 at [0,0,0]\ninput k %1:float32[2,5,4]&1 at [0,0,0]\ninput v %2:float32[2,5,4]&2 at [0,0,0]\naten::slice(self=%0, dim=1, start={a}, end={}, step=1) -> %3:float32[2,{n},4]&0 @ f.py:1\n\
                aten::arange(start={a}, end={}, step=1, dtype=none) -> %4:int64[{n}]&4 @ f.py:1\naten::unsqueeze(self=%4, dim=1) -> %5:int64[{n},1]&4 @ f.py:1\naten::arange(end=5, dtype=none) -> %6:int64[5]&6 @ f.py:1\naten::le(self=%6, other=%5) -> %8:bool[{n},5]&8 @ f.py:1\n{cut}\
                aten::_scaled_dot_product_flash_attention_for_cpu(query=%3, key=%{key}, value=%{value}, {hidden}, scale=none) -> [%9:float32[2,{n},4]&9, %10:float32[]&10] @ f.py:2\nresult %9 @ f.py:3\nfinished\n", a + n, a + n))
        };
        match follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// A bias of `addmm` has the same cells for every row, or it is some rows of something itself.
    #[test_case("[4]" => "matches"; "the same for every row")]
    #[test_case("[n,4]" => "unclear"; "a row for each")]
    fn a_product_with_a_bias(shape: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:5, h:4} f32 ^\n  chip:pd1: pad x axis=t 5→6 → x.s : {t:5▹6/chip, h:4} f32  after(chip:ld1)\n  chip:ld2: load v ← ext → v : {h:4, k:4} f32 ^\n  chip:ld3: load w ← ext → w : {k:4} f32 ^\n  \
            chip:m1: matmul x.s[t/chip, h], v[h, k] contract=h → a : {t:5▹6/chip, k:4} f32  after(chip:pd1, chip:ld2)\n  chip:e1: add a[t/chip, k], w[k] → y : {t:5▹6/chip, k:4} f32  after(chip:m1, chip:ld3)\n  return y\n";
        let bias = |n: usize| if shape == "[4]" { "%1".to_string() } else { format!("%7:float32{}&7", shape.replace('n', &n.to_string())) };
        let log = |r: usize| (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[5,4]&0 at [0,0]\ninput w %1:float32[4]&1 at [0]\ninput v %2:float32[4,4]&2 at [0,0]\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %3:float32[{n},4]&0 @ f.py:1\n\
            aten::addmm(self={bias}, mat1=%3, mat2=%2, beta=1, alpha=1) -> %9:float32[{n},4]&9 @ f.py:2\nresult %9 @ f.py:3\nfinished\n", 3 * r, 3 + 2 * r, n = 3 - r, bias = bias(3 - r)));
        match follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::Different(f) => format!("different: {}", f[0]),
            Answer::LooksEqual(_) => "looks equal".into(),
            Answer::Unclear(_) => "unclear".into(),
        }
    }

    /// The sum of the rows of `x` that the ranks divide. `of`: which piece each rank takes.
    fn divided(rows: usize, of: &[usize]) -> String {
        let (n, all) = (of.len(), rows.div_ceil(of.len()));
        let system = format!("topology\n  level chip device\n  level node = chip × {n}  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:{rows}, h:4}} f32 ^\n  chip:pd1: pad x axis=t {rows}→{} → x.s : {{t:{rows}▹{}/chip, h:4}} f32  after(chip:ld1)\n  \
            chip:e1: sum x.s[t/chip, h] over=t → y.p : {{h:4}} f32 +chip  after(chip:pd1)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order={:?} → y : {{h:4}} f32 ^  after(chip:e1)\n  return y\n", all * n, all * n, (0..n).collect::<Vec<_>>()).replace(", 1", " 1").replace(", 2", " 2").replace(", 3", " 3");
        let group = (0..n).map(|r| r.to_string()).collect::<Vec<_>>().join(",");
        let log = |(r, k): (usize, &usize)| {
            let (a, b) = ((k * all).min(rows), ((k + 1) * all).min(rows));
            (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of {n}\ninput x %0:float32[{rows},4]&0 at [0,0]\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %1:float32[{},4]&0 @ f.py:1\naten::sum(self=%1, dim=[0], keepdim=false, dtype=none) -> %2:float32[4]&2 @ f.py:2\n\
                begin 0 c10d::allreduce_(tensors=[%2]) group 0 [{group}] reduce sum @ f.py:3\nwaited 0\nresult %2 @ f.py:4\nfinished\n", k * all, (k + 1) * all, b - a))
        };
        let system = moonlet::System::parse("s", &system).unwrap();
        match follow(&system, &of.iter().enumerate().map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::Different(f) => format!("different: {}", f[0]),
            Answer::LooksEqual(_) => "looks equal".into(),
            Answer::Unclear(_) => "unclear".into(),
        }
    }

    /// Pieces that are equal parts of what is there are also pieces of the padded axis, and a rank can have no rows.
    #[test_case(5, &[0, 1] => "matches"; "3 and 2")]
    #[test_case(4, &[0, 1, 2] => "matches"; "2, 2 and none")]
    #[test_case(7, &[0, 1, 2] => "matches"; "3, 3 and a single one")]
    #[test_case(2, &[0, 1, 2, 3] => "matches"; "two ranks without rows")]
    #[test_case(5, &[1, 0] => "matches"; "the other way round")]
    #[test_case(2, &[3, 2, 1, 0] => "unclear"; "ranks without rows that have the first pieces in the system")]
    fn sums_of_pieces(rows: usize, of: &[usize]) -> String {
        divided(rows, of)
    }

    #[test]
    fn rows_of_a_piece() {
        let why = Lost::new(false, "", "");
        let piece = |axis: &str, inner, count, k| Piece { of: 0, dims: vec![Digit::all(axis, inner), Digit::all("h", 4)], fixed: [(Digit::new(axis, inner, count), k)].into(), sums: vec![] };
        let span = |p: &Piece, dim, axis, size| Uneven::of(p, dim, axis, size, &why).map(|u| u.span);
        assert_eq!(span(&piece("t", 2, 3, 1), 0, "t", 6), Some(Span::new(2, 2, 6, true)));
        // another axis, another size, and an axis in the other dimension
        assert_eq!([span(&piece("a", 2, 3, 1), 0, "t", 6), span(&piece("t", 2, 3, 1), 0, "t", 8), span(&piece("t", 2, 3, 1), 1, "t", 6)], [None, None, None]);
        let other = |of| Uneven { whole: Ok(vec![Piece { of, ..piece("t", 5, 1, 0) }]), dim: 0, span: Span::new(3 * of, 3 - of, 5, true), why: why.clone() };
        assert!(Uneven::joined(vec![other(0), other(1)]).is_none(), "of two values");
        assert_eq!(Span::new(0, 3, 5, false), Span::new(0, 3, 5, true), "without padding");
    }

    /// Only dimensions with one cell each can change places.
    #[test_case(1, &[1, 1, 3], 1 => Some((1, "t".to_string())); "one cell in both")]
    #[test_case(0, &[1, 1, 3], 1 => Some((0, "t".to_string())); "the dimension that it is")]
    #[test_case(1, &[3, 3, 3], 3 => None; "as many cells in both")]
    #[test_case(2, &[1, 1, 3], 1 => None; "more cells in the other one")]
    #[test_case(3, &[1, 1, 3], 1 => None; "no such dimension")]
    fn rows_along_another_dimension(dim: usize, shape: &[usize], rows: usize) -> Option<(usize, String)> {
        let piece = Piece { of: 0, dims: vec![Digit::all("t", 5), vec![], Digit::all("h", 3)], fixed: Fixed::new(), sums: vec![] };
        let u = Uneven { whole: Ok(vec![piece]), dim: 0, span: Span::new(5, rows, 5, true), why: Lost::new(false, "", "") };
        let u = u.along(dim, shape)?;
        let axis = u.axis(&u.whole.as_ref().ok()?[0])?.to_string();
        Some((u.dim, axis))
    }

    #[test_case(Span::new(0, 3, 5, true), Span::new(3, 2, 5, true) => Some(Span::new(0, 5, 5, true)); "all rows")]
    #[test_case(Span::new(0, 3, 5, true), Span::new(3, 3, 5, false) => Some(Span::new(0, 6, 5, false)); "padding that is not known")]
    #[test_case(Span::new(3, 3, 5, true), Span::new(5, 3, 5, true) => Some(Span::new(3, 6, 5, true)); "nothing but padding after it")]
    #[test_case(Span::new(3, 3, 5, true), Span::new(0, 3, 5, true) => None; "another order")]
    #[test_case(Span::new(0, 2, 5, true), Span::new(3, 2, 5, true) => None; "a row is missing")]
    #[test_case(Span::new(0, 3, 5, true), Span::new(5, 3, 5, true) => None; "padding before the end")]
    #[test_case(Span::new(0, 3, 5, true), Span::new(2, 0, 5, true) => Some(Span::new(0, 3, 5, true)); "no rows")]
    fn spans_after_each_other(a: Span, b: Span) -> Option<Span> {
        a.and(&b)
    }

    /// The system divides 5 rows into 3 and 3.
    #[test]
    fn which_piece_some_rows_are() {
        let program = Program::of(&system(EXP, true), &moonlet::ops::known()).unwrap();
        let numbers = |start, len, rank| program.numbers("t", &Span::new(start, len, 5, true), rank).into_iter().map(|n| n.1).collect::<Vec<_>>();
        assert_eq!((numbers(0, 3, 1), numbers(3, 2, 0), numbers(3, 3, 0), numbers(2, 3, 0), numbers(5, 0, 0)), (vec![0], vec![1], vec![1], vec![], vec![]));
    }
}
