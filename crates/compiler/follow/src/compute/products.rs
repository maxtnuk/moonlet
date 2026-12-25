//! Operations of two tensors, whose axes belong together: products, sums of two, `lookup` and attention.

use moonlet_same::{Expr, Id};
use crate::cells::number::{elem, is_whole};
use crate::compute::{Added, Computer, Known, Lost, Proof};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Dim, Fixed, aligned, merged};
use crate::system::chains::Reader;

impl Computer<'_> {
    /// The rows of a table with these numbers, or its cells along another dimension.
    pub(super) fn lookup(&self, table: &str, ids: &Arg, dim: i64, out: &Tensor) -> Known {
        let numbers = ids.tensor().filter(|t| is_whole(elem(&t.dtype))).ok_or_else(|| self.unknown(" without numbers of cells"))?;
        let (tables, numbers) = (self.read(table)?, self.known(numbers)?);
        self.whole_sums("lookup", &tables)?;
        self.whole_sums("lookup", &numbers)?;
        let at = dim.rem_euclid(tables[0].dims.len().max(1) as i64) as usize;
        let mut found: Vec<Piece> = vec![];
        for t in &tables {
            let Some(axis) = self.axis(t, dim) else { continue };
            for n in numbers.iter().filter(|n| self.shared(t, n).is_empty()) {
                let e = Expr { op: "lookup".into(), attrs: vec![axis.clone()], reads: vec![t.of, n.of], result: 0, elem: elem(&out.dtype).into() };
                let mut dims = t.dims.clone();
                dims.splice(at..=at, n.dims.iter().cloned());
                let fixed: Fixed = t.fixed.iter().chain(&n.fixed).map(|(d, k)| (d.clone(), *k)).collect();
                for of in self.program.lines(e) {
                    let p = Piece { of, dims: dims.clone(), fixed: fixed.clone(), sums: vec![] };
                    if !found.contains(&p) {
                        found.push(p);
                    }
                }
            }
        }
        match found.is_empty() {
            false => Ok(found),
            // a program can look up in its piece of the table, and set to 0 what it does not have
            true if tables.iter().all(|t| self.axis(t, dim).is_none()) => Err(self.lost(false, format!("lookup in {}, over cells that are not all of an axis", self.program.name(&tables[0])))),
            true => Err(self.not_there("lookup", &[&tables[0], &numbers[0]], out, 0)),
        }
    }

    /// `softmax(query · key · scale) · value`, which PyTorch does at once, in an operation for each kind of device. With a mask it is
    /// understood only as `causal_inf`.
    pub(super) fn attention(&self, out: &Tensor) -> Known {
        for (name, value) in &self.call.args {
            let plain = match name.as_str() {
                "query" | "key" | "value" | "compute_log_sumexp" | "return_debug_mask" | "enable_gqa" => true,
                "dropout_p" => *value == Arg::Number(0.0),
                "is_causal" | "attn_mask" => true,
                "dropout_mask" => *value == Arg::None,
                "scale" => matches!(value, Arg::Number(_) | Arg::None),
                _ => false,
            };
            if !plain {
                return Err(self.unknown(&format!(" with this {name}")));
            }
        }
        // it rounds once to a smaller type, and a system after each of the steps
        if !matches!(elem(&out.dtype), "f32" | "f64") {
            return Err(self.unknown(&format!(" in {}", elem(&out.dtype))));
        }
        let (q, k, v) = (self.read("query")?, self.read("key")?, self.read("value")?);
        let batch: String = ('a'..='h').take(q[0].dims.len().saturating_sub(2)).collect();
        let part = |two: &str| format!("{batch}{two}");
        let (last, before) = (|s: Vec<usize>| s.last().copied().unwrap_or(1), |s: Vec<usize>| s.iter().rev().nth(1).copied().unwrap_or(1));
        let shape = [&q[0].shape()[..batch.len()], &[before(q[0].shape()), before(k[0].shape())]].concat();
        if [&k, &v].iter().any(|x| x[0].dims.len() != q[0].dims.len()) || last(q[0].shape()) != last(k[0].shape()) {
            return Err(self.unknown(" of these shapes"));
        }
        let weights = Tensor { shape, ..out.clone() };
        let mut scores = self.program.alike(self.pairs("matmul", &q, &k, [&part("qd"), &part("kd"), &part("qk")], &weights)?);
        let scale = if let Arg::Number(n) = self.call.arg("scale") { *n } else { 1.0 / (last(q[0].shape()) as f64).sqrt() };
        if scale != 1.0 {
            let all: Vec<_> = self.chains(&scores).into_iter().map(|(p, l)| (p, l.scaled(scale))).collect();
            let known = self.numbered(all.clone(), &weights).map_err(|_| self.misread(all, &weights, Reader::Line("softmax")))?;
            scores = self.program.alike(known);
        }
        let mask = match (self.call.arg("is_causal"), self.call.arg("attn_mask")) {
            (Arg::Bool(false) | Arg::None, Arg::None) => None,
            (Arg::Bool(true), Arg::None) => Some(self.causal(&weights.shape)),
            (Arg::Bool(false) | Arg::None, Arg::Tensor { .. }) => Some(self.attention_mask("attn_mask")),
            _ => Some(None),
        };
        // numbers that come from an input are added, as in the system
        let given = self.call.arg("attn_mask").tensor().filter(|m| m.dtype == out.dtype && *self.call.arg("is_causal") != Arg::Bool(true));
        if let (Some(None), Some(Ok(given))) = (&mask, given.map(|m| self.known(m))) {
            let sum = self.elementwise("add", scores, given, &weights).map_err(|e| Lost { proof: Proof::Open, ..e })?;
            scores = self.program.alike(sum);
        } else if let Some(mask) = mask {
            let mask = mask.ok_or_else(|| self.unknown(" with this mask"))?;
            scores = self.program.alike(self.masked(&scores, &mask, elem(&out.dtype)));
            if scores.is_empty() {
                return Err(self.unknown(" with a mask that the plan does not have here"));
            }
        }
        let weights = self.unary_of("softmax", &scores, &weights, Some(-1))?;
        self.pairs("matmul", &self.program.alike(weights), &v, [&part("qk"), &part("kd"), &part("qd")], out)
    }

    /// Dimensions are counted from the last one.
    pub(crate) fn elementwise(&self, name: &str, a: Vec<Piece>, b: Vec<Piece>, out: &Tensor) -> Known {
        let all: String = ('a'..='z').take(out.shape.len()).collect();
        let last = |n: usize| &all[all.len() - n..];
        let (l, r) = (last(a[0].dims.len()).to_string(), last(b[0].dims.len()).to_string());
        self.pairs(name, &a, &b, [&l, &r, &all], out)
    }

    pub(super) fn binary(&self, name: &str, (a, b): (&str, &str), letters: [&str; 3], out: &Tensor) -> Known {
        self.pairs(name, &self.read(a)?, &self.read(b)?, letters, out)
    }

    /// `letters`: which dimensions of the operands and of the result belong together. One that the result does not have is summed.
    pub(super) fn pairs(&self, name: &str, all_a: &[Piece], all_b: &[Piece], letters: [&str; 3], out: &Tensor) -> Known {
        let (a, b) = (&all_a[0], &all_b[0]);
        // the names of the axes do not matter for this
        if !takes_sums(name, !a.sums.is_empty(), !b.sums.is_empty()) {
            let (x, y) = (self.program.name(a), self.program.name(b));
            let (part, whole) = if a.sums.is_empty() { (all_b, all_a) } else { (all_a, all_b) };
            let reads = |e: &Expr, p: &Piece, w: &Piece| e.op == "add" && (e.reads == [p.of, w.of] || e.reads == [w.of, p.of]);
            let later = || part.iter().any(|p| whole.iter().any(|w| self.program.whole.all().iter().any(|e| reads(e, p, w))));
            let adds = (name == "add" || name == "sub" && b.sums.is_empty()).then(|| Box::new(Added { name: self.program.name(&whole[0]), later: later(), made: (name == "add").then_some(out.id), parts: part[0].sums.iter().flat_map(|s| s.keys()).map(|d| d.count).product() }));
            return Err(Lost { early: true, adds, ..self.lost(Proof::Off, format!("{name} of {x} and {y}, before the ranks added up their parts")) });
        }
        let mut found: Vec<Piece> = vec![];
        for a in all_a {
            for b in all_b {
                for made in a.combined(b, letters, &self.shared(a, b)).into_iter().filter(|m| name == "matmul" || m.over.is_empty()) {
                    let e = Expr { op: name.into(), attrs: made.over.clone(), reads: vec![a.of, b.of], result: 0, elem: elem(&out.dtype).into() };
                    for p in self.program.lines(e).into_iter().map(|of| made.clone().of(of)) {
                        let counted = self.program.counted_with_padding(&p, self.rank);
                        found.extend([vec![p], counted].concat().into_iter().filter(|p| !found.contains(p)).collect::<Vec<_>>());
                    }
                }
            }
        }
        // a sum over a single cell adds nothing: PyTorch can write an outer product as `x[:, None] @ y[None, :]`
        let single = |p: &Piece, own: &str| own.chars().zip(&p.dims).all(|(l, d)| letters[2].contains(l) || d.is_empty());
        if found.is_empty() && name == "matmul" && letters[2].len() > 1 && single(a, letters[0]) && single(b, letters[1]) {
            return self.pairs("mul", all_a, all_b, letters, out);
        }
        if found.is_empty() { Err(self.not_there(name, &[a, b], out, 0)) } else { Ok(found) }
    }

    fn shared(&self, a: &Piece, b: &Piece) -> Vec<String> {
        let other = self.program.axes(b.of);
        self.program.axes(a.of).iter().filter(|x| other.contains(x)).map(|x| x.0.to_string()).collect()
    }
}

/// Whether an operation of two operands gives a part of the sum if each rank does it with its parts. `a` and `b`: which ones are parts.
fn takes_sums(name: &str, a: bool, b: bool) -> bool {
    match name {
        "add" | "sub" => a == b,
        "maximum" | "minimum" => !a && !b,
        "div" => !b,
        _ => !a || !b,
    }
}

/// A piece of the result of an operation, before it is known whether the system has that result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Unnamed {
    /// The axes that were summed.
    pub(super) over: Vec<String>,
    pub(super) dims: Vec<Dim>,
    pub(super) fixed: Fixed,
    pub(super) sums: Vec<Fixed>,
}

impl Unnamed {
    pub(super) fn of(self, of: Id) -> Piece {
        Piece { of, dims: self.dims, fixed: self.fixed, sums: self.sums }
    }
}

impl Piece {
    /// What the dimensions mean for the axes `shared`, which both operands have. Several answers are all right: of an axis that both have one
    /// cell of, nothing says whether it is summed. None if this is no computation over named axes.
    pub(super) fn combined(&self, b: &Piece, [la, lb, lo]: [&str; 3], shared: &[String]) -> Vec<Unnamed> {
        let dim = |p: &Piece, letters: &str, l: char| letters.find(l).map_or(vec![], |k| p.dims[k].clone());
        let has = |d: &Dim, axis: &str| d.iter().any(|x| x.axis == axis);
        let mut letters: Vec<char> = la.chars().chain(lb.chars()).collect();
        letters.sort_unstable();
        letters.dedup();
        let (mut over, mut open) = (vec![], vec![]);
        // what each dimension of the result is, and the axes in it that `self` has too
        let mut kept_dims: Vec<(char, Dim)> = vec![];
        let mut kept_axes: Vec<String> = vec![];
        for l in &letters {
            let (x, y, summed) = (dim(self, la, *l), dim(b, lb, *l), !lo.contains(*l));
            // a sum over cells that are repeated counts them several times
            if summed && (x != y || x.iter().any(Digit::is_copy)) {
                return vec![];
            }
            let Some(parts) = aligned(&x, &y) else { return vec![] };
            // a shared axis has one place, and one that is not shared cannot be in the same dimension of both
            let one_place = |[x, y]: &[Dim; 2]| x.iter().chain(y).all(|d| d.is_copy() || shared.contains(&d.axis) == (has(x, &d.axis) && has(y, &d.axis)));
            if !parts.iter().all(one_place) {
                return vec![];
            }
            if summed {
                over.extend(x.iter().map(|d| d.axis.clone()));
            } else {
                kept_axes.extend(parts.iter().flat_map(|[x, _]| x).map(|d| d.axis.clone()));
                kept_dims.push((*l, merged(parts.into_iter().flat_map(|[x, y]| if x.iter().all(Digit::is_copy) && !y.is_empty() { y } else { x }))));
            }
        }
        let sums_exist = letters.iter().any(|l| !lo.contains(*l));
        for axis in shared {
            let of = |p: &Piece| p.fixed.iter().filter(|(d, _)| d.axis == *axis).map(|(d, n)| (d.clone(), *n)).collect::<Vec<_>>();
            if of(self) != of(b) {
                return vec![];
            }
            let kept = kept_axes.contains(axis);
            let summed = over.contains(axis);
            if kept && summed {
                return vec![];
            }
            if !kept && !summed && sums_exist {
                open.push(axis.clone());
            }
        }
        over.sort_unstable();
        over.dedup();
        let dims: Vec<Dim> = lo.chars().map(|l| kept_dims.iter().find(|(k, _)| *k == l).map_or(vec![], |(_, d)| d.clone())).collect();
        let mut all = vec![];
        for choice in 0..1usize << open.len().min(8) {
            let mut over = over.clone();
            over.extend(open.iter().enumerate().filter(|(k, _)| choice >> k & 1 == 1).map(|(_, axis)| axis.clone()));
            let of_both = self.fixed.iter().chain(&b.fixed).map(|(d, n)| (d.clone(), *n));
            let (terms, fixed): (Fixed, Fixed) = of_both.partition(|(d, _)| over.contains(&d.axis));
            // a sum of a product with a part of a sum is over both
            let mut sums = if self.sums.is_empty() { b.sums.clone() } else { [self.sums.clone(), b.sums.clone()].concat() };
            if sums.is_empty() && !terms.is_empty() {
                sums.push(Fixed::new());
            }
            if sums.iter().any(|s| s.keys().any(|d: &Digit| terms.keys().any(|t| t.axis == d.axis))) {
                continue;
            }
            sums.iter_mut().for_each(|s| s.extend(terms.clone()));
            all.push(Unnamed { over, dims: dims.clone(), fixed, sums });
        }
        all
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use test_case::test_case;
    use crate::compute::tests::piece;

    pub(in crate::compute) fn over(a: &Piece, b: &Piece, shared: &[&str]) -> Vec<String> {
        a.combined(b, ["ik", "kj", "ij"], &shared.iter().map(|s| s.to_string()).collect::<Vec<_>>()).iter().map(|m| format!("{:?} {}", m.over, m.sums.len())).collect()
    }

    #[test_case(&[("h", 0)], &[("h", 0)], &["h"] => vec!["[\"h\"] 1"]; "the same cells of h")]
    #[test_case(&[], &[], &["h"] => vec!["[\"h\"] 0"]; "all cells of h")]
    #[test_case(&[("h", 0)], &[("h", 1)], &["h"] => Vec::<String>::new(); "other cells of h")]
    #[test_case(&[], &[], &["h", "f"] => Vec::<String>::new(); "an axis of both in another place")]
    #[test_case(&[("b", 1)], &[("b", 1)], &["h", "b"] => vec!["[\"h\"] 0", "[\"h\", \"b\"] 1"]; "an axis that nobody sees")]
    fn products(a: &[(&str, usize)], b: &[(&str, usize)], shared: &[&str]) -> Vec<String> {
        over(&piece(&[&["t"], &["h"]], a), &piece(&[&["h"], &["f"]], b), shared)
    }

    /// `a` has h whole, and is repeated along the first dimension. With `b` cut in two there, each half of `b` goes with all of h.
    #[test_case(&["", "t"], &["g", "t"], &["t"] => Some(vec!["g".to_string(), "t".into()]); "repeated for the groups")]
    #[test_case(&["t", ""], &["t", "g"], &["t"] => Some(vec!["t".to_string(), "g".into()]); "the other order")]
    #[test_case(&["t", ""], &["g", "t"], &["t"] => None; "repeated in another order than the groups")]
    #[test_case(&["", "t"], &["t", "g"], &["t"] => None; "the other way round")]
    #[test_case(&["", "t"], &["u", "t"], &["t", "u"] => None; "repeated where both have an axis")]
    #[test_case(&["", "t"], &["", "t"], &["t"] => Some(vec![String::new(), "t".into()]); "both repeated")]
    fn repeated_cells(a: &[&str], b: &[&str], shared: &[&str]) -> Option<Vec<String>> {
        let shared: Vec<String> = shared.iter().map(|s| s.to_string()).collect();
        let made = piece(&[a, &["h"]], &[]).combined(&piece(&[b, &["h"]], &[]), ["bh", "bh", "bh"], &[&shared[..], &["h".into()]].concat());
        made.first().map(|m| m.dims[0].iter().map(|d| d.axis.clone()).collect())
    }

    /// Of two whole values, a part and a whole value, a whole value and a part, and two parts.
    #[test_case("add" => [true, false, false, true]; "add")]
    #[test_case("sub" => [true, false, false, true]; "sub")]
    #[test_case("div" => [true, true, false, false]; "div")]
    #[test_case("mul" => [true, true, true, false]; "mul")]
    #[test_case("maximum" => [true, false, false, false]; "maximum")]
    #[test_case("minimum" => [true, false, false, false]; "minimum")]
    fn parts_of_a_sum(name: &str) -> [bool; 4] {
        [(false, false), (true, false), (false, true), (true, true)].map(|(a, b)| takes_sums(name, a, b))
    }

    #[test]
    fn a_sum_over_repeated_cells_is_not_known() {
        let x = piece(&[&["t"], &["", "h"]], &[]);
        assert!(x.combined(&x, ["ti", "ti", "t"], &["t".into(), "h".into()]).is_empty());
        assert_eq!(x.combined(&x, ["ti", "ti", "ti"], &["t".into(), "h".into()]).len(), 1);
    }
}
