//! Operations of one tensor, along one of its axes or on each cell: `sum`, `softmax`, the largest, bounds.

use moonlet::Decimal;
use moonlet_same::Expr;
use crate::cells::number::{Compared, elem, number_of};
use crate::compute::{Computer, Known, Lost};
use crate::compute::products::Unnamed;
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed};
use crate::system::chains::Reader;

impl Computer<'_> {
    pub(super) fn unary(&self, name: &str, out: &Tensor, over: Option<i64>) -> Known {
        if let Some(step) = self.call.arg("self").tensor().and_then(|t| (self.step)(t)) {
            let lost = step.lost(self.program, Reader::Line(name), &self.call.place);
            return Err(Lost { sure: lost.sure && (name != "softmax" || self.weighs), ..lost });
        }
        let x = self.read("self").map_err(|e| Lost { sure: e.sure && e.back != Some(name), ..e })?;
        self.unary_of(name, &x, out, over)
    }

    /// `over`: a dimension that the operation needs all of.
    pub(crate) fn unary_of(&self, name: &str, all: &[Piece], out: &Tensor, over: Option<i64>) -> Known {
        self.whole_sums(name, all)?;
        let mut found = vec![];
        for p in all {
            let attrs = match over {
                None => vec![],
                Some(d) => match self.axis(p, d) {
                    Some(axis) => vec![format!("over={axis}")],
                    None => continue,
                },
            };
            let e = Expr { op: name.into(), attrs, reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
            found.extend(self.program.whole.find(e).map(|of| Piece { of, ..p.clone() }));
        }
        match over {
            _ if !found.is_empty() => Ok(found),
            Some(d) if all.iter().all(|p| self.axis(p, d).is_none()) => Err(self.not_whole(name, &all[0])),
            _ => Err(self.not_there(name, &[&all[0]], out, 0)),
        }
    }

    /// Along one dimension. Of a rank that has only a piece of the axis, the result is a part of the sum.
    pub(super) fn sum(&self, out: &Tensor) -> Known {
        if let Some(found) = self.sums(out) {
            return Ok(found);
        }
        let (dim, keep) = self.removed(out)?;
        let all = self.read("self")?;
        let found = self.summed(&all, dim, keep, out);
        if found.is_empty() { Err(self.not_there("sum", &[&all[0]], out, 0)) } else { Ok(found) }
    }

    /// Along several dimensions: one after the other, in the order that the system has. In a small type PyTorch rounds once.
    fn sums(&self, out: &Tensor) -> Option<Vec<Piece>> {
        let x = self.call.arg("self").tensor()?;
        let n = x.shape.len();
        // without any it is all of them
        let mut left: Vec<usize> = match self.call.arg("dim") {
            Arg::List(dims) => dims.iter().map(|d| Some(d.whole()?.rem_euclid(n as i64) as usize)).collect::<Option<_>>()?,
            Arg::None => vec![],
            _ => return None,
        };
        if left.is_empty() {
            left = (0..n).collect();
        }
        if left.len() < 2 || x.dtype != out.dtype || !matches!(elem(&out.dtype), "f32" | "f64") {
            return None;
        }
        let mut found = self.known(x).ok()?.into_iter().map(|p| (p, left.clone())).collect::<Vec<_>>();
        for _ in 0..left.len() {
            let step = |(p, left): &(Piece, Vec<usize>)| left.iter().flat_map(|d| {
                let rest: Vec<usize> = left.iter().copied().filter(|k| k != d).collect();
                self.summed(std::slice::from_ref(p), *d, true, out).into_iter().map(move |p| (p, rest.clone()))
            }).collect::<Vec<_>>();
            found = found.iter().flat_map(step).collect();
        }
        let keep = *self.call.arg("keepdim") == Arg::Bool(true);
        let whole = |(mut p, _): (Piece, Vec<usize>)| {
            let mut k = 0;
            p.dims.retain(|_| (keep || !left.contains(&k), k += 1).0);
            p
        };
        let found: Vec<Piece> = found.into_iter().map(whole).collect();
        (!found.is_empty()).then_some(found)
    }

    /// The largest cell along one dimension.
    pub(super) fn largest(&self, out: &Tensor) -> Known {
        let (dim, keep) = self.removed(out)?;
        let all = self.read("self")?;
        self.whole_sums("amax", &all)?;
        let axes: Vec<_> = all.iter().filter_map(|p| Some((p, self.axis(p, dim as i64)?))).collect();
        if axes.is_empty() {
            // the ranks can still put the largest of each piece together
            return Err(self.lost(false, format!("amax of {}, over cells that are not all of an axis", self.program.name(&all[0]))));
        }
        let mut found = vec![];
        for (p, axis) in axes {
            let e = Expr { op: "amax".into(), attrs: vec![format!("over={axis}")], reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
            let mut dims = p.dims.clone();
            if keep { dims[dim].clear() } else { drop(dims.remove(dim)) }
            found.extend(self.program.whole.find(e).map(|of| Piece { of, dims, ..p.clone() }));
        }
        if found.is_empty() { Err(self.not_there("amax", &[&all[0]], out, 0)) } else { Ok(found) }
    }

    /// The only dimension that `sum` or `amax` goes over, and whether the result keeps it with one cell.
    pub(crate) fn removed(&self, out: &Tensor) -> Result<(usize, bool), Lost> {
        let x = self.call.arg("self").tensor().ok_or_else(|| self.unknown(""))?;
        if x.dtype != out.dtype {
            return Err(self.unknown(" in another element type"));
        }
        let dim = match self.call.arg("dim") {
            Arg::List(all) if all.len() == 1 => all[0].whole(),
            // all dimensions
            Arg::List(_) | Arg::None if x.shape.len() == 1 => Some(0),
            n => n.whole(),
        };
        let dim = dim.ok_or_else(|| self.unknown(" along several dimensions"))?.rem_euclid(x.shape.len().max(1) as i64) as usize;
        Ok((dim, *self.call.arg("keepdim") == Arg::Bool(true)))
    }

    /// The sums of the system over the cells of one dimension.
    pub(crate) fn summed(&self, all: &[Piece], dim: usize, keep: bool, out: &Tensor) -> Vec<Piece> {
        let mut found = vec![];
        for p in all {
            let axes: Vec<&str> = self.program.axes(p.of).into_iter().map(|a| a.0).collect();
            for made in p.added(dim, keep, &axes) {
                let e = Expr { op: "sum".into(), attrs: vec![format!("over={}", made.over[0])], reads: vec![p.of], result: 0, elem: elem(&out.dtype).into() };
                let new = self.program.whole.find(e).map(|of| made.of(of));
                let new = new.into_iter().flat_map(|p| [vec![p.clone()], self.program.counted_with_padding(&p, self.rank)].concat());
                found.extend(new.filter(|p| !found.contains(p)).collect::<Vec<_>>());
            }
        }
        found
    }

    /// The bounds of a `clamp`, the lower one first.
    pub(crate) fn bounds(&self) -> Result<Vec<(&'static str, f64)>, Lost> {
        let mut bounds = vec![];
        for (arg, name) in [("min", "clamp_min"), ("max", "clamp_max")] {
            match self.call.arg(arg) {
                Arg::Number(n) => bounds.push((name, *n)),
                Arg::None => {}
                _ => return Err(self.unknown(" with a tensor")),
            }
        }
        Ok(bounds)
    }

    /// PyTorch does both bounds at once, first the lower one. The other order is the same unless they are the wrong way round.
    pub(super) fn clamp(&self, out: &Tensor) -> Known {
        let bounds = self.bounds()?;
        let x = self.read("self")?;
        let first = self.clamped(&x, &bounds, out);
        match bounds[..] {
            [low, high] if low.1 <= high.1 => first.or_else(|e| self.clamped(&x, &[high, low], out).map_err(|_| e)),
            _ => first,
        }
    }

    /// One `clamp_min` or `clamp_max` after the other.
    pub(super) fn clamped(&self, x: &[Piece], bounds: &[(&str, f64)], out: &Tensor) -> Known {
        let mut made = x.to_vec();
        for (name, by) in bounds {
            self.whole_sums(name, &made)?;
            let mut found = vec![];
            for p in &made {
                let same = |e: &&Expr| e.op == *name && e.reads == [p.of] && e.elem == elem(&out.dtype) && number_of(&e.attrs, "by").is_some_and(|n| Compared::of(&e.elem, n, *by) == Compared::Same);
                found.extend(self.program.whole.all().iter().filter(same).filter_map(|e| Some(Piece { of: self.program.whole.find(e.clone())?, ..p.clone() })));
            }
            if found.is_empty() {
                let near = self.program.whole.all().iter().find(|e| e.op == *name && made.iter().any(|p| e.reads == [p.of])).and_then(|e| number_of(&e.attrs, "by"));
                // as on a line
                let shown = |n: f64| Decimal::new(n).map_or(n.to_string(), |d| d.to_string());
                let but = near.map_or("which the system does not compute".to_string(), |n| format!("and the system has by={}", shown(n)));
                // an infinite bound does nothing, or makes all cells the same
                let sure = self.program.understood && by.is_finite() && !made.iter().any(|p| self.program.blind[p.of]);
                // a factor can come after the bound: max(x · 2, 1) is max(x, 0.5) · 2
                return Err(Lost { way: true, ..self.lost(sure, format!("{name} of {} by={}, {but}", self.program.name(&made[0]), shown(*by))) });
            }
            made = self.program.alike(found);
        }
        Ok(made)
    }

    fn not_whole(&self, name: &str, x: &Piece) -> Lost {
        self.lost(self.program.understood, format!("{name} of {}, over cells that are not all of an axis", self.program.name(x)))
    }

    pub(super) fn whole_sums(&self, name: &str, x: &[Piece]) -> Result<(), Lost> {
        if x[0].sums.is_empty() {
            return Ok(());
        }
        let back = match name {
            "exp" => Some("log"),
            "log" => Some("exp"),
            _ => None,
        };
        Err(Lost { back, ..self.lost(true, format!("{name} of {}, before the ranks added up their parts", self.program.name(&x[0]))) })
    }

    /// The axis that this dimension is all of.
    pub(crate) fn axis(&self, p: &Piece, dim: i64) -> Option<String> {
        let d = &p.dims[dim.rem_euclid(p.dims.len().max(1) as i64) as usize];
        let axes = self.program.axes(p.of);
        // of an axis with one cell nothing is left to see
        axes.iter().find(|(a, n)| *n > 1 && *d == Digit::all(a, *n)).map(|(a, _)| a.to_string())
    }

    pub(super) fn topk(&self, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let all = self.read("self")?;
        self.whole_sums("topk", &all)?;
        let (k, dim) = (self.call.arg("k").whole(), self.call.arg("dim").whole().unwrap_or(-1));
        let found = outs.iter().enumerate().map(|(result, o)| {
            // the numbers of the cells are i64 in PyTorch, whatever the system has
            let elem = if result == 1 { "i32" } else { elem(&o.dtype) };
            let mut found = vec![];
            for (n, p) in all.iter().flat_map(|p| self.chosen(p, dim, result, elem)) {
                if Some(n as i64) == k && !found.contains(&p) {
                    found.push(p);
                }
            }
            found
        });
        let found: Vec<Vec<Piece>> = found.collect();
        if all.iter().all(|p| self.axis(p, dim).is_none()) {
            return Err(self.not_whole("topk", &all[0]));
        }
        let each = found.into_iter().zip(outs).enumerate();
        Ok(each.map(|(k, (f, o))| if f.is_empty() { Err(self.not_there("topk", &[&all[0]], o, k)) } else { Ok(f) }).collect())
    }

    /// A result of each `topk` that the system does along this dimension of the piece, with how many cells that takes.
    fn chosen(&self, p: &Piece, dim: i64, result: usize, elem: &str) -> Vec<(usize, Piece)> {
        let Some(axis) = self.axis(p, dim) else { return vec![] };
        // the system has a name for the new axis, which PyTorch does not
        let names = self.program.whole.all().iter().filter(|e| matches!(e.op.as_str(), "topk" | "top_k") && e.reads == [p.of]).filter_map(|e| Some((&e.op, e.attrs.get(1)?.strip_prefix("k=")?.split_once(':')?)));
        names.filter_map(|(op, (name, size))| {
            let e = Expr { op: op.clone(), attrs: vec![format!("over={axis}"), format!("k={name}:{size}")], reads: vec![p.of], result, elem: elem.into() };
            let (n, mut dims) = (size.parse().ok()?, p.dims.clone());
            let at = dim.rem_euclid(dims.len() as i64) as usize;
            dims[at] = Digit::all(name, n);
            Some((n, Piece { of: self.program.whole.find(e)?, dims, ..p.clone() }))
        }).collect()
    }

    /// Where the largest cell along a dimension is: the first number that a `topk` of the system gives, which can be i64 there too.
    pub(super) fn argmax(&self, out: &Tensor) -> Known {
        let x = self.call.arg("self").tensor().ok_or_else(|| self.unknown(""))?;
        let dim = match self.call.arg("dim") {
            Arg::None if x.shape.len() == 1 => 0,
            d => d.whole().ok_or_else(|| self.unknown(" along several dimensions"))?,
        };
        let (all, keep) = (self.read("self")?, *self.call.arg("keepdim") == Arg::Bool(true));
        self.whole_sums("argmax", &all)?;
        if all.iter().all(|p| self.axis(p, dim).is_none()) {
            return Err(self.lost(false, format!("argmax of {}, over cells that are not all of an axis", self.program.name(&all[0]))));
        }
        let at = dim.rem_euclid(x.shape.len().max(1) as i64) as usize;
        let first: Vec<Piece> = all.iter().flat_map(|p| self.chosen(p, dim, 1, "i32")).filter_map(|(_, p)| p.taken(at, 0, 1, keep)).collect();
        if first.is_empty() {
            return Err(self.unknown(&format!(" of {}, of which the system has no topk", self.program.name(&all[0]))));
        }
        let mut found = self.program.alike(first);
        found.extend(self.unary_of("convert", &found, out, None).unwrap_or_default());
        Ok(found)
    }
}

impl Piece {
    /// What a sum along a dimension can be: the axis, and the dimensions, the fixed digits and the terms of the result. Of an axis with one cell
    /// here nothing says that it is this dimension, so there can be several answers, which are all right.
    fn added(&self, dim: usize, keep: bool, axes: &[&str]) -> Vec<Unnamed> {
        let mut dims = self.dims.clone();
        let gone = if keep { std::mem::take(&mut dims[dim]) } else { dims.remove(dim) };
        let elsewhere = |axis: &str| dims.iter().flatten().any(|d| d.axis == axis);
        let mut all = vec![];
        for axis in axes.iter().filter(|a| gone.iter().all(|d| d.axis == **a) && !elsewhere(a)) {
            let (terms, fixed): (Fixed, Fixed) = self.fixed.clone().into_iter().partition(|(d, _)| d.axis == **axis);
            let mut sums = self.sums.clone();
            if sums.iter().any(|s| s.keys().any(|d| terms.keys().any(|t| t.axis == d.axis))) {
                continue;
            }
            if sums.is_empty() && !terms.is_empty() {
                sums.push(Fixed::new());
            }
            sums.iter_mut().for_each(|s| s.extend(terms.clone()));
            all.push(Unnamed { over: vec![axis.to_string()], dims: dims.clone(), fixed, sums });
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use test_case::test_case;
    use crate::compute::tests::piece;
    use crate::compute::products::tests::over;

    /// `x : {t:8, h:8}`, of which a rank has 4 cells of t and the second half of h.
    #[test_case(&[&["t"], &["h"]], 1, false => vec!["h 1 0 1"]; "a part of the sum")]
    #[test_case(&[&["t"], &["h"]], 1, true => vec!["h 2 0 1"]; "the dimension stays")]
    #[test_case(&[&["t"], &["h"]], 0, false => vec!["t 1 1 0"]; "another axis, of which h stays cut")]
    #[test_case(&[&["t", "h"]], 0, false => Vec::<String>::new(); "two axes in one dimension")]
    #[test_case(&[&["h"], &["h"]], 0, false => Vec::<String>::new(); "an axis that is also elsewhere")]
    #[test_case(&[&["t"], &["", "h"]], 1, false => Vec::<String>::new(); "repeated cells")]
    #[test_case(&[&["t"], &[]], 1, false => vec!["h 1 0 1"]; "one cell")]
    fn sums(dims: &[&[&str]], dim: usize, keep: bool) -> Vec<String> {
        let p = piece(dims, &[("h", 1)]);
        p.added(dim, keep, &["t", "h"]).into_iter().map(|m| format!("{} {} {} {}", m.over[0], m.dims.len(), m.fixed.len(), m.sums.len())).collect()
    }

    #[test]
    fn a_dimension_with_other_axes_is_not_summed() {
        // the sizes are the same
        assert!(over(&piece(&[&["t"], &["h"]], &[]), &piece(&[&["f"], &["h"]], &[]), &["h"]).is_empty());
    }
}
