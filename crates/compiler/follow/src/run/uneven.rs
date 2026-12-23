//! Collectives and results with pieces that are no equal part of an axis, see [`crate::compute::uneven`].

use crate::compute::{Made, Step};
use crate::compute::uneven::{Span, Uneven};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged_fixed};
use crate::run::{Run, State};
use crate::system::{Moves, Program};
use moonlet::Type;

impl<'a> Run<'a> {
    /// `all_gather` of rows that are padded to the same number. `false` if it is not known which pieces these are.
    pub(super) fn gather_rows(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let Some((all, given)) = self.rows_given(calls) else { return false };
        let same: Vec<Piece> = given[0].iter().filter(|p| given.iter().all(|g| p.like(g, false).is_some())).cloned().collect();
        if same.is_empty() {
            return false;
        }
        for ((r, k), g) in calls.iter().zip(&given) {
            self.ranks[*r].started[*k].given = Ok(g.clone());
        }
        self.compare(calls, places, Moves::Gather, &same, &given);
        self.finish_as(calls, |place, (k, t, n)| {
            // one tensor for each rank, or one for all
            let made = if n > 1 { Some(all[k].clone()) } else { Uneven::joined(all.clone()).filter(|u| u.dim == 0 && t.shape.first() == Some(&u.span.len)) };
            made.map_or_else(|| State::lost(false, "rows that are gathered in another order or shape", place), |u| u.plain().into())
        });
        true
    }

    /// What each rank gives, as rows and as the piece that the system gives it.
    fn rows_given(&self, calls: &[(usize, usize)]) -> Option<(Vec<Uneven>, Vec<Vec<Piece>>)> {
        let steps: Vec<(&Tensor, Option<Uneven>)> = calls.iter().map(|(r, k)| {
            let t = &**self.ranks[*r].started[*k].sent.as_ref()?;
            Some((t, if let Some(Step::Uneven(u)) = &self.ranks[*r].started[*k].step { Some((**u).clone()) } else { None }))
        }).collect::<Option<_>>()?;
        let first = steps.iter().find_map(|s| s.1.as_ref())?;
        let axis = first.axis(first.whole.as_ref().ok()?.first()?)?.to_string();
        let mut all = vec![];
        for ((t, u), (r, k)) in steps.iter().zip(calls) {
            let u = match u {
                Some(u) => u.clone(),
                None => self.ranks[*r].started[*k].given.as_ref().ok()?.iter().find_map(|p| Uneven::of(p, first.dim, &axis, first.span.size, &first.why))?,
            };
            if (u.dim, u.span.size, Some(&u.span.len)) != (first.dim, first.span.size, t.shape.get(first.dim)) {
                return None;
            }
            all.push(u);
        }
        let same: Vec<Piece> = first.whole.as_ref().ok()?.iter().filter(|p| p.sums.is_empty() && all.iter().all(|u| u.whole.as_ref().is_ok_and(|w| w.contains(p)))).cloned().collect();
        let given: Vec<Vec<Piece>> = all.iter().zip(calls).map(|(u, (r, _))| same.iter().flat_map(|p| self.program.divided(p, u, *r)).collect()).collect();
        given.iter().all(|g: &Vec<Piece>| !g.is_empty()).then_some((all, given))
    }

    /// Whether a result has the rows of a value that the system pads: without the padding, or with zeros there.
    pub(super) fn has_rows(&self, r: usize, t: &Tensor, known: &[Piece], want: &Piece, ty: &Type, kept: &[usize]) -> bool {
        let Some((k, axis)) = ty.axes.iter().enumerate().find(|(_, a)| a.size.is_padded()) else { return false };
        let (Some(size), one) = (axis.size.actual(), ty.axes.iter().filter(|a| a.size.is_padded()).count() == 1) else { return false };
        let name = axis.name.as_str();
        let len: usize = want.dims[k].iter().map(|d| d.count).product();
        let start = want.fixed.iter().find(|(d, _)| d.axis == name).map_or(0, |(d, n)| d.inner * n);
        let mut whole = want.clone();
        whole.dims[k] = Digit::all(name, size);
        whole.fixed.retain(|d, _| d.axis != name);
        let fits = |u: &Uneven| {
            let rows = [kept[k], len].map(|n| Span::new(start, n, size, true));
            rows.contains(&u.span) && u.whole.as_ref().is_ok_and(|all| all.iter().any(|p| u.axis(p) == Some(name) && p.same_but_for_single_cells(&whole)))
        };
        let why = crate::compute::Lost::new(false, "", "");
        one && match self.ranks[r].step(t) {
            Some(Step::Uneven(u)) => fits(&u),
            Some(_) => false,
            None => known.iter().any(|p| (0..p.dims.len()).filter_map(|d| Uneven::of(p, d, name, size, &why)).any(|u| fits(&u))),
        }
    }
}

impl State {
    fn lost(sure: bool, why: &str, place: &str) -> State {
        Made::Value(Err(crate::compute::Lost::new(sure, why, place))).into()
    }
}

impl Program {
    /// These rows of `p`, as the system divides the axis.
    fn divided(&self, p: &Piece, u: &Uneven, rank: usize) -> Vec<Piece> {
        let Some(axis) = u.axis(p) else { return vec![] };
        self.numbers(axis, &u.span, rank).into_iter().filter(|(d, _)| d.inner == u.span.len).map(|(d, k)| {
            let mut piece = p.clone();
            piece.dims[u.dim] = Digit::all(axis, d.inner);
            piece.fixed = merged_fixed(piece.fixed.into_iter().chain([(d, k)]));
            piece
        }).collect()
    }
}
