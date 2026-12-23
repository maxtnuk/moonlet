//! Collectives and results with pieces that are no equal part of an axis, see [`crate::compute::uneven`].

use crate::compute::{Lost, Made, Step};
use crate::compute::uneven::{Span, Uneven};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged_fixed};
use crate::run::{Run, State};
use crate::system::{Exchange, Moves, Program};
use moonlet::Type;

/// What the ranks give, as rows and as the pieces that the system gives them.
type Rows = (Vec<Uneven>, Vec<Vec<Piece>>);

impl<'a> Run<'a> {
    /// `all_gather` of rows that are padded to the same number. `false` if it is not known which pieces these are.
    pub(super) fn gather_rows(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let uneven = calls.iter().find_map(|(r, k)| if let Some(Step::Uneven(u)) = &self.ranks[*r].started[*k].step { Some((**u).clone()) } else { None });
        let rows = match uneven {
            Some(first) => self.rows_given(calls, &first),
            None => self.even_rows(calls),
        };
        let Some((all, given)) = rows else { return false };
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

    /// The first ranks of a padded axis can have pieces that are equal parts of it without the padding. Of 3 rows on two nodes with two chips, the
    /// first node has the rows 0 and 1, which are two thirds, and two quarters in the system. It is this only if the system has such an exchange.
    fn even_rows(&self, calls: &[(usize, usize)]) -> Option<Rows> {
        let (r, k) = calls[0];
        let own = &self.ranks[r].started[k];
        let why = Lost::new(false, "some rows", &own.call.place);
        let own = own.given.as_ref().ok()?;
        let firsts = self.program.uneven.iter().flat_map(|(d, size)| own.iter().flat_map(|p| (0..p.dims.len()).filter_map(|dim| Uneven::of(p, dim, &d.axis, *size, &why))));
        firsts.filter_map(|first| self.rows_given(calls, &first)).find(|(_, given)| {
            let system = |x: &Exchange| x.moves == Moves::Gather && calls.iter().zip(given).all(|((r, _), g)| g.iter().any(|p| p.of == x.of && p.fixed == x.pieces[*r]));
            self.program.exchanges.iter().any(system)
        })
    }

    /// What each rank gives. `first`: what one of them has.
    fn rows_given(&self, calls: &[(usize, usize)], first: &Uneven) -> Option<Rows> {
        let steps: Vec<(&Tensor, Option<Uneven>)> = calls.iter().map(|(r, k)| {
            let t = &**self.ranks[*r].started[*k].sent.as_ref()?;
            Some((t, if let Some(Step::Uneven(u)) = &self.ranks[*r].started[*k].step { Some((**u).clone()) } else { None }))
        }).collect::<Option<_>>()?;
        let mut all = vec![];
        for ((t, u), (r, k)) in steps.iter().zip(calls) {
            let u = match u {
                Some(u) => u.clone(),
                None => first.even(self.ranks[*r].started[*k].given.as_ref().ok()?, &first.why)?,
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
        let why = Lost::new(false, "", "");
        one && match self.ranks[r].step(t) {
            Some(Step::Uneven(u)) => fits(&u),
            Some(_) => false,
            None => known.iter().any(|p| (0..p.dims.len()).filter_map(|d| Uneven::of(p, d, name, size, &why)).any(|u| fits(&u))),
        }
    }
}

impl State {
    fn lost(sure: bool, why: &str, place: &str) -> State {
        Made::Value(Err(Lost::new(sure, why, place))).into()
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

#[cfg(test)]
mod tests {
    use crate::{Answer, follow};
    use test_case::test_case;

    /// Two nodes with two chips divide the rows of `x`. The system gathers `silu(x)` in each node, and then between the nodes. `rows`: the first
    /// row that each rank takes; `cat`: how it joins the two pieces that it gets each time, which are `%6`, `%7` and then `%9`, `%10`.
    fn levels(rows: usize, columns: usize, of: [usize; 4], groups: [[usize; 4]; 2], cat: [&str; 2]) -> String {
        let one = rows.div_ceil(4);
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:{rows}, h:{columns}}} f32 ^\n  \
            chip:pd1: pad x axis=t {rows}→{all} → x.s : {{t:{rows}▹{all}/(node·chip), h:{columns}}} f32  after(chip:ld1)\n  chip:e1: silu x.s[t/(node·chip), h] → a : {{t:{rows}▹{all}/(node·chip), h:{columns}}} f32  after(chip:pd1)\n  \
            nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → b : {{t:{rows}▹{all}/node, h:{columns}}} f32 ^chip  after(chip:e1)\n  ib:ag2: all_gather b group=node axis=t order=[0 1] → c : {{t:{rows}▹{all}, h:{columns}}} f32 ^  after(nvswitch:ag1)\n  \
            chip:tr1: trim c axis=t → y : {{t:{rows}, h:{columns}}} f32 ^  after(ib:ag2)\n  return y\n", all = 4 * one);
        let log = |r: usize| {
            let (from, to) = (of[r].min(rows), (of[r] + one).min(rows));
            let n = to - from;
            let gather = |work: usize, all: [usize; 4], rows: usize, a: usize, sent: usize| {
                let ranks: Vec<usize> = (0..4).filter(|k| all[*k] == all[r]).collect();
                format!("begin {work} c10d::allgather_(output_tensors=[[%{a}:float32[{rows},{columns}]&{a}, %{b}:float32[{rows},{columns}]&{b}]], input_tensors=[%{sent}]) group {} [{},{}] @ f.py:4\nwaited {work}\n", 10 * work + all[r], ranks[0], ranks[1], b = a + 1)
            };
            let text = format!("moonlet log 1\nrank {r} of 4\ninput x %0:float32[{rows},{columns}]&0 at [0,0]\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %3:float32[{n},{columns}]&0 @ f.py:1\n\
                aten::constant_pad_nd(self=%3, pad=[0, 0, 0, {}], value=0.0) -> %4:float32[{one},{columns}]&4 @ f.py:2\naten::silu(self=%4) -> %5:float32[{one},{columns}]&5 @ f.py:3\n{}aten::cat(tensors=[{}], dim=0) -> %8:float32[{},{columns}]&8 @ f.py:4\n{}\
                aten::cat(tensors=[{}], dim=0) -> %11:float32[{},{columns}]&11 @ f.py:4\naten::slice(self=%11, dim=0, start=0, end={rows}, step=1) -> %12:float32[{rows},{columns}]&11 @ f.py:5\nresult %12 @ f.py:6\nfinished\n",
                of[r], of[r] + one, one - n, gather(0, groups[0], one, 6, 5), cat[0], 2 * one, gather(1, groups[1], 2 * one, 9, 8), cat[1], 4 * one);
            (format!("{r}"), text)
        };
        match follow(&moonlet::System::parse("s", &system).unwrap(), &[log(0), log(1), log(2), log(3)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }.into()
    }

    const NODES: [[usize; 4]; 2] = [[0, 0, 1, 1], [0, 1, 0, 1]];
    const CAT: [&str; 2] = ["%6, %7", "%9, %10"];

    /// Of 3 rows on 4 chips, the first two are equal parts of the axis, and so are the pieces of the first node of 6 rows and of 9.
    #[test_case(3; "a single row each")]
    #[test_case(5; "one row on the third chip")]
    #[test_case(6; "nothing on the last chip")]
    #[test_case(7; "a row less")]
    #[test_case(9; "nothing on the last chip of 9 rows")]
    fn two_levels(rows: usize) {
        let one = rows.div_ceil(4);
        let own = [0, one, 2 * one, 3 * one];
        assert_eq!(levels(rows, 4, own, NODES, CAT), "matches");
        assert_eq!(levels(rows, 4_000_000, own, NODES, CAT), "matches", "too large to compute");
    }

    /// A value that is renamed is the same to a run. Of 4 rows on three ranks, two have a half each and the last one has nothing.
    #[test_case(4, 3; "a rank without rows")]
    #[test_case(5, 2; "3 and 2")]
    #[test_case(5, 3; "a single row at the end")]
    fn rows_with_another_name(rows: usize, ranks: usize) {
        let one = rows.div_ceil(ranks);
        let list = |by: &str| (0..ranks).map(|r| r.to_string()).collect::<Vec<_>>().join(by);
        let system = format!("topology\n  level chip device\n  level node = chip × {ranks}  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:{rows}, h:4}} f32 ^\n  chip:pd1: pad x axis=t {rows}→{all} → x.s : {{t:{rows}▹{all}/chip, h:4}} f32  after(chip:ld1)\n  chip:e1: silu x.s[t/chip, h] → a : {{t:{rows}▹{all}/chip, h:4}} f32  after(chip:pd1)\n  \
            chip:e2: rename a[t/chip, h] t→u → b : {{u:{rows}▹{all}/chip, h:4}} f32  after(chip:e1)\n  nvswitch:ag1: all_gather b group=chip axis=u order=[{}] → c : {{u:{rows}▹{all}, h:4}} f32 ^  after(chip:e2)\n  chip:tr1: trim c axis=u → y : {{u:{rows}, h:4}} f32 ^  after(nvswitch:ag1)\n  return y\n", list(" "), all = one * ranks);
        let log = |r: usize| {
            let (a, b) = ((r * one).min(rows), ((r + 1) * one).min(rows));
            let parts = |typed: bool| (0..ranks).map(|k| if typed { format!("%{0}:float32[{one},4]&{0}", 10 + k) } else { format!("%{}", 10 + k) }).collect::<Vec<_>>().join(", ");
            (format!("{r}"), format!("moonlet log 1\nrank {r} of {ranks}\ninput x %0:float32[{rows},4]&0 at [0,0]\naten::slice(self=%0, dim=0, start={a}, end={b}, step=1) -> %1:float32[{n},4]&0 @ f.py:1\naten::silu(self=%1) -> %2:float32[{n},4]&2 @ f.py:1\n\
                aten::constant_pad_nd(self=%2, pad=[0, 0, 0, {}], value=0.0) -> %3:float32[{one},4]&3 @ f.py:1\nbegin 0 c10d::allgather_(output_tensors=[[{}]], input_tensors=[%3]) group 0 [{}] @ f.py:2\nwaited 0\n\
                aten::cat(tensors=[{}], dim=0) -> %4:float32[{},4]&4 @ f.py:3\naten::slice(self=%4, dim=0, start=0, end={rows}, step=1) -> %5:float32[{rows},4]&4 @ f.py:3\nresult %5 @ f.py:4\nfinished\n", one - (b - a), parts(true), list(","), parts(false), one * ranks, n = b - a))
        };
        let answer = follow(&moonlet::System::parse("s", &system).unwrap(), &(0..ranks).map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap();
        assert!(matches!(answer, Answer::Matches(_)), "{answer:?}");
    }

    /// What is wrong is never the system, also if nothing can be computed.
    #[test_case([0, 1, 2, 3], NODES, ["%7, %6", "%9, %10"]; "the chips the other way round")]
    #[test_case([0, 1, 2, 3], NODES, ["%6, %7", "%10, %9"]; "the nodes the other way round")]
    #[test_case([1, 0, 2, 3], NODES, CAT; "other rows on the first chips")]
    #[test_case([0, 0, 2, 3], NODES, CAT; "the same row twice")]
    #[test_case([0, 2, 1, 3], NODES, CAT; "rows of another node")]
    #[test_case([0, 1, 2, 3], [NODES[1], NODES[0]], CAT; "the nodes first")]
    fn two_levels_with_a_mistake(of: [usize; 4], groups: [[usize; 4]; 2], cat: [&str; 2]) {
        assert_eq!(levels(3, 4, of, groups, cat), "different");
        assert!(["different", "unclear"].contains(&&*levels(3, 4_000_000, of, groups, cat)));
    }
}
