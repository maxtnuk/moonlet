//! Collectives and results with pieces that are no equal part of an axis, see [`crate::compute::uneven`].

use crate::compute::{Lost, Made, Step};
use crate::compute::uneven::{Span, Uneven};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged_fixed};
use crate::replay::Node;
use crate::run::{Run, State};
use crate::system::{Exchange, Moves, Program};
use moonlet::Type;

/// What the ranks give, as rows and as the pieces that the system gives them.
type Rows = (Vec<Uneven>, Vec<Vec<Piece>>);

/// What the ranks give if all of them have the same rows, and different parts of something else: of the heads, or of a sum.
pub(super) struct Alike {
    rows: Uneven,
    /// With all rows.
    pub(super) wholes: Vec<Vec<Piece>>,
    /// As the system divides the rows.
    pub(super) pieces: Vec<Vec<Piece>>,
}

impl Run<'_> {
    /// How the rows of an input can be computed.
    pub(super) fn rows_known(&mut self, u: &Uneven) -> Option<usize> {
        let whole = u.whole.as_ref().ok()?.first()?.clone();
        let of = self.node(Node::Known(whole));
        Some(self.node(Node::Rows { of, dim: u.dim, span: u.span }))
    }
}

impl Alike {
    /// These rows of a value that is known with all rows.
    pub(super) fn of(&self, whole: Vec<Piece>) -> State {
        Uneven { whole: Ok(whole), ..self.rows.clone() }.plain().into()
    }

    /// The shape of what is gathered along the first dimension, with all rows. `None` if the rows are there.
    pub(super) fn whole_shape(&self, shape: &[usize]) -> Option<Vec<usize>> {
        let mut shape = shape.to_vec();
        let n = shape.get_mut(self.rows.dim).filter(|n| **n == self.rows.span.len)?;
        *n = self.rows.span.size;
        Some(shape)
    }
}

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

    /// What the ranks give, if these are the same rows of an axis that the system pads: 2 of 5 tokens on each chip of a node. The run can have them with the
    /// padding or without. `None` if the rows are not known, or not those of the system.
    pub(super) fn rows_alike(&self, calls: &[(usize, usize)], moves: Moves) -> Option<Alike> {
        let started = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let uneven = calls.iter().find_map(|c| if let Some(Step::Uneven(u)) = &started(c).step { Some((**u).clone()) } else { None });
        let alike = |first: &Uneven| {
            let all: Vec<Uneven> = calls.iter().map(|c| match &started(c).step {
                Some(Step::Uneven(u)) => Some((**u).clone()),
                _ => first.even(started(c).given.as_ref().ok()?, &first.why),
            }).collect::<Option<_>>()?;
            if all.iter().any(|u| u.dim != first.dim || !u.span.same_rows(&first.span)) {
                return None;
            }
            let wholes: Vec<Vec<Piece>> = all.iter().map(|u| u.whole.clone().ok()).collect::<Option<_>>()?;
            let pieces: Vec<Vec<Piece>> = wholes.iter().zip(calls).map(|(w, (r, _))| w.iter().flat_map(|p| self.program.divided(p, first, *r)).collect()).collect();
            let rows = Uneven { span: Span::new(first.span.start, first.span.len, first.span.size, all.iter().all(|u| u.span.zero)), ..first.clone() };
            pieces.iter().all(|p| !p.is_empty()).then_some(Alike { rows, wholes, pieces })
        };
        if let Some(first) = uneven {
            return alike(&first);
        }
        let own = started(&calls[0]).given.as_ref().ok()?;
        self.padded_rows(own, &started(&calls[0]).call.place).find_map(|first| alike(&first).filter(|a| self.exchanged(calls, moves, &a.pieces)))
    }

    /// Whether the system has an exchange of these pieces.
    fn exchanged(&self, calls: &[(usize, usize)], moves: Moves, given: &[Vec<Piece>]) -> bool {
        let system = |x: &Exchange| x.moves == moves && calls.iter().zip(given).all(|((r, _), g)| g.iter().any(|p| p.of == x.of && p.fixed == x.pieces[*r]));
        self.program.exchanges.iter().any(system)
    }

    /// Even pieces as rows of each axis that the system pads.
    fn padded_rows(&self, own: &[Piece], place: &str) -> impl Iterator<Item = Uneven> {
        let why = Lost::new(false, "some rows", place);
        self.program.uneven.iter().flat_map(move |(d, size)| {
            let why = why.clone();
            own.iter().flat_map(move |p| (0..p.dims.len()).filter_map(|dim| Uneven::of(p, dim, &d.axis, *size, &why)).collect::<Vec<_>>())
        })
    }

    /// The first ranks of a padded axis can have pieces that are equal parts of it without the padding. Of 3 rows on two nodes with two chips, the
    /// first node has the rows 0 and 1, which are two thirds, and two quarters in the system. It is this only if the system has such an exchange.
    fn even_rows(&self, calls: &[(usize, usize)]) -> Option<Rows> {
        let (r, k) = calls[0];
        let own = &self.ranks[r].started[k];
        let firsts = self.padded_rows(own.given.as_ref().ok()?, &own.call.place);
        firsts.filter_map(|first| self.rows_given(calls, &first)).find(|(_, given)| self.exchanged(calls, Moves::Gather, given))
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
    /// These rows of `p` as the system divides the axis, with its padding.
    fn divided(&self, p: &Piece, u: &Uneven, rank: usize) -> Vec<Piece> {
        let Some(axis) = u.axis(p) else { return vec![] };
        self.numbers(axis, &u.span, rank).into_iter().map(|(d, k)| {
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
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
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

    /// Two nodes divide the 5 rows of `a`, and their chips its columns. The chips gather `silu(a)` or add up `a @ w`, and then the nodes gather the rows.
    /// `how`: a `sum`, or a gather into a `list` or `one` tensor; `of`: the first row and column that each rank takes; `pad`: whether the run pads the
    /// rows before the chips communicate.
    fn in_each_node(how: &str, pad: bool, of: [[usize; 2]; 4], groups: [[usize; 4]; 2], h: usize) -> &'static str {
        let reduce = how == "sum";
        let (made, out) = if reduce {
            (format!("chip:ld2: load w ← ext → w : {{k:4/chip, h:{h}}} f32\n  chip:m1: matmul a.s[t/node, k/chip], w[k/chip, h] contract=k → b.p : {{t:5▹6/node, h:{h}}} f32 +chip  after(chip:pd1, chip:ld2)\n  nvswitch:ar1: all_reduce b.p group=chip op=sum order=[0 1] → b : {{t:5▹6/node, h:{h}}} f32 ^chip  after(chip:m1)"), format!("h:{h}"))
        } else {
            (format!("chip:e1: silu a.s[t/node, k/chip, h] → c : {{t:5▹6/node, k:4/chip, h:{h}}} f32  after(chip:pd1)\n  nvswitch:ag1: all_gather c group=chip axis=k order=[0 1] → b : {{t:5▹6/node, k:4, h:{h}}} f32 ^chip  after(chip:e1)"), format!("k:4, h:{h}"))
        };
        let (a, last) = if reduce { ("t:5, k:4".to_string(), "nvswitch:ar1") } else { (format!("t:5, k:4, h:{h}"), "nvswitch:ag1") };
        let cut = a.replace("t:5", "t:5▹6/node").replace("k:4", "k:4/chip");
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load a ← ext → a : {{{}}} f32 ^node\n  chip:pd1: pad a axis=t 5→6 → a.s : {{{cut}}} f32  after(chip:ld1)\n  {made}\n  \
            ib:ag2: all_gather b group=node axis=t order=[0 1] → d : {{t:5▹6, {out}}} f32 ^  after({last})\n  chip:tr1: trim d axis=t → y : {{t:5, {out}}} f32 ^  after(ib:ag2)\n  return y\n", a.replace("k:4", "k:4/chip"));
        let log = |r: usize| {
            let [row, column] = of[r];
            let n = 3.min(5 - row);
            let kept = if pad { 3 } else { n };
            let ranks = |all: [usize; 4]| (0..4).filter(|k| all[*k] == all[r]).map(|k| k.to_string()).collect::<Vec<_>>().join(",");
            let (own, rest) = if reduce { (String::new(), format!(",{h}")) } else { (format!(",{h}"), format!(",4,{h}")) };
            let zeros = |at: usize, dims: usize, from: &str, to: &str| format!("aten::constant_pad_nd(self={from}, pad=[{}0, {}], value=0.0) -> {to} @ f.py:{at}\n", "0, 0, ".repeat(dims - 1), 3 - n);
            let mut text = format!("moonlet log 1\nrank {r} of 4\ninput a %0:float32[5,2{own}]&0 at [0,{column}{}]\n", if reduce { "" } else { ",0" });
            if reduce {
                text += &format!("input w %1:float32[2,{h}]&1 at [{column},0]\n");
            }
            text += &format!("aten::slice(self=%0, dim=0, start={row}, end={}, step=1) -> %2:float32[{n},2{own}]&0 @ f.py:1\n", row + n);
            text += &if pad { zeros(2, if reduce { 2 } else { 3 }, "%2", &format!("%3:float32[3,2{own}]&3")) } else { format!("aten::mul(self=%2, other=1) -> %3:float32[{n},2{own}]&3 @ f.py:2\n") };
            text += &if reduce {
                format!("aten::mm(self=%3, mat2=%1) -> %8:float32[{kept},{h}]&8 @ f.py:3\nbegin 0 c10d::allreduce_(tensors=[%8]) group {} [{}] reduce sum @ f.py:4\nwaited 0\n", groups[0][r], ranks(groups[0]))
            } else if how == "one" {
                format!("aten::silu(self=%3) -> %5:float32[{kept},2,{h}]&5 @ f.py:3\naten::transpose(self=%5, dim0=0, dim1=1) -> %6:float32[2,{kept},{h}]&5 @ f.py:3\nbegin 0 c10d::_allgather_base_(output_tensor=%7:float32[4,{kept},{h}]&7, input_tensor=%6) group {} [{}] @ f.py:4\nwaited 0\naten::transpose(self=%7, dim0=0, dim1=1) -> %8:float32[{kept},4,{h}]&7 @ f.py:5\n", groups[0][r], ranks(groups[0]))
            } else {
                format!("aten::silu(self=%3) -> %5:float32[{kept},2,{h}]&5 @ f.py:3\nbegin 0 c10d::allgather_(output_tensors=[[%6:float32[{kept},2,{h}]&6, %7:float32[{kept},2,{h}]&7]], input_tensors=[%5]) group {} [{}] @ f.py:4\nwaited 0\naten::cat(tensors=[%6, %7], dim=1) -> %8:float32[{kept},4,{h}]&8 @ f.py:5\n", groups[0][r], ranks(groups[0]))
            };
            let sent = if pad { "%8" } else { "%9" };
            if !pad {
                text += &zeros(6, if reduce { 2 } else { 3 }, "%8", &format!("%9:float32[3{rest}]&9"));
            }
            text += &format!("begin 1 c10d::allgather_(output_tensors=[[%10:float32[3{rest}]&10, %11:float32[3{rest}]&11]], input_tensors=[{sent}]) group {} [{}] @ f.py:7\nwaited 1\naten::cat(tensors=[%10, %11], dim=0) -> %12:float32[6{rest}]&12 @ f.py:8\n\
                aten::slice(self=%12, dim=0, start=0, end=5, step=1) -> %13:float32[5{rest}]&12 @ f.py:8\nresult %13 @ f.py:9\nfinished\n", 10 + groups[1][r], ranks(groups[1]));
            (format!("{r}"), text)
        };
        match follow(&moonlet::System::parse("s", &system).unwrap(), &[log(0), log(1), log(2), log(3)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    const OWN: [[usize; 2]; 4] = [[0, 0], [0, 2], [3, 0], [3, 2]];

    /// The second node has 2 rows, and 3 with the padding.
    #[test_case("sum"; "a sum")]
    #[test_case("list"; "a gather into a list")]
    #[test_case("one"; "a gather into one tensor")]
    fn the_same_rows_on_the_chips(how: &str) {
        for pad in [true, false] {
            assert_eq!(in_each_node(how, pad, OWN, NODES, 2), "matches", "{pad}");
            assert_eq!(in_each_node(how, pad, OWN, NODES, 4_000_000), "matches", "too large to compute, {pad}");
        }
    }

    #[test_case([[0, 0], [1, 2], [3, 0], [3, 2]], NODES; "other rows on one chip")]
    #[test_case([[1, 0], [1, 2], [3, 0], [3, 2]], NODES; "other rows on the first node")]
    #[test_case([[0, 0], [0, 2], [2, 0], [2, 2]], NODES; "three rows on both")]
    #[test_case([[3, 0], [3, 2], [0, 0], [0, 2]], NODES; "the nodes the other way round")]
    #[test_case(OWN, [NODES[1], NODES[0]]; "the nodes first")]
    fn other_rows_on_the_chips(of: [[usize; 2]; 4], groups: [[usize; 4]; 2]) {
        for (how, pad) in ["sum", "list", "one"].into_iter().flat_map(|how| [(how, true), (how, false)]) {
            assert_eq!(in_each_node(how, pad, of, groups, 2), "different", "{how} {pad}");
            assert!(["different", "unclear"].contains(&in_each_node(how, pad, of, groups, 4_000_000)), "{how} {pad}");
        }
    }

    /// The chips add up `a @ w`, and then the nodes add up the rows. `values`: what each rank pads its rows with, if it does; `sum`: the line that adds them up.
    fn added_up(values: [&str; 4], sum: &str) -> Answer {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load a ← ext → a : {t:5, k:4/chip} f32 ^node\n  chip:ld2: load w ← ext → w : {k:4/chip, h:4000000} f32\n  \
            chip:pd1: pad a axis=t 5→6 → a.s : {t:5▹6/node, k:4/chip} f32  after(chip:ld1)\n  chip:m1: matmul a.s[t/node, k/chip], w[k/chip, h] contract=k → b.p : {t:5▹6/node, h:4000000} f32 +chip  after(chip:pd1, chip:ld2)\n  \
            nvswitch:ar1: all_reduce b.p group=chip op=sum order=[0 1] → b : {t:5▹6/node, h:4000000} f32 ^chip  after(chip:m1)\n  chip:s1: sum b[t/node, h] over=t → y.p : {h:4000000} f32 ^chip +node  after(nvswitch:ar1)\n  \
            ib:ar2: all_reduce y.p group=node op=sum order=[0 1] → y : {h:4000000} f32 ^  after(chip:s1)\n  return y\n";
        let log = |r: usize| {
            let (node, chip) = (r / 2, r % 2);
            let (kept, own) = if values[r].is_empty() { (3 - node, "mul(self=%2, other=1)".to_string()) } else { (3, format!("constant_pad_nd(self=%2, pad=[0, 0, 0, {node}], value={})", values[r])) };
            (format!("{r}"), format!("moonlet log 1\nrank {r} of 4\ninput a %0:float32[5,2]&0 at [0,{c}]\ninput w %1:float32[2,4000000]&1 at [{c},0]\naten::slice(self=%0, dim=0, start={a}, end={b}, step=1) -> %2:float32[{n},2]&0 @ f.py:1\n\
                aten::{own} -> %3:float32[{kept},2]&3 @ f.py:2\naten::mm(self=%3, mat2=%1) -> %4:float32[{kept},4000000]&4 @ f.py:3\n\
                begin 0 c10d::allreduce_(tensors=[%4]) group {node} [{p},{q}] reduce sum @ f.py:4\nwaited 0\naten::{sum} -> %5:float32[4000000]&5 @ f.py:5\nbegin 1 c10d::allreduce_(tensors=[%5]) group {g} [{chip},{o}] reduce sum @ f.py:6\nwaited 1\nresult %5 @ f.py:7\nfinished\n",
                c = 2 * chip, a = 3 * node, b = 3 + 2 * node, n = 3 - node, p = 2 * node, q = 2 * node + 1, g = 10 + chip, o = chip + 2))
        };
        follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1), log(2), log(3)], &moonlet::ops::known()).unwrap()
    }

    const SUM: &str = "sum(self=%4, dim=[0], keepdim=false, dtype=none)";

    /// What one chip pads its rows with is in the rows of both after they added them up.
    #[test_case(["0.0"; 4] => true; "zeros")]
    #[test_case([""; 4] => true; "nothing")]
    #[test_case(["0.0", "0.0", "1.0", "0.0"] => false; "the first chip has something else")]
    #[test_case(["0.0", "0.0", "0.0", "1.0"] => false; "the second chip has something else")]
    fn the_padding_of_a_sum(values: [&str; 4]) -> bool {
        matches!(added_up(values, SUM), Answer::Matches(_))
    }

    /// The first sum is known, and its padding is not taken for a value that is not sent.
    #[test]
    fn the_number_of_calls_without_the_padding() {
        let Answer::Unclear(found) = added_up([""; 4], "cosh(self=%4)") else { panic!() };
        assert!(!found.iter().any(|f| f.text.contains("all_reduce of 12000000 cells")), "{found:?}");
    }
}
