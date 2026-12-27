//! What a tensor is after a write to a view of it.
//!
//! ```text
//! k = torch.empty(2, 8)
//! k[:, :3] = a              3 of 8 columns
//! k[:, 3:] = b              torch.cat([a, b], 1)
//! x[1] = c                  torch.cat([x[:1], c[None], x[2:]])
//! ```

use crate::log::views::View;
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::size;
use crate::seen::apply::{apply, cat, cut, Known, UNWRITTEN};
use crate::seen::State;
use crate::seen::value::Values;

/// What these views of `x` are.
pub(super) fn through(values: &mut Values, x: &Piece, views: &[View]) -> Known {
    let mut now = Ok(x.clone());
    for v in views {
        let outs: Vec<&Tensor> = v.outs.iter().map(|o| &**o).collect();
        now = apply(values, &v.call, &outs, &|_| now.clone()).swap_remove(v.which);
    }
    now
}

/// What `first` is once the last of the `views` of it is `new`. `None` if that is not known.
pub(super) fn put_back(values: &mut Values, first: &Tensor, old: Option<&State>, views: &[View], new: &Piece) -> Option<State> {
    match (views, old?) {
        (_, State::Is(p)) => into(values, &first.dtype, &first.shape, Some(p), views, new).map(State::Is),
        // all of it is written
        (_, State::Unknown(_) | State::Filling { .. }) if views.iter().all(|v| range(v).is_none()) => into(values, &first.dtype, &first.shape, None, views, new).map(State::Is),
        ([v], State::Unknown(e)) if e == UNWRITTEN => fill(values, first, vec![], range(v)?, new),
        ([v], State::Filling { dim, parts }) => fill(values, first, parts.clone(), range(v).filter(|r| r.dim == *dim)?, new),
        _ => None,
    }
}

/// The cells `start .. start + n` along `dim`, or with `gone` the only one, without a dimension for it.
struct Range {
    dim: usize,
    start: usize,
    n: usize,
    gone: bool,
}

fn range(v: &View) -> Option<Range> {
    let op = v.call.plain();
    if !matches!(op, "slice" | "select" | "split" | "split_with_sizes" | "unbind") {
        return None;
    }
    let outs: Vec<&Tensor> = v.outs.iter().map(|o| &**o).collect();
    let all = v.call.ranges(op, &outs).ok()?;
    let (start, n) = all.each[v.which];
    Some(Range { dim: all.dim, start, n, gone: matches!(op, "select" | "unbind") })
}

/// `x`, of this shape, where the last of the `views` of it is now `new`.
fn into(values: &mut Values, dtype: &str, shape: &[usize], x: Option<&Piece>, views: &[View], new: &Piece) -> Option<Piece> {
    let Some((v, rest)) = views.split_first() else { return Some(new.clone()) };
    let out = &v.outs[v.which];
    let inner = |values: &mut Values| {
        let own = x.map(|x| through(values, x, std::slice::from_ref(v))).and_then(Result::ok);
        into(values, dtype, &out.shape, own.as_ref(), rest, new)
    };
    if let Some(Range { dim, start, n, gone }) = range(v) {
        let mut middle = inner(values)?;
        if gone {
            middle.dims.insert(dim, vec![]);
        }
        let end = start + n;
        let before = if start > 0 { Some(cut(values, x?, dim, 0, start)?) } else { None };
        let after = if end < shape[dim] { Some(cut(values, x?, dim, end, shape[dim] - end)?) } else { None };
        let parts: Vec<Piece> = before.into_iter().chain([middle]).chain(after).collect();
        return cat(values, dtype, &parts, dim);
    }
    let mut now = inner(values)?;
    let dim = |a: &str| Some(v.call.arg(a).whole()?.rem_euclid(shape.len().max(1) as i64) as usize);
    match v.call.plain() {
        "detach" | "alias" => {}
        "t" => now.dims.reverse(),
        "transpose" => now.dims.swap(dim("dim0")?, dim("dim1")?),
        "view" | "_unsafe_view" | "_reshape_alias" | "unsqueeze" | "squeeze" => now = now.viewed(shape)?,
        _ => return None,
    }
    Some(now)
}

/// One more part of memory that was empty.
fn fill(values: &mut Values, first: &Tensor, mut parts: Vec<(usize, Piece)>, r: Range, new: &Piece) -> Option<State> {
    let mut new = new.clone();
    if r.gone {
        new.dims.insert(r.dim, vec![]);
    }
    let end = |(start, p): &(usize, Piece)| start + size(&p.dims[r.dim]);
    if parts.iter().any(|x| x.0 < r.start + r.n && r.start < end(x)) {
        return None;
    }
    parts.push((r.start, new));
    parts.sort_by_key(|x| x.0);
    if parts.iter().map(|x| end(x) - x.0).sum::<usize>() < first.shape[r.dim] {
        return Some(State::Filling { dim: r.dim, parts });
    }
    let all: Vec<Piece> = parts.into_iter().map(|x| x.1).collect();
    cat(values, &first.dtype, &all, r.dim).map(State::Is)
}

#[cfg(test)]
mod tests {
    use test_case::test_case;
    use crate::seen::tests::{both, cells, nobody, run};

    const TWO: &str = "aten::slice(self=%0, dim=1, start=0, end=2, step=1) -> %2:float32[2,2]&0 @ f.py:1\naten::slice(self=%0, dim=1, start=2, end=4, step=1) -> %3:float32[2,2]&0 @ f.py:1
aten::empty(size=[2, 4]) -> %9:float32[2,4]&9 @ f.py:2\n";

    fn copy(id: usize, from: usize, src: usize) -> String {
        format!("aten::slice(self=%9, dim=1, start={from}, end={from}+2, step=1) -> %{id}:float32[2,2]&9 @ f.py:3\naten::copy_(self=!%{id}, src=%{src}, non_blocking=false) -> %{id} @ f.py:3\n").replace("0+2", "2").replace("2+2", "4").replace("1+2", "3")
    }

    /// `k = torch.empty(2, 4)`, of which the columns are written two by two with those of `x`.
    #[test_case(&[(0, 2), (2, 3)] => ["0/4 0/4", "2/4 0/4", "one value"]; "both halves")]
    #[test_case(&[(2, 3), (0, 2)] => ["0/4 0/4", "2/4 0/4", "one value"]; "the last one first")]
    #[test_case(&[(0, 3), (2, 2)] => ["0/4 0/4", "2/4 0/4", "one value"]; "the halves changed")]
    #[test_case(&[(0, 2)] => ["not all of it was written yet", "not all of it was written yet", "two values"]; "one half")]
    #[test_case(&[(0, 2), (1, 3)] => ["memory that was written through another tensor", "memory that was written through another tensor", "two values"]; "over each other")]
    fn empty_memory(writes: &[(usize, usize)]) -> Vec<String> {
        cells(&(TWO.to_string() + &writes.iter().enumerate().map(|(k, (from, src))| copy(10 + k, *from, *src)).collect::<String>()))
    }

    /// Whether `%9` has the cells of `%{of}` in the end, whatever they are called.
    fn is_same(lines: &str, of: usize) -> bool {
        let last = |id: usize| {
            let log = format!(r#"input x %0:float32[2,4]&0 at [FROM,0]
input y %1:float32[4,4]&1 at [0,0]
{lines}result %{id} @ f.py:9
finished
"#);
            run(both(&log), &nobody).steps[1].last().unwrap().makes[0].cells.clone().unwrap()
        };
        last(9) == last(of)
    }

    #[test_case(&[(0, 2), (2, 3)] => true; "in order")]
    #[test_case(&[(2, 3), (0, 2)] => true; "the last one first")]
    #[test_case(&[(0, 3), (2, 2)] => false; "the halves changed")]
    #[test_case(&[(2, 2), (0, 3)] => false; "the halves changed, the last one first")]
    fn filled_with_x(writes: &[(usize, usize)]) -> bool {
        is_same(&(TWO.to_string() + &writes.iter().enumerate().map(|(k, (from, src))| copy(10 + k, *from, *src)).collect::<String>()), 0)
    }

    /// `y.t()[:] = z` makes `y` what `z.t()` is.
    #[test_case(4 => true; "its rows are the columns")]
    #[test_case(3 => false; "its rows are not the rows")]
    fn written_through_t(of: usize) -> bool {
        is_same(r#"aten::silu(self=%1) -> %3:float32[4,4]&3 @ f.py:1
aten::t(self=%3) -> %4:float32[4,4]&3 @ f.py:1
aten::t(self=%1) -> %2:float32[4,4]&1 @ f.py:1
aten::copy_(self=!%2, src=%3, non_blocking=false) -> %2 @ f.py:2
aten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3
"#, of)
    }

    /// What `y`, which each rank has whole, or a view of it is after a write to another view of it.
    #[test_case("aten::slice(self=%1, dim=0, start=0, end=2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::silu_(self=!%2) -> %2 @ f.py:2\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => ["0/4 0/4", "0/4 0/4", "one value"]; "some rows")]
    #[test_case("aten::slice(self=%1, dim=0, start=FROM, end=FROM+2, step=1) -> %2:float32[2,4]&1 @ f.py:1\naten::silu_(self=!%2) -> %2 @ f.py:2\naten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => ["0/4 0/4", "0/4 0/4", "two values"]; "other rows on each rank")]
    #[test_case("aten::select(self=%1, dim=0, index=1) -> %2:float32[4]&1 @ f.py:1\naten::slice(self=%2, dim=0, start=1, end=3, step=1) -> %3:float32[2]&1 @ f.py:1\naten::neg_(self=!%3) -> %3 @ f.py:2\naten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => ["0/4 0/4", "0/4 0/4", "one value"]; "some cells of a row")]
    #[test_case("aten::view(self=%1, size=[16]) -> %2:float32[16]&1 @ f.py:1\naten::silu_(self=!%2) -> %2 @ f.py:2\naten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => ["0/4 0/4", "0/4 0/4", "one value"]; "in another shape")]
    #[test_case("aten::slice(self=%1, dim=0, start=0, end=4, step=2) -> %2:float32[2,4]&1 @ f.py:1\naten::silu_(self=!%2) -> %2 @ f.py:2\naten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => with |c: Vec<String>| assert_eq!(c[2], "two values", "{c:?}"); "every second row")]
    #[test_case("aten::t(self=%1) -> %2:float32[4,4]&1 @ f.py:1\naten::silu(self=%1) -> %3:float32[4,4]&3 @ f.py:1\naten::copy_(self=!%2, src=%3, non_blocking=false) -> %2 @ f.py:2\naten::t(self=%1) -> %9:float32[4,4]&1 @ f.py:3\n" => ["0/4 0/4", "0/4 0/4", "one value"]; "columns as rows")]
    fn a_view(lines: &str) -> Vec<String> {
        cells(lines)
    }

    /// Rows are changed and changed back, so that the first tensor is what it was: a write goes to the cells that the view has.
    #[test]
    fn a_write_goes_to_its_own_cells() {
        let s = |from: usize| {
            let log = format!(r#"input y %1:float32[4,4]&1 at [0,0]
aten::slice(self=%1, dim=0, start=0, end=2, step=1) -> %2:float32[2,4]&2 @ f.py:1
aten::slice(self=%1, dim=0, start={from}, end={}, step=1) -> %3:float32[2,4]&1 @ f.py:1
aten::copy_(self=!%3, src=%2, non_blocking=false) -> %3 @ f.py:2
aten::alias(self=%1) -> %9:float32[4,4]&1 @ f.py:3
finished
"#, from + 2);
            run(both(&log), &nobody)
        };
        let same = |from: usize| { let s = s(from); s.steps[0][0].makes[0].cells == s.steps[0].last().unwrap().makes[0].cells };
        assert_eq!([same(0), same(2)], [true, false]);
    }
}
