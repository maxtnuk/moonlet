//! Convolutions, and the largest cells and means of windows.
//!
//! ```text
//! aten::constant_pad_nd(x, pad=[3, 0])                          Padded, x with three cells of 0 in front
//! aten::convolution(input, weight, stride=[1], padding=[0])     for each window, which rows of x it reads: − − − 0, − − 0 1, − 0 1 2, …
//! ```
//!
//! The system has the same value if one with the same rows, axes and sums is there. A convolution that is not there can have more windows than the
//! system: `conv(x)[..., :-3]` takes those away that came with `padding=3`.

use std::collections::BTreeSet;
use crate::cells::number::elem;
use crate::compute::{Computer, Made, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Dim, cut, merged, size};
use crate::system::Program;
use crate::system::windows::{How, Seen, Slid, Source};

/// `F.pad(x, (1, 1))`: the same number in new cells before and after.
#[derive(Debug, Clone)]
pub(crate) struct Padded {
    all: Vec<Piece>,
    value: f64,
    before: Vec<usize>,
    /// The shape before the new cells were added.
    shape: Vec<usize>,
}

/// For each window, the row that each of its entries is. `None` is outside.
type Rows = Vec<Vec<Option<usize>>>;

#[derive(Debug, Clone)]
enum Of {
    /// `[channels of the result, channels of each group, …]`, the numbers that are added for each channel, and how many groups there are.
    Weights(Vec<Piece>, Option<Vec<Piece>>, usize),
    Largest,
    /// The sum times this number.
    Mean(f64),
}

#[derive(Debug, Clone)]
pub(crate) struct Slide {
    x: Vec<Piece>,
    of: Of,
    /// For each of the last dimensions, its windows.
    rows: Vec<Rows>,
}

impl Padded {
    pub(crate) fn what(&self, program: &Program) -> String {
        format!("{} with {:?} around it", program.name(&self.all[0]), self.value)
    }
}

impl Slide {
    pub(crate) fn what(&self, program: &Program) -> String {
        let what = match self.of {
            Of::Weights(..) => "a convolution",
            Of::Largest => "the largest cells",
            Of::Mean(_) => "the mean",
        };
        format!("{what} over windows of {} that were not found in the plan", program.name(&self.x[0]))
    }
}

impl Computer<'_> {
    pub(super) fn windows(&self, out: &Tensor) -> Option<Made> {
        let slide = match self.op() {
            "convolution" if *self.call.arg("transposed") == Arg::Bool(false) => self.convolution(out)?,
            "max_pool2d_with_indices" | "max_pool3d_with_indices" => self.largest_pool(out)?,
            "avg_pool2d" | "avg_pool3d" => self.mean_pool(out)?,
            "slice" | "narrow" => self.fewer(out)?,
            _ => return None,
        };
        Some(self.slid(&slide, out).map_or(Made::Step(Step::Slide(slide)), |all| Made::Value(Ok(all))))
    }

    pub(crate) fn sizes(&self, arg: &str) -> Option<Vec<usize>> {
        let Arg::List(all) = self.call.arg(arg) else { return None };
        all.iter().map(|n| usize::try_from(n.whole()?).ok()).collect()
    }

    /// PyTorch leaves the stride empty if it is the kernel.
    pub(crate) fn stride(&self, kernel: &[usize]) -> Option<Vec<usize>> {
        let stride = self.sizes("stride")?;
        Some(if stride.is_empty() { kernel.to_vec() } else { stride })
    }

    /// `F.pad`, if it is not only more rows at the end, which are [`super::uneven`].
    pub(super) fn padded(&self, out: &Tensor) -> Option<Padded> {
        if self.op() != "constant_pad_nd" {
            return None;
        }
        let (x, pad) = (self.call.arg("self").tensor().filter(|x| x.dtype == out.dtype)?, self.sizes("pad")?);
        let all = self.known(x).ok()?;
        let mut before = vec![0; x.shape.len()];
        // `pad` begins with the last dimension
        before.iter_mut().rev().zip(pad.chunks(2)).for_each(|(b, p)| *b = p[0]);
        let value = if *self.call.arg("value") == Arg::None { 0.0 } else { self.call.arg("value").number()? };
        Some(Padded { all, value, before, shape: x.shape.clone() })
    }

    /// What is read, and which row each entry of each window is. `outside`: the number that counts as if it was not there.
    fn read_by(&self, x: &Tensor, [kernel, stride, padding, dilation]: [&[usize]; 4], out: &Tensor, outside: f64) -> Option<(Vec<Piece>, Vec<Rows>)> {
        let (all, shape, before) = match (self.step)(x) {
            Some(Step::Padded(p)) if p.value == outside => (p.all, p.shape, p.before),
            Some(Step::Uneven(u)) if u.span.is_all() && if outside == 0.0 { u.span.zero } else { u.span.low } => {
                let mut shape = x.shape.clone();
                shape[u.dim] = u.span.size;
                (u.whole.ok()?, shape, vec![0; x.shape.len()])
            }
            Some(_) => return None,
            None => (self.known(x).ok()?, x.shape.clone(), vec![0; x.shape.len()]),
        };
        let first = shape.len().checked_sub(kernel.len())?;
        if x.shape[..first] != shape[..first] || out.shape.len() != shape.len() || [stride, padding, dilation].iter().any(|s| s.len() != kernel.len()) {
            return None;
        }
        let rows = (0..kernel.len()).map(|d| {
            let row = |o: usize, k: usize| (o * stride[d] + k * dilation[d]).checked_sub(padding[d] + before[first + d]).filter(|r| *r < shape[first + d]);
            (0..out.shape[first + d]).map(|o| (0..kernel[d]).map(|k| row(o, k)).collect()).collect()
        });
        Some((all, rows.collect()))
    }

    fn convolution(&self, out: &Tensor) -> Option<Slide> {
        let (x, w) = (self.call.arg("input").tensor()?, self.call.arg("weight").tensor()?);
        let [stride, padding, dilation] = ["stride", "padding", "dilation"].map(|a| self.sizes(a));
        let (x, rows) = self.read_by(x, [w.shape.get(2..)?, &stride?, &padding?, &dilation?], out, 0.0)?;
        let bias = if *self.call.arg("bias") == Arg::None { None } else { Some(self.known(self.call.arg("bias").tensor()?).ok()?) };
        let groups = usize::try_from(self.call.arg("groups").whole()?).ok()?;
        Some(Slide { x, of: Of::Weights(self.known(w).ok()?, bias, groups), rows })
    }

    fn largest_pool(&self, out: &Tensor) -> Option<Slide> {
        let (x, rows) = self.pool(&self.sizes("dilation")?, out, f64::NEG_INFINITY)?;
        Some(Slide { x, of: Of::Largest, rows })
    }

    fn mean_pool(&self, out: &Tensor) -> Option<Slide> {
        let kernel = self.sizes("kernel_size")?;
        // at the ends it can divide by the number of cells that are there
        let same = *self.call.arg("divisor_override") == Arg::None && *self.call.arg("ceil_mode") == Arg::Bool(false);
        if !same || *self.call.arg("count_include_pad") != Arg::Bool(true) && self.sizes("padding")?.iter().any(|n| *n > 0) {
            return None;
        }
        let (x, rows) = self.pool(&vec![1; kernel.len()], out, 0.0)?;
        Some(Slide { x, of: Of::Mean(1.0 / kernel.iter().product::<usize>() as f64), rows })
    }

    fn pool(&self, dilation: &[usize], out: &Tensor, outside: f64) -> Option<(Vec<Piece>, Vec<Rows>)> {
        let kernel = self.sizes("kernel_size")?;
        self.read_by(self.call.arg("self").tensor()?, [&kernel, &self.stride(&kernel)?, &self.sizes("padding")?, dilation], out, outside)
    }

    /// `conv(x)[..., :-3]`
    fn fewer(&self, out: &Tensor) -> Option<Slide> {
        let Some(Step::Slide(mut x)) = (self.step)(self.call.arg("self").tensor()?) else { return None };
        let ranges = self.ranges(self.op(), &[out]).ok()?;
        let (first, (from, n)) = (out.shape.len().checked_sub(x.rows.len())?, *ranges.each.first()?);
        let rows = x.rows.get_mut(ranges.dim.checked_sub(first)?)?;
        *rows = rows.get(from..from + n)?.to_vec();
        Some(x)
    }

    fn slid(&self, s: &Slide, out: &Tensor) -> Option<Vec<Piece>> {
        let mut found: Vec<Piece> = vec![];
        for x in &s.x {
            let made = match &s.of {
                Of::Weights(all, _, groups) => all.iter().flat_map(|w| self.products(&s.rows, x, w, *groups, out)).collect(),
                Of::Largest => self.pooled(&s.rows, x, How::Largest),
                Of::Mean(_) => self.pooled(&s.rows, x, How::Sum),
            };
            made.into_iter().for_each(|p| if p.shape() == out.shape && self.program.whole.all()[p.of].elem == elem(&out.dtype) && !found.contains(&p) { found.push(p) });
        }
        if found.is_empty() {
            return None;
        }
        let found = self.program.alike(found);
        match &s.of {
            Of::Weights(_, Some(bias), _) => {
                let dims: String = ('a'..='z').take(out.shape.len()).collect();
                Some(self.program.alike(self.pairs("add", &found, bias, [&dims, "b", &dims], out).ok()?))
            }
            Of::Mean(n) => Some(self.program.alike(self.numbered(self.chains(&found).into_iter().map(|(p, l)| (p, l.scaled(*n))).collect(), out).ok()?)),
            _ => Some(found),
        }
    }

    fn pooled(&self, rows: &[Rows], x: &Piece, how: How) -> Vec<Piece> {
        if !x.sums.is_empty() && how == How::Largest {
            return vec![];
        }
        let all = self.program.windows.iter().filter(|(_, own)| own.how == how);
        all.filter_map(|(id, own)| {
            let Read { piece, first, entries } = read(own, 0, x, rows)?;
            let over: BTreeSet<String> = entries.into_iter().flatten().collect();
            (over == own.over).then(|| Piece { of: *id, dims: piece.dims[..first + rows.len()].to_vec(), ..piece })
        }).collect()
    }

    /// `x`: `[n, channels, …]`, and `w`: `[channels of the result, channels of each group, …]`
    fn products(&self, rows: &[Rows], x: &Piece, w: &Piece, groups: usize, out: &Tensor) -> Vec<Piece> {
        let n = rows.len();
        if !x.sums.is_empty() && !w.sums.is_empty() || x.dims.len() != n + 2 || w.dims.len() != n + 2 || groups == 0 {
            return vec![];
        }
        // the groups and what each has
        let parted = |p: &Piece, dim: usize| {
            let (group, each) = cut(&p.dims[dim], size(&p.dims[dim]) / groups)?;
            let mut p = p.clone();
            p.dims.splice(dim..=dim, [merged(group), merged(each)]);
            Some(p)
        };
        let letters = |from: char| (from..='z').take(n).collect::<String>();
        let (o, k) = (letters('o'), letters('u'));
        let [a, b, both] = [format!("ngi{o}{k}"), format!("gei{k}"), format!("nge{o}")];
        let joined = |dims: &[Dim]| [vec![dims[0].clone(), merged([dims[1].clone(), dims[2].clone()].concat())], dims[3..].to_vec()].concat();
        let mut found = vec![];
        for (id, own) in self.program.windows.iter().filter(|(_, own)| own.how == How::Product) {
            for (i, j) in [(0, 1), (1, 0)] {
                let Some((x, w)) = read(own, i, x, rows).and_then(|x| Some((x, renamed(w, &own.reads[j])?))) else { continue };
                let shared: Vec<String> = own.reads[i].seen().intersection(&own.reads[j].seen()).cloned().collect();
                let (Some(x), Some(w)) = (parted(&x.piece, 1), parted(&w, 0)) else { continue };
                let made = x.combined(&w, [&a, &b, &both], &shared).into_iter().filter(|m| m.over.iter().cloned().collect::<BTreeSet<_>>() == own.over);
                found.extend(made.map(|m| m.of(*id)).map(|p| Piece { dims: joined(&p.dims), ..p }));
            }
        }
        // windows of one cell are the cells: a product as any other
        let same = |r: &Rows| r.iter().enumerate().all(|(o, r)| *r == [Some(o)]);
        if rows.iter().zip(&x.dims[2..]).all(|(r, d)| same(r) && r.len() == size(d))
            && let (Some(x), Some(mut w)) = (parted(x, 1), parted(w, 0))
        {
            w.dims.truncate(3);
            let shape = [&out.shape[..1], &[groups, out.shape[1] / groups], &out.shape[2..]].concat();
            let products = self.pairs("matmul", &[x], &[w], [&format!("ngi{o}"), "gei", &both], &Tensor { shape, ..out.clone() });
            found.extend(products.unwrap_or_default().into_iter().map(|p| Piece { dims: joined(&p.dims), ..p }));
        }
        found
    }
}

struct Read {
    /// With the axes of the windows, and then those of their entries, in place of the last dimensions.
    piece: Piece,
    /// How many dimensions there are before the windows.
    first: usize,
    /// The names of these axes. `None` for a dimension that has no windows in the system.
    entries: Vec<Option<String>>,
}

/// `x` as the value `own` reads it, if that has the same windows.
fn read(own: &Slid, which: usize, x: &Piece, rows: &[Rows]) -> Option<Read> {
    let seen = &own.reads[which];
    let first = x.dims.len().checked_sub(rows.len())?;
    let mut head = Piece { dims: x.dims[..first].to_vec(), ..x.clone() };
    let (mut entries, mut last, mut windows, mut used) = (vec![], vec![], vec![], BTreeSet::new());
    for (dim, rows) in x.dims[first..].iter().zip(rows) {
        // a dimension with one cell has no digit that says the name of its axis
        let axis = seen.axes.iter().map(|(a, _)| a).find_map(|a| {
            let whole = match &dim[..] {
                [] => !x.dims.iter().flatten().chain(x.fixed.keys()).any(|d| d.axis == *a),
                [d] => d.axis == *a && !x.fixed.keys().any(|d| d.axis == *a),
                _ => false,
            };
            let names = own.windows(a, which, rows).filter(|_| whole && !used.contains(a))?;
            // the rows are counted from the first one of the axis on
            (dim.is_empty() || dim[0].inner == 1).then(|| (a.clone(), names))
        });
        let Some((axis, [out, entry])) = axis else {
            // no windows here: `max_pool1d` has another dimension of one cell
            if !dim.is_empty() || *rows != [[Some(0)]] {
                return None;
            }
            head.dims.push(vec![]);
            last.push(vec![]);
            entries.push(None);
            continue;
        };
        used.insert(axis);
        head.dims.push(vec![]);
        windows.push((head.dims.len() - 1, Digit::all(&out, rows.len())));
        last.push(Digit::all(&entry, rows[0].len()));
        entries.push(Some(entry));
    }
    let other = seen.axes.iter().any(|(a, s)| matches!(s, Source::Rows(_)) && !used.contains(a));
    let axes: BTreeSet<String> = used.iter().filter_map(|a| seen.axes.iter().find(|x| x.0 == *a)).flat_map(|a| Seen { of: seen.of, axes: vec![a.clone()] }.seen()).collect();
    if other || !own.hides_only(&axes) {
        return None;
    }
    let mut piece = renamed(&head, seen)?;
    windows.into_iter().for_each(|(k, d)| piece.dims[k] = d);
    piece.dims.extend(last);
    Some(Read { piece, first, entries })
}

/// With the names of the axes that `seen` gives. `None` if it has a cell of an axis with windows, or is another value.
fn renamed(p: &Piece, seen: &Seen) -> Option<Piece> {
    let with_windows = |d: &Digit| seen.axes.iter().any(|(a, s)| *a == d.axis && matches!(s, Source::Rows(_)));
    if p.of != seen.of || p.dims.iter().flatten().chain(p.fixed.keys()).any(with_windows) {
        return None;
    }
    p.renamed(p.of, &seen.table())
}

#[cfg(test)]
mod tests {
    use crate::compute::tests::said;
    use test_case::test_case;

    /// Two groups with 2 channels each, windows of 2 of 4 rows. A device has one group.
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {n:3, g:2/chip, c:2, t:4} f32
  chip:ld2: load w ← ext → w : {g:2/chip, f:5, c:2, k:2} f32
  chip:e1: position axis=o → o : {o:3} i32 ^
  chip:e2: position axis=k → k : {k:2} i32 ^
  chip:e3: add o[o], k[k] → at : {o:3, k:2} i32 ^  after(chip:e1, chip:e2)
  chip:e4: lookup x[n, g/chip, c, t], at[o, k] axis=t → win : {o:3, k:2, n:3, g:2/chip, c:2} f32  after(chip:ld1, chip:e3)
  chip:m1: matmul win[o, k, n, g/chip, c], w[g/chip, f, c, k] contract=c,k → y : {o:3, n:3, g:2/chip, f:5} f32  after(chip:e4, chip:ld2)
  return y
";
    const CONV: &str = "convolution(input=%2, weight=%3, bias=none, stride=[1], padding=[0], dilation=[1], transposed=false, output_padding=[0], groups=1) -> %4:float32[3,5,3]&4";
    const MORE: &str = "convolution(input=%2, weight=%3, bias=none, stride=[1], padding=[1], dilation=[1], transposed=false, output_padding=[0], groups=1) -> %5:float32[3,5,5]&5";

    /// `W` is the weight of the group.
    #[test_case(&[CONV] => "matches"; "the same windows")]
    #[test_case(&[MORE, "slice(self=%5, dim=2, start=1, end=4, step=1) -> %4:float32[3,5,3]&5"] => "matches"; "more windows, which are cut off")]
    #[test_case(&[MORE, "slice(self=%5, dim=2, start=0, end=3, step=1) -> %4:float32[3,5,3]&5"] => "different"; "others are cut off")]
    #[test_case(&[&MORE.replace("[3,5,5]", "[3,5,2]").replace("padding=[1]", "padding=[0]").replace("dilation=[1]", "dilation=[2]"), "constant_pad_nd(self=%5, pad=[0, 1], value=0.0) -> %4:float32[3,5,3]&4"] => "different"; "windows with a gap")]
    #[test_case(&[&CONV.replace("transposed=false", "transposed=true")] => "unclear"; "the other way round")]
    fn a_group(run: &[&str]) -> String {
        let log = |r: usize| {
            let lines: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
            (format!("{r}"), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[3,1,2,4]&0 at [0,{r},0,0]\ninput w %1:float32[1,5,2,2]&1 at [{r},0,0,0]\n\
aten::squeeze(self=%0, dim=1) -> %2:float32[3,2,4]&0 @ f.py:1\naten::squeeze(self=%1, dim=0) -> %3:float32[5,2,2]&1 @ f.py:1\n{lines}\
aten::permute(self=%4, dims=[2, 0, 1]) -> %8:float32[3,3,5]&4 @ f.py:1\naten::unsqueeze(self=%8, dim=2) -> %9:float32[3,3,1,5]&4 @ f.py:1\nresult %9 @ f.py:1\nfinished\n"))
        };
        said(SYSTEM, &[log(0), log(1)]).split(':').next().unwrap().to_string()
    }
}
