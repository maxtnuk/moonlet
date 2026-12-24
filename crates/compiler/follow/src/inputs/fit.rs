//! How a tensor of a run lies in an input of the system: which of its axes is which, from what the log says and from the sizes.
//!
//! A program that says nothing about a weight `W : {hidden:4/chip, ffn:16}` has a tensor of 2 × 16 cells or, as `nn.Linear` keeps it, of
//! 16 × 2. Both are clear. If the piece has 16 × 16 cells, both ways fit, and nothing is assumed. If PyTorch divided the weight, the log also has
//! the shape of all of it: a piece of 4 × 4 cells is clear if it is one of 8 × 4.

use moonlet::Type;
use thiserror::Error;

/// Why a tensor does not fit.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum Misfit {
    #[error("has the axes {} in the system, and {} in the run", .system.join(", "), .run.join(", "))]
    Axes { system: Vec<String>, run: Vec<String> },
    #[error("has the shape {run:?}, and {system:?} in the system")]
    Shape { system: Vec<usize>, run: Vec<usize> },
    /// It could be this axis or that one.
    #[error("has two axes of {size} cells, {} and {}, and the log does not say which is which. If they are in the order of the system, axes={named:?} says it, or [{}] after the name in the names= of Log", .axes[0], .axes[1], .named.join(", "))]
    Open { size: usize, axes: [String; 2], named: Vec<String> },
}

impl Misfit {
    /// Whether the run is wrong, and not only unclear. A weight of {heads · hd, hidden} has all cells of {heads, hd, hidden}, so it can be right.
    pub(crate) fn sure(&self) -> bool {
        match self {
            Misfit::Axes { .. } => true,
            Misfit::Shape { system, run } => system.len() == run.len() || system.iter().product::<usize>() != run.iter().product(),
            Misfit::Open { .. } => false,
        }
    }
}

/// What a log says of an input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Said<'a> {
    pub(crate) shape: &'a [usize],
    pub(crate) start: Option<&'a [usize]>,
    /// The shape of the tensor of which this is a piece, if PyTorch divided it.
    pub(crate) whole: Option<&'a [usize]>,
    pub(crate) axes: Option<&'a [String]>,
}

/// For each dimension of a tensor, which axes of the type it has, the first of which counts most. A dimension of one cell can have none.
pub(crate) type Order = Vec<Vec<usize>>;

impl Said<'_> {
    /// Which axes of the type the dimensions of the tensor are. `sizes` are those of the piece, in the order of the type.
    ///
    /// Several axes in one dimension are never guessed. Dimensions and axes of one cell can be left out on both sides, since every cell stays where
    /// it is: a batch of one text has the shape 1 × 9 × 16, and is {tok:9, hidden:16}.
    pub(crate) fn order(self, ty: &Type, sizes: &[usize]) -> Result<Order, Misfit> {
        // without the shape of the whole tensor, that of the piece says nothing new
        let all: Vec<usize> = match self.whole {
            Some(_) => ty.axes.iter().zip(sizes).map(|(a, n)| a.size.actual().unwrap_or(*n)).collect(),
            None => sizes.to_vec(),
        };
        let run = self.whole.unwrap_or(self.shape);
        let shape = |order: &Order, of: &[usize]| order.iter().map(|axes| axes.iter().map(|k| of[*k]).product()).collect::<Vec<usize>>();
        let order = match (self.axes, self.start) {
            (Some(names), _) => spread(named(ty, names, &all)?, run),
            // whoever says where a piece begins knows its axes, but PyTorch does not know those of the system
            (None, Some(_)) if self.whole.is_none() => in_a_row(&all, run),
            _ => self.by_size(ty, &all, sizes)?.or_else(|| in_a_row(&all, run)),
        };
        let Some(order) = order else { return Err(Misfit::Shape { system: all, run: run.to_vec() }) };
        for (of, run) in [(&all[..], run), (sizes, self.shape)] {
            let system = shape(&order, of);
            if system != run {
                return Err(Misfit::Shape { system, run: run.to_vec() });
            }
        }
        Ok(order)
    }

    /// The only order of the axes in which they have the sizes of the tensor, and of its piece. `None` if there is none.
    fn by_size(self, ty: &Type, all: &[usize], piece: &[usize]) -> Result<Option<Order>, Misfit> {
        let sizes: Vec<(usize, usize)> = all.iter().copied().zip(piece.iter().copied()).collect();
        let mut left: Vec<usize> = (0..sizes.len()).collect();
        let mut order = vec![];
        for n in self.whole.unwrap_or(self.shape).iter().copied().zip(self.shape.iter().copied()) {
            match left.iter().position(|k| sizes[*k] == n) {
                Some(k) => order.push(vec![left.remove(k)]),
                None if n.0 == 1 => order.push(vec![]),
                None => return Ok(None),
            }
        }
        if left.iter().any(|k| all[*k] != 1) {
            return Ok(None);
        }
        // axes of one cell can change places, and every cell stays where it is
        let twice = (0..sizes.len()).flat_map(|b| (0..b).map(move |a| (a, b))).find(|(a, b)| sizes[*a].0 > 1 && sizes[*a] == sizes[*b]);
        match twice {
            Some((a, b)) => Err(Misfit::Open { size: piece[a], axes: [a, b].map(|k| ty.axes[k].name.to_string()), named: names(ty) }),
            None => Ok(Some(order)),
        }
    }
}

/// Where a tensor begins, in its own dimensions. `starts` and `all` are the first cells and the sizes of the whole axes, in the order of the type.
pub(crate) fn start(order: &Order, starts: &[usize], all: &[usize]) -> Vec<usize> {
    order.iter().map(|axes| axes.iter().fold(0, |at, k| at * all[*k] + starts[*k])).collect()
}

/// The axes in the order of the type, one for each dimension.
fn in_a_row(all: &[usize], run: &[usize]) -> Option<Order> {
    if all.len() == run.len() {
        return Some((0..all.len()).map(|k| vec![k]).collect());
    }
    spread((0..all.len()).filter(|k| all[*k] != 1).map(|k| vec![k]).collect(), run)
}

/// `order` for the dimensions of a tensor, of which those with one cell can be left out in it.
fn spread(order: Order, run: &[usize]) -> Option<Order> {
    if order.len() == run.len() {
        return Some(order);
    }
    let mut each = order.into_iter();
    let all = run.iter().map(|n| if *n == 1 { Some(vec![]) } else { each.next() }).collect::<Option<_>>()?;
    each.next().is_none().then_some(all)
}

fn names(ty: &Type) -> Vec<String> {
    ty.axes.iter().map(|a| a.name.to_string()).collect()
}

fn named(ty: &Type, given: &[String], sizes: &[usize]) -> Result<Order, Misfit> {
    let own = names(ty);
    let order: Option<Order> = given.iter().map(|a| own.iter().position(|b| b == a).map(|k| vec![k])).collect();
    // each axis once, and only those of one cell can be left out
    let all = |order: &Order| (0..own.len()).all(|k| match order.iter().flatten().filter(|o| **o == k).count() {
        0 => sizes[k] == 1,
        n => n == 1,
    });
    order.filter(all).ok_or_else(|| Misfit::Axes { system: own, run: given.to_vec() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// `x` is `{a, b, c}` with these sizes on a device.
    fn fits(sizes: [usize; 3], shape: &[usize], start: Option<&[usize]>, axes: Option<&str>) -> Result<Order, String> {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:{}, b:{}, c:{}}} f32\n  return x\n", sizes[0], sizes[1], sizes[2]);
        let system = moonlet::System::parse("f", &text).unwrap();
        let axes: Option<Vec<String>> = axes.map(|a| a.split(',').map(String::from).collect());
        Said { shape, start, whole: None, axes: axes.as_deref() }.order(&system.program.instrs[0].instr.out.ty, &sizes).map_err(|e| e.to_string())
    }

    #[test_case([2, 3, 4], &[2, 3, 4], None => Ok(vec![vec![0], vec![1], vec![2]]); "the order of the system")]
    #[test_case([2, 3, 4], &[4, 2, 3], None => Ok(vec![vec![2], vec![0], vec![1]]); "another order, which the sizes show")]
    #[test_case([1, 3, 1], &[1, 1, 3], None => Ok(vec![vec![0], vec![2], vec![1]]); "axes of one cell")]
    #[test_case([2, 3, 4], &[2, 3, 5], None => Err("has the shape [2, 3, 5], and [2, 3, 4] in the system".into()); "another size")]
    #[test_case([2, 3, 4], &[2, 12], None => Err("has the shape [2, 12], and [2, 3, 4] in the system".into()); "two axes in one")]
    #[test_case([2, 3, 1], &[2, 3], None => Ok(vec![vec![0], vec![1]]); "without an axis of one cell")]
    #[test_case([2, 3, 4], &[1, 2, 3, 4], None => Ok(vec![vec![], vec![0], vec![1], vec![2]]); "with a batch of one")]
    #[test_case([2, 3, 4], &[2, 12], Some("a,b") => Err("has the axes a, b, c in the system, and a, b in the run".into()); "one of two axes in one is missing")]
    #[test_case([1, 3, 4], &[3, 4], Some("b,c") => Ok(vec![vec![1], vec![2]]); "an axis of one cell is not said")]
    #[test_case([3, 2, 3], &[3, 3, 2], None => Err("has two axes of 3 cells, a and c, and the log does not say which is which. If they are in the order of the system, axes=[\"a\", \"b\", \"c\"] says it, or [a, b, c] after the name in the names= of Log".into()); "two ways")]
    #[test_case([3, 2, 3], &[3, 2, 3], None => Err("has two axes of 3 cells, a and c, and the log does not say which is which. If they are in the order of the system, axes=[\"a\", \"b\", \"c\"] says it, or [a, b, c] after the name in the names= of Log".into()); "two ways, one of them that of the system")]
    #[test_case([3, 2, 3], &[3, 4, 3], None => Err("has the shape [3, 4, 3], and [3, 2, 3] in the system".into()); "two ways that are both wrong")]
    #[test_case([3, 2, 3], &[3, 3, 2], Some("c,a,b") => Ok(vec![vec![2], vec![0], vec![1]]); "said")]
    #[test_case([2, 3, 4], &[4, 2, 3], Some("a,b,c") => Err("has the shape [4, 2, 3], and [2, 3, 4] in the system".into()); "said, and the sizes are others")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,a,b") => Err("has the axes a, b, c in the system, and a, a, b in the run".into()); "an axis twice")]
    #[test_case([2, 3, 4], &[2, 3], Some("a,b") => Err("has the axes a, b, c in the system, and a, b in the run".into()); "an axis is missing")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,b,d") => Err("has the axes a, b, c in the system, and a, b, d in the run".into()); "an axis that is not there")]
    fn axes(sizes: [usize; 3], shape: &[usize], axes: Option<&str>) -> Result<Order, String> {
        fits(sizes, shape, None, axes)
    }

    #[test_case([2, 3, 4], &[6, 4] => false; "two axes in one")]
    #[test_case([2, 3, 4], &[2, 3, 2, 2] => false; "an axis in two")]
    #[test_case([2, 3, 4], &[6, 5] => true; "other cells")]
    #[test_case([2, 3, 4], &[4, 3, 3] => true; "other sizes")]
    fn is_wrong(system: [usize; 3], run: &[usize]) -> bool {
        Misfit::Shape { system: system.to_vec(), run: run.to_vec() }.sure()
    }

    /// `x` is {a:8, b:4} divided along `a` for two devices, or along what `split` says. The run has the piece `shape` of a tensor `whole`.
    #[test_case("a", &[4, 4], &[8, 4], None => Ok(vec![vec![0], vec![1]]); "the order of the system")]
    #[test_case("a", &[4, 4], &[4, 8], None => Ok(vec![vec![1], vec![0]]); "another order, which only the whole shape shows")]
    #[test_case("b", &[8, 2], &[8, 4], None => Ok(vec![vec![0], vec![1]]); "divided along the other axis")]
    #[test_case("b", &[4, 4], &[8, 4], None => Err("has the shape [4, 4], and [8, 2] in the system".into()); "not divided as in the system")]
    #[test_case("a", &[4, 4], &[8, 5], None => Err("has the shape [8, 5], and [8, 4] in the system".into()); "a piece of something else")]
    #[test_case("a", &[4, 4], &[4, 8], Some("b,a") => Ok(vec![vec![1], vec![0]]); "said")]
    #[test_case("a", &[4, 4], &[8, 4], Some("b,a") => Err("has the shape [8, 4], and [4, 8] in the system".into()); "said, and it is the other way round")]
    fn divided(split: &str, shape: &[usize], whole: &[usize], axes: Option<&str>) -> Result<Order, String> {
        let ty = if split == "a" { "{a:8/chip, b:4}" } else { "{a:8, b:4/chip}" };
        in_type(ty, if split == "a" { &[4, 4] } else { &[8, 2] }, shape, whole, axes)
    }

    /// Of a square, the sides are known if the system divides one of them.
    #[test_case("{a:8/chip, b:8}", &[4, 8], &[8, 4] => Ok(vec![vec![1], vec![0]]); "one side is divided")]
    #[test_case("{a:8, b:8}", &[8, 8], &[8, 8] => Err("has two axes of 8 cells, a and b, and the log does not say which is which. If they are in the order of the system, axes=[\"a\", \"b\"] says it, or [a, b] after the name in the names= of Log".into()); "none is")]
    fn squares(ty: &str, sizes: &[usize], shape: &[usize]) -> Result<Order, String> {
        in_type(ty, sizes, shape, &[8, 8], None)
    }

    fn in_type(ty: &str, sizes: &[usize], shape: &[usize], whole: &[usize], axes: Option<&str>) -> Result<Order, String> {
        let everywhere = if ty.contains('/') { "" } else { " ^" };
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {ty} f32{everywhere}\n  return x\n");
        let system = moonlet::System::parse("f", &text).unwrap();
        let axes: Option<Vec<String>> = axes.map(|a| a.split(',').map(String::from).collect());
        Said { shape, start: Some(&[0, 0]), whole: Some(whole), axes: axes.as_deref() }.order(&system.program.instrs[0].instr.out.ty, sizes).map_err(|e| e.to_string())
    }

    #[test]
    fn where_a_dimension_with_two_axes_begins() {
        // {low:8, hc:4, hidden:16} from hc 2 on, as 8 × 64 and with a batch
        assert_eq!(super::start(&vec![vec![], vec![0], vec![1, 2]], &[0, 2, 0], &[8, 4, 16]), [0, 0, 32]);
    }

    #[test]
    fn who_says_the_start_knows_the_axes() {
        assert_eq!(fits([3, 2, 3], &[3, 2, 3], Some(&[0, 0, 0]), None), Ok(vec![vec![0], vec![1], vec![2]]));
        assert_eq!(fits([2, 3, 4], &[4, 2, 3], Some(&[0, 0, 0]), None), Err("has the shape [4, 2, 3], and [2, 3, 4] in the system".into()));
    }
}
