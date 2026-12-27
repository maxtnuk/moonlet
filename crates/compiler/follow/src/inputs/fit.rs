//! How a tensor of a run lies in an input of the system: which of its axes is which, from what the log says and from the sizes.
//!
//! A program that says nothing about a weight `W : {hidden:4/chip, ffn:16}` has a tensor of 2 × 16 cells or, as `nn.Linear` keeps it, of
//! 16 × 2. Both are clear. If the piece has 16 × 16 cells, both ways fit, and nothing is assumed. If the log also has the shape of the whole
//! weight, a piece of 4 × 4 cells is clear if it is one of 8 × 4.

use moonlet::shapes::{Row, instead};
use moonlet::Type;
use thiserror::Error;
use crate::log::Joined;
use crate::message::{Message, numbers};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum Misfit {
    #[error("has other axes than in the plan")]
    Axes { system: Vec<String>, run: Vec<String> },
    #[error("has another shape than in the plan")]
    Shape { system: Vec<usize>, run: Vec<usize>, joined: Option<String> },
    /// The log says where a piece begins, so its cells are neighbours in the tensor.
    #[error("has `{joined}` as one dimension, and there the cells of this device in the plan are not next to one another")]
    Apart { joined: String, sure: bool },
    #[error("has two axes of {size} cells, `{}` and `{}`{}, and the recording does not say which is which", .axes[0], .axes[1], undivided(*.size, .whole))]
    Open { size: usize, axes: [String; 2], whole: [usize; 2], named: Vec<String> },
}

/// Whoever wrote the program knows the sizes of the whole axes: 16 cells of 32 on two ranks look like another axis of 16.
fn undivided(size: usize, whole: &[usize; 2]) -> String {
    if *whole == [size; 2] { String::new() } else { format!(" ({} and {} in the whole input)", whole[0], whole[1]) }
}

impl Misfit {
    /// What to say of the input with this name.
    pub(crate) fn of(&self, name: &str) -> Message {
        let (what, text) = (format!("the input `{name}`"), format!("the input `{name}` {self}"));
        match self {
            Misfit::Axes { system, run } => {
                // the run can have several axes as one dimension
                let parts = |axes: &str| axes.split('·').map(String::from).collect::<Vec<_>>();
                let given: Vec<String> = run.iter().flat_map(|a| parts(a)).collect();
                let run = Row::new("run", run).wrong(|a| parts(a).iter().any(|a| !system.contains(a)));
                let plan = Row::new("plan", system).wrong(|a| given.iter().all(|b| b != a));
                let differ = !run.wrong.is_empty() || !plan.wrong.is_empty();
                Message { text: if differ { instead(&what, &plan, &run) } else { text }, shapes: vec![run, plan] }
            }
            Misfit::Shape { system, run, .. } => Message { text, shapes: numbers(["run", "plan"], run, system) },
            Misfit::Apart { .. } | Misfit::Open { .. } => text.into(),
        }
    }

    /// The axes that the program can say, and whether they are only right if the tensor has them in this order.
    pub(crate) fn axes(&self) -> Option<(String, bool)> {
        match self {
            Misfit::Open { named, .. } => Some((named.join(", "), true)),
            Misfit::Shape { joined, .. } => joined.clone().map(|j| (j, false)),
            _ => None,
        }
    }

    /// Whether the run is wrong, and not only unclear. A weight of {heads · hd, hidden} has all cells of {heads, hd, hidden}, so it can be right.
    pub(crate) fn sure(&self) -> bool {
        match self {
            Misfit::Axes { .. } => true,
            Misfit::Shape { system, run, .. } => system.len() == run.len() || system.iter().product::<usize>() != run.iter().product::<usize>(),
            Misfit::Apart { sure, .. } => *sure,
            Misfit::Open { .. } => false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Said<'a> {
    pub(crate) shape: &'a [usize],
    pub(crate) start: Option<&'a [usize]>,
    /// The shape of the tensor of which this is a piece, if the log has it.
    pub(crate) whole: Option<&'a [usize]>,
    pub(crate) axes: Option<&'a [Joined]>,
}

/// For each dimension of a tensor, which axes of the type it has, the first of which counts most. A dimension of one cell can have none.
pub(crate) type Order = Vec<Vec<usize>>;

impl Said<'_> {
    /// Which axes of the type the dimensions of the tensor are. `sizes` are those of the piece, in the order of the type.
    ///
    /// Several axes in one dimension are never guessed: the log has to say them, as `heads·hd`. Dimensions and axes of one cell can be left out on
    /// both sides, since every cell stays where it is: a batch of one text has the shape 1 × 9 × 16, and is {tok:9, hidden:16}.
    pub(crate) fn order(self, ty: &Type, sizes: &[usize]) -> Result<Order, Misfit> {
        // without the shape of the whole tensor, only the sizes of the piece can be compared
        let all: Vec<usize> = match self.whole {
            Some(_) => ty.axes.iter().zip(sizes).map(|(a, n)| a.size.actual().unwrap_or(*n)).collect(),
            None => sizes.to_vec(),
        };
        let run = self.whole.unwrap_or(self.shape);
        let shape = |order: &Order, of: &[usize]| order.iter().map(|axes| axes.iter().map(|k| of[*k]).product()).collect::<Vec<usize>>();
        let order = match (self.axes, self.start) {
            (Some(names), _) => spread(named(ty, names, &all)?, run),
            // a program that says where its piece begins has the axes of the system in their order. With the whole shape PyTorch can have said it, which
            // does not know these axes
            (None, Some(_)) if self.whole.is_none() => in_a_row(&all, run),
            _ => self.by_size(ty, &all, sizes)?.or_else(|| in_a_row(&all, run)),
        };
        let Some(order) = order else { return Err(Misfit::Shape { joined: neighbours(ty, &all, run), system: all, run: run.to_vec() }) };
        for (of, run) in [(&all[..], run), (sizes, self.shape)] {
            let system = shape(&order, of);
            if system != run {
                return Err(Misfit::Shape { system, run: run.to_vec(), joined: None });
            }
        }
        if self.start.is_some()
            && let Some(apart) = order.iter().find(|axes| !in_one_piece(ty, axes, sizes))
        {
            let joined = apart.iter().map(|k| ty.axes[*k].name.as_str()).collect::<Vec<_>>().join("·");
            return Err(Misfit::Apart { joined, sure: self.whole.is_some() });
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
            Some((a, b)) => Err(Misfit::Open { size: piece[a], axes: [a, b].map(|k| ty.axes[k].name.to_string()), whole: [a, b].map(|k| ty.axes[k].size.actual().unwrap_or(piece[k])), named: names(ty) }),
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

/// Whether the cells of a piece are neighbours in a dimension with these axes: of heads 0 and 1 with half of each `hd`, they are not.
fn in_one_piece(ty: &Type, axes: &[usize], sizes: &[usize]) -> bool {
    let mut several = axes.iter().skip_while(|k| sizes[**k] == 1);
    several.next();
    several.all(|k| ty.axes[*k].size.actual() == Some(sizes[*k]))
}

/// The axes in the order of the type, as they would have to be joined for this shape: `heads·hd, hidden` for 32 × 16 cells of {4, 8, 16}.
fn neighbours(ty: &Type, all: &[usize], run: &[usize]) -> Option<String> {
    let mut left = ty.axes.iter().zip(all).filter(|(_, n)| **n != 1);
    let mut dims = vec![];
    for n in run.iter().filter(|n| **n != 1) {
        let (mut own, mut cells) = (vec![], 1);
        while cells < *n {
            let (axis, size) = left.next()?;
            own.push(axis.name.as_str());
            cells *= size;
        }
        (cells == *n).then_some(())?;
        dims.push(own.join("·"));
    }
    left.next().is_none().then(|| dims.join(", "))
}

fn names(ty: &Type) -> Vec<String> {
    ty.axes.iter().map(|a| a.name.to_string()).collect()
}

fn named(ty: &Type, given: &[Joined], sizes: &[usize]) -> Result<Order, Misfit> {
    let own = names(ty);
    let order: Option<Order> = given.iter().map(|axes| axes.iter().map(|a| own.iter().position(|b| b == a)).collect()).collect();
    // each axis once, and only those of one cell can be left out
    let all = |order: &Order| (0..own.len()).all(|k| match order.iter().flatten().filter(|o| **o == k).count() {
        0 => sizes[k] == 1,
        n => n == 1,
    });
    order.filter(all).ok_or_else(|| Misfit::Axes { system: own, run: given.iter().map(|axes| axes.join("·")).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::tests::in_a_line;
    use crate::log::parse::joined;
    use test_case::test_case;

    fn said(e: Misfit) -> String {
        let Message { text, shapes } = e.of("x");
        in_a_line(&text, &shapes)
    }

    /// `x` is `{a, b, c}` with these sizes on a device.
    fn fits(sizes: [usize; 3], shape: &[usize], start: Option<&[usize]>, axes: Option<&str>) -> Result<Order, String> {
        let text = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{a:{}, b:{}, c:{}}} f32 ^
  return x
"#, sizes[0], sizes[1], sizes[2]);
        let system = moonlet::System::parse("f", &text).unwrap();
        let axes: Option<Vec<Joined>> = axes.map(|a| a.split(',').map(joined).collect());
        Said { shape, start, whole: None, axes: axes.as_deref() }.order(&system.program.instrs[0].instr.out.ty, &sizes).map_err(said)
    }

    #[test_case([2, 3, 4], &[2, 3, 4], None => Ok(vec![vec![0], vec![1], vec![2]]); "the order of the system")]
    #[test_case([2, 3, 4], &[4, 2, 3], None => Ok(vec![vec![2], vec![0], vec![1]]); "another order, which the sizes show")]
    #[test_case([1, 3, 1], &[1, 1, 3], None => Ok(vec![vec![0], vec![2], vec![1]]); "axes of one cell")]
    #[test_case([2, 3, 4], &[2, 3, 5], None => Err("the input `x` has another shape than in the plan; run 2 3 5^; plan 2 3 4^".into()); "another size")]
    #[test_case([2, 3, 4], &[2, 12], None => Err("the input `x` has another shape than in the plan; run 2 12; plan 2 3 4".into()); "two axes in one")]
    #[test_case([2, 3, 1], &[2, 3], None => Ok(vec![vec![0], vec![1]]); "without an axis of one cell")]
    #[test_case([2, 3, 4], &[1, 2, 3, 4], None => Ok(vec![vec![], vec![0], vec![1], vec![2]]); "with a batch of one")]
    #[test_case([2, 3, 4], &[2, 12], Some("a,b·c") => Ok(vec![vec![0], vec![1, 2]]); "two axes in one, said")]
    #[test_case([2, 3, 4], &[1, 12, 2], Some("c·b,a") => Ok(vec![vec![], vec![2, 1], vec![0]]); "two axes in one in another order, with a batch of one")]
    #[test_case([2, 3, 4], &[2, 12], Some("a·b,c") => Err("the input `x` has another shape than in the plan; run 2^ 12^; plan 6^ 4^".into()); "other axes in one than the sizes say")]
    #[test_case([2, 3, 4], &[2, 12], Some("a,b·b") => Err("the input `x` has no axis `c`; run a b·b; plan a b c^".into()); "an axis twice in one")]
    #[test_case([2, 3, 4], &[24], None => Err("the input `x` has another shape than in the plan; run 24; plan 2 3 4".into()); "all axes in one")]
    #[test_case([2, 3, 4], &[8, 3], None => Err("the input `x` has another shape than in the plan; run 8 3; plan 2 3 4".into()); "axes in one that are no neighbours")]
    #[test_case([2, 3, 4], &[2, 12], Some("a,b") => Err("the input `x` has no axis `c`; run a b; plan a b c^".into()); "one of two axes in one is missing")]
    #[test_case([1, 3, 4], &[3, 4], Some("b,c") => Ok(vec![vec![1], vec![2]]); "an axis of one cell is not said")]
    #[test_case([3, 2, 3], &[3, 3, 2], None => Err("the input `x` has two axes of 3 cells, `a` and `c`, and the recording does not say which is which".into()); "two ways")]
    #[test_case([3, 2, 3], &[3, 2, 3], None => Err("the input `x` has two axes of 3 cells, `a` and `c`, and the recording does not say which is which".into()); "two ways, one of them that of the system")]
    #[test_case([3, 2, 3], &[3, 4, 3], None => Err("the input `x` has another shape than in the plan; run 3 4^ 3; plan 3 2^ 3".into()); "two ways that are both wrong")]
    #[test_case([3, 2, 3], &[3, 3, 2], Some("c,a,b") => Ok(vec![vec![2], vec![0], vec![1]]); "said")]
    #[test_case([2, 3, 4], &[4, 2, 3], Some("a,b,c") => Err("the input `x` has another shape than in the plan; run 4^ 2^ 3^; plan 2^ 3^ 4^".into()); "said, and the sizes are others")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,a,b") => Err("the input `x` has no axis `c`; run a a b; plan a b c^".into()); "an axis twice")]
    #[test_case([2, 3, 4], &[2, 3], Some("a,b") => Err("the input `x` has no axis `c`; run a b; plan a b c^".into()); "an axis is missing")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,b,d") => Err("the input `x` has `d` instead of `c`; run a b d^; plan a b c^".into()); "an axis that is not there")]
    fn axes(sizes: [usize; 3], shape: &[usize], axes: Option<&str>) -> Result<Order, String> {
        fits(sizes, shape, None, axes)
    }

    #[test_case([2, 3, 4], &[6, 4] => false; "two axes in one")]
    #[test_case([2, 3, 4], &[2, 3, 2, 2] => false; "an axis in two")]
    #[test_case([2, 3, 4], &[6, 5] => true; "other cells")]
    #[test_case([2, 3, 4], &[4, 3, 3] => true; "other sizes")]
    fn is_wrong(system: [usize; 3], run: &[usize]) -> bool {
        Misfit::Shape { system: system.to_vec(), run: run.to_vec(), joined: None }.sure()
    }

    /// `x` is {a:8, b:4} divided along `a` for two devices, or along what `split` says. The run has the piece `shape` of a tensor `whole`.
    #[test_case("a", &[4, 4], &[8, 4], None => Ok(vec![vec![0], vec![1]]); "the order of the system")]
    #[test_case("a", &[4, 4], &[4, 8], None => Ok(vec![vec![1], vec![0]]); "another order, which only the whole shape shows")]
    #[test_case("b", &[8, 2], &[8, 4], None => Ok(vec![vec![0], vec![1]]); "divided along the other axis")]
    #[test_case("b", &[4, 4], &[8, 4], None => Err("the input `x` has another shape than in the plan; run 4^ 4^; plan 8^ 2^".into()); "not divided as in the system")]
    #[test_case("a", &[4, 4], &[8, 5], None => Err("the input `x` has another shape than in the plan; run 8 5^; plan 8 4^".into()); "a piece of something else")]
    #[test_case("a", &[4, 4], &[4, 8], Some("b,a") => Ok(vec![vec![1], vec![0]]); "said")]
    #[test_case("a", &[4, 4], &[8, 4], Some("b,a") => Err("the input `x` has another shape than in the plan; run 8^ 4^; plan 4^ 8^".into()); "said, and it is the other way round")]
    fn divided(split: &str, shape: &[usize], whole: &[usize], axes: Option<&str>) -> Result<Order, String> {
        let ty = if split == "a" { "{a:8/chip, b:4}" } else { "{a:8, b:4/chip}" };
        in_type(ty, if split == "a" { &[4, 4] } else { &[8, 2] }, shape, whole, axes)
    }

    /// Of a square, the sides are known if the system divides one of them.
    #[test_case("{a:8/chip, b:8}", &[4, 8], &[8, 4] => Ok(vec![vec![1], vec![0]]); "one side is divided")]
    #[test_case("{a:8, b:8}", &[8, 8], &[8, 8] => Err("the input `x` has two axes of 8 cells, `a` and `b`, and the recording does not say which is which".into()); "none is")]
    fn squares(ty: &str, sizes: &[usize], shape: &[usize]) -> Result<Order, String> {
        in_type(ty, sizes, shape, &[8, 8], None)
    }

    /// {a:8, b:4} as one dimension of 32 cells. The piece of a device is one row of neighbours only if `b` is whole.
    #[test_case("{a:8/chip, b:4}", &[4, 4], "a·b" => Ok(vec![vec![0, 1]]); "the first is divided")]
    #[test_case("{a:8, b:4/chip}", &[8, 2], "a·b" => Err("the input `x` has `a·b` as one dimension, and there the cells of this device in the plan are not next to one another".into()); "the second is divided")]
    #[test_case("{a:8, b:4/chip}", &[8, 2], "b·a" => Ok(vec![vec![1, 0]]); "the second is divided and counts most")]
    fn joined_pieces(ty: &str, sizes: &[usize], axes: &str) -> Result<Order, String> {
        in_type(ty, sizes, &[16], &[32], Some(axes))
    }

    fn in_type(ty: &str, sizes: &[usize], shape: &[usize], whole: &[usize], axes: Option<&str>) -> Result<Order, String> {
        let everywhere = if ty.contains('/') { "" } else { " ^" };
        let text = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {ty} f32{everywhere}
  return x
"#);
        let system = moonlet::System::parse("f", &text).unwrap();
        let axes: Option<Vec<Joined>> = axes.map(|a| a.split(',').map(joined).collect());
        Said { shape, start: Some(&[0, 0]), whole: Some(whole), axes: axes.as_deref() }.order(&system.program.instrs[0].instr.out.ty, sizes).map_err(said)
    }

    #[test]
    fn where_a_dimension_with_two_axes_begins() {
        // {low:8, hc:4, hidden:16} from hc 2 on, as 8 × 64 and with a batch
        assert_eq!(super::start(&vec![vec![], vec![0], vec![1, 2]], &[0, 2, 0], &[8, 4, 16]), [0, 0, 32]);
    }

    #[test]
    fn who_says_the_start_knows_the_axes() {
        assert_eq!(fits([3, 2, 3], &[3, 2, 3], Some(&[0, 0, 0]), None), Ok(vec![vec![0], vec![1], vec![2]]));
        assert_eq!(fits([2, 3, 4], &[4, 2, 3], Some(&[0, 0, 0]), None), Err("the input `x` has another shape than in the plan; run 4^ 2^ 3^; plan 2^ 3^ 4^".into()));
    }
}
