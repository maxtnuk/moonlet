//! How a tensor of a run lies in an input of the system: which of its axes is which, from what the log says and from the sizes.
//!
//! A program that says nothing about a weight `W : {hidden:4/chip, ffn:16}` has a tensor of 2 × 16 cells or, as `nn.Linear` keeps it, of
//! 16 × 2. Both are clear. If the piece has 16 × 16 cells, both ways fit, and nothing is assumed.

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
    pub(crate) axes: Option<&'a [String]>,
}

impl Said<'_> {
    /// For each axis of the tensor, which axis of the type it is. `sizes` are those of the piece, in the order of the type.
    pub(crate) fn order(self, ty: &Type, sizes: &[usize]) -> Result<Vec<usize>, Misfit> {
        let own: Vec<usize> = (0..sizes.len()).collect();
        let order = match (self.axes, self.start) {
            (Some(names), _) => named(ty, names)?,
            // whoever says where a piece begins knows its axes
            (None, Some(_)) => own,
            (None, None) => self.by_size(ty, sizes)?.unwrap_or(own),
        };
        let system: Vec<usize> = order.iter().map(|k| sizes[*k]).collect();
        if system == self.shape { Ok(order) } else { Err(Misfit::Shape { system, run: self.shape.to_vec() }) }
    }

    /// The only order of the axes in which they have the sizes of the tensor. `None` if there is none.
    fn by_size(self, ty: &Type, sizes: &[usize]) -> Result<Option<Vec<usize>>, Misfit> {
        let mut left: Vec<usize> = (0..sizes.len()).collect();
        let mut order = vec![];
        for n in self.shape {
            let Some(k) = left.iter().position(|k| sizes[*k] == *n) else { return Ok(None) };
            order.push(left.remove(k));
        }
        if !left.is_empty() {
            return Ok(None);
        }
        // axes of one cell can change places, and every cell stays where it is
        let twice = (0..sizes.len()).flat_map(|b| (0..b).map(move |a| (a, b))).find(|(a, b)| sizes[*a] > 1 && sizes[*a] == sizes[*b]);
        match twice {
            Some((a, b)) => Err(Misfit::Open { size: sizes[a], axes: [a, b].map(|k| ty.axes[k].name.to_string()), named: names(ty) }),
            None => Ok(Some(order)),
        }
    }
}

fn names(ty: &Type) -> Vec<String> {
    ty.axes.iter().map(|a| a.name.to_string()).collect()
}

fn named(ty: &Type, given: &[String]) -> Result<Vec<usize>, Misfit> {
    let own = names(ty);
    let order: Option<Vec<usize>> = given.iter().map(|a| own.iter().position(|b| b == a)).collect();
    let all = |order: &Vec<usize>| order.len() == own.len() && (0..own.len()).all(|k| order.contains(&k));
    order.filter(all).ok_or_else(|| Misfit::Axes { system: own, run: given.to_vec() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// `x` is `{a, b, c}` with these sizes on a device.
    fn fits(sizes: [usize; 3], shape: &[usize], start: Option<&[usize]>, axes: Option<&str>) -> Result<Vec<usize>, String> {
        let text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:{}, b:{}, c:{}}} f32\n  return x\n", sizes[0], sizes[1], sizes[2]);
        let system = moonlet::System::parse("f", &text).unwrap();
        let axes: Option<Vec<String>> = axes.map(|a| a.split(',').map(String::from).collect());
        Said { shape, start, axes: axes.as_deref() }.order(&system.program.instrs[0].instr.out.ty, &sizes).map_err(|e| e.to_string())
    }

    #[test_case([2, 3, 4], &[2, 3, 4], None => Ok(vec![0, 1, 2]); "the order of the system")]
    #[test_case([2, 3, 4], &[4, 2, 3], None => Ok(vec![2, 0, 1]); "another order, which the sizes show")]
    #[test_case([1, 3, 1], &[1, 1, 3], None => Ok(vec![0, 2, 1]); "axes of one cell")]
    #[test_case([2, 3, 4], &[2, 3, 5], None => Err("has the shape [2, 3, 5], and [2, 3, 4] in the system".into()); "another size")]
    #[test_case([2, 3, 4], &[2, 12], None => Err("has the shape [2, 12], and [2, 3, 4] in the system".into()); "an axis less")]
    #[test_case([2, 3, 1], &[2, 3], None => Err("has the shape [2, 3], and [2, 3, 1] in the system".into()); "without an axis of one cell")]
    #[test_case([3, 2, 3], &[3, 3, 2], None => Err("has two axes of 3 cells, a and c, and the log does not say which is which. If they are in the order of the system, axes=[\"a\", \"b\", \"c\"] says it, or [a, b, c] after the name in the names= of Log".into()); "two ways")]
    #[test_case([3, 2, 3], &[3, 2, 3], None => Err("has two axes of 3 cells, a and c, and the log does not say which is which. If they are in the order of the system, axes=[\"a\", \"b\", \"c\"] says it, or [a, b, c] after the name in the names= of Log".into()); "two ways, one of them that of the system")]
    #[test_case([3, 2, 3], &[3, 4, 3], None => Err("has the shape [3, 4, 3], and [3, 2, 3] in the system".into()); "two ways that are both wrong")]
    #[test_case([3, 2, 3], &[3, 3, 2], Some("c,a,b") => Ok(vec![2, 0, 1]); "said")]
    #[test_case([2, 3, 4], &[4, 2, 3], Some("a,b,c") => Err("has the shape [4, 2, 3], and [2, 3, 4] in the system".into()); "said, and the sizes are others")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,a,b") => Err("has the axes a, b, c in the system, and a, a, b in the run".into()); "an axis twice")]
    #[test_case([2, 3, 4], &[2, 3], Some("a,b") => Err("has the axes a, b, c in the system, and a, b in the run".into()); "an axis is missing")]
    #[test_case([2, 3, 4], &[2, 3, 4], Some("a,b,d") => Err("has the axes a, b, c in the system, and a, b, d in the run".into()); "an axis that is not there")]
    fn axes(sizes: [usize; 3], shape: &[usize], axes: Option<&str>) -> Result<Vec<usize>, String> {
        fits(sizes, shape, None, axes)
    }

    #[test_case([2, 3, 4], &[6, 4] => false; "two axes in one")]
    #[test_case([2, 3, 4], &[2, 3, 2, 2] => false; "an axis in two")]
    #[test_case([2, 3, 4], &[6, 5] => true; "other cells")]
    #[test_case([2, 3, 4], &[4, 3, 3] => true; "other sizes")]
    fn is_wrong(system: [usize; 3], run: &[usize]) -> bool {
        Misfit::Shape { system: system.to_vec(), run: run.to_vec() }.sure()
    }

    #[test]
    fn who_says_the_start_knows_the_axes() {
        assert_eq!(fits([3, 2, 3], &[3, 2, 3], Some(&[0, 0, 0]), None), Ok(vec![0, 1, 2]));
        assert_eq!(fits([2, 3, 4], &[4, 2, 3], Some(&[0, 0, 0]), None), Err("has the shape [4, 2, 3], and [2, 3, 4] in the system".into()));
    }
}
