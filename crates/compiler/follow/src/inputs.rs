//! Which cells of the whole inputs the tensors of a run are said to be, for whoever compares these cells.

use crate::ir::Program;
use crate::log::{Event, Log};
use crate::{logs_of, Error};
use moonlet::ops::Instructions;
use moonlet::{System, Type};
use std::ops::Range;

/// An input of one rank.
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub rank: usize,
    pub name: String,
    /// The type in the system.
    pub ty: Type,
    /// The cells that this rank should have, along each axis of the type.
    pub block: Vec<Range<usize>>,
    /// For each axis of the tensor, which axis of the type it is.
    pub order: Vec<usize>,
}

/// The inputs that the logs name. Those that do not fit the system are left out, because [`follow`](crate::follow) says that.
pub fn inputs(system: &System, logs: &[(String, String)], known: &Instructions) -> Result<Vec<Input>, Error> {
    let program = Program::of(system, known)?;
    let mut all = vec![];
    for Log { rank, events, .. } in logs_of(&program, logs)? {
        for event in events {
            let Event::Input { name, tensor, axes, .. } = event else { continue };
            let Some((_, ty)) = program.loads.get(&name).and_then(|l| l.first()) else { continue };
            let Some(order) = order(ty, axes.as_deref()) else { continue };
            let first = program.start(ty, rank)?;
            let sizes = program.piece(program.loads[&name][0].0, ty, rank)?.shape();
            if tensor.shape == order.iter().map(|k| sizes[*k]).collect::<Vec<_>>() {
                let block = first.iter().zip(&sizes).map(|(s, n)| *s..s + n).collect();
                all.push(Input { rank, name, ty: ty.clone(), block, order });
            }
        }
    }
    Ok(all)
}

/// For each axis of a tensor, which axis of the type it is. `None` if they are not the same axes.
pub(crate) fn order(ty: &Type, given: Option<&[String]>) -> Option<Vec<usize>> {
    let Some(given) = given else { return Some((0..ty.axes.len()).collect()) };
    let order: Vec<usize> = given.iter().map(|a| ty.axes.iter().position(|b| b.name.as_str() == a)).collect::<Option<_>>()?;
    let mut sorted = order.clone();
    sorted.sort_unstable();
    sorted.iter().copied().eq(0..ty.axes.len()).then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip, k:3} f32
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8, k:3} f32 ^  after(chip:ld1)
  return y
";

    #[test]
    fn blocks_and_the_order_of_axes() {
        let system = System::parse("f", SYSTEM).unwrap();
        let log = |k: usize, input: &str| (String::new(), format!("moonlet log 1\nrank {k} of 2\n{input}\n"));
        let logs = [log(0, "input x %0:float32[3,4]&0"), log(1, "input x %0:float32[3,4]&0 axes k,tok")];
        let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
        // rank 0 has a tensor with another shape
        let [Input { rank: 1, block, order, .. }] = &found[..] else { panic!("{found:?}") };
        assert_eq!((&block[..], &order[..]), (&[4..8, 0..3][..], &[1, 0][..]));
    }

    #[test]
    fn axes_that_are_not_those_of_the_type() {
        let system = System::parse("f", SYSTEM).unwrap();
        let program = Program::of(&system, &moonlet::ops::known()).unwrap();
        let ty = &program.loads["x"][0].1;
        let of = |names: &[&str]| order(ty, Some(&names.iter().map(|n| n.to_string()).collect::<Vec<_>>()));
        assert_eq!((of(&["k", "tok"]), of(&["k", "k"]), of(&["k"]), of(&["k", "f"])), (Some(vec![1, 0]), None, None, None));
    }
}
