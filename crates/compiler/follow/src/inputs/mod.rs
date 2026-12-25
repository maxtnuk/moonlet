//! Which cells of the whole inputs the tensors of a run are said to be, for whoever compares these cells.

pub(crate) mod fit;
pub(crate) mod held;
pub(crate) mod names;

use moonlet::{System, Type};
use moonlet::ops::Instructions;
use std::ops::Range;
use crate::Error;
use crate::cells::number::is_whole;
use crate::inputs::fit::{Order, Said};
use crate::inputs::held::Held;
use crate::log::{Event, Log};
use crate::system::Program;

/// An input of one rank.
#[derive(Debug, Clone, PartialEq)]
pub struct Input {
    pub rank: usize,
    pub name: String,
    /// The input that it is, or is an entry of: `w` for `w@0` in `load w[layer:4=0, h] ← ext → w@0`.
    pub source: String,
    /// The type of all of that input in the system.
    pub whole: Type,
    /// The axes of `whole` that `ty` does not have, by their numbers, and the entry. See [`moonlet::at_entry`].
    pub entry: Vec<(usize, usize)>,
    /// The type in the system: of the `load`, or of the `pad` after it if the rank has a piece with padding.
    pub ty: Type,
    /// The cells that this rank should have, along each axis of the type: those of its piece, or all if it read the whole input. Those after its end are padding, which has to be 0.
    pub block: Vec<Range<usize>>,
    /// For each dimension of the tensor, which axes of the type it has, the first of which counts most.
    pub order: Order,
    /// Whether the log says which cells these are. If not, they are taken for those of the system: only this rank knows whether they are.
    pub said: bool,
}

/// The inputs that the logs name. Those that do not fit the system are left out, because [`follow`](crate::follow) says that.
pub fn inputs(system: &System, logs: &[(String, String)], known: &Instructions) -> Result<Vec<Input>, Error> {
    let program = Program::of(system, known)?;
    let mut all = vec![];
    for Log { rank, events, .. } in Log::all(logs, Some(program.devices))? {
        for event in events {
            let Event::Input { name, tensor, start, whole, axes } = event else { continue };
            let Some((id, ty)) = program.loaded(&name, rank).first().copied() else { continue };
            let said = Said { shape: &tensor.shape, start: start.as_deref(), whole: whole.as_deref(), axes: axes.as_deref() };
            let (ty, order, block, is_whole) = match program.held(said, *id, ty, rank)? {
                Ok(Held { ty, order, .. }) => {
                    let sizes = program.piece(*id, &ty, rank)?.shape();
                    let block: Vec<_> = program.start(&ty, rank)?.iter().zip(&sizes).map(|(s, n)| *s..s + n).collect();
                    let is_whole = program.fixed(&ty, rank)?.is_empty();
                    (ty, order, block, is_whole)
                }
                Err(_) => {
                    if let Some(Ok(order)) = program.whole_order(said, ty)? {
                        let block = ty.axes.iter().map(|a| 0..a.size.actual().expect("all sizes were looked at")).collect();
                        (ty.clone(), order, block, true)
                    } else {
                        let Some(share) = program.other_share(said, *id, ty, rank)? else { continue };
                        (ty.clone(), share.order, share.block, share.piece.fixed.is_empty())
                    }
                }
            };
            let all_cells = is_whole && (axes.is_some() || order.iter().flatten().is_sorted());
            let (source, whole, entry) = match program.entries.get(&name) {
                Some(e) => (e.source.clone(), e.whole_of(&ty), e.entry.clone()),
                None => (name.clone(), ty.clone(), vec![]),
            };
            all.push(Input { rank, name, source, whole, entry, ty, block, order, said: start.is_some() || all_cells });
        }
    }
    Ok(all)
}

/// All inputs of whole numbers, each as if one rank had all of it.
pub(crate) fn of_whole_numbers(system: &System, known: &Instructions) -> Result<Vec<Input>, Error> {
    let program = Program::of(system, known)?;
    let all = program.loads.iter().filter_map(|(name, loads)| Some((name, &loads.first()?.1))).filter(|(_, ty)| is_whole(&ty.elem.to_string()));
    Ok(all.map(|(name, ty)| {
        let (source, whole, entry) = match program.entries.get(name) {
            Some(e) => (e.source.clone(), e.whole_of(ty), e.entry.clone()),
            None => (name.clone(), ty.clone(), vec![]),
        };
        let block = ty.axes.iter().map(|a| 0..a.size.actual().expect("all sizes were looked at")).collect();
        Input { rank: 0, name: name.clone(), source, whole, entry, ty: ty.clone(), block, order: (0..ty.axes.len()).map(|k| vec![k]).collect(), said: true }
    }).collect())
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
        let of = |input: &str| {
            let logs = [log(0, "input x %0:float32[3,5]&0"), log(1, input)];
            let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
            // rank 0 has a tensor with another shape
            let [Input { rank: 1, block, order, said, .. }] = &found[..] else { panic!("{found:?}") };
            assert_eq!(block[..], [4..8, 0..3]);
            (order.clone(), *said)
        };
        assert_eq!(of("input x %0:float32[3,4]&0 at [0,4] axes k,tok"), (vec![vec![1], vec![0]], true));
        assert_eq!(of("input x %0:float32[3,4]&0 axes k,tok"), (vec![vec![1], vec![0]], false));
        assert_eq!(of("input x %0:float32[3,4]&0"), (vec![vec![1], vec![0]], false));
    }

    /// An input that every rank has whole has only one piece, but its axes can be in another order.
    #[test]
    fn whole_inputs() {
        let text = SYSTEM.split("  chip:ld1").next().unwrap().to_string() + "  chip:ld1: load x ← ext → x : {tok:8, k:3} f32 ^\n  return x\n";
        let system = System::parse("f", &text).unwrap();
        let said = |input: &str| {
            let logs = [0, 1].map(|k| (String::new(), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32{input}\n")));
            inputs(&system, &logs, &moonlet::ops::known()).unwrap().iter().map(|i| i.said).collect::<Vec<_>>()
        };
        assert_eq!((said("[8,3]&0"), said("[3,8]&0"), said("[3,8]&0 axes k,tok")), (vec![true; 2], vec![false; 2], vec![true; 2]));
    }

    /// Rank 1 loads the last rows in the system, and has them all.
    #[test]
    fn more_than_its_piece() {
        let system = System::parse("f", SYSTEM).unwrap();
        let of = |input: &str| {
            let logs = [0, 1].map(|k| (String::new(), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32{input}\n")));
            inputs(&system, &logs, &moonlet::ops::known()).unwrap().into_iter().filter(|i| i.rank == 1).map(|i| (i.block, i.order, i.said)).collect::<Vec<_>>()
        };
        assert_eq!(of("[8,3]&0 at [0,0]"), [(vec![0..8, 0..3], vec![vec![0], vec![1]], true)]);
        assert_eq!(of("[3,8]&0"), [(vec![0..8, 0..3], vec![vec![1], vec![0]], false)]);
        assert_eq!(of("[8,3]&0 at [4,0]"), []);
        assert_eq!(of("[7,3]&0"), []);
    }

    /// The system pads entry 0 of `w` from 5 cells to 6. A run that has both entries in one tensor can pad and divide that in the same way.
    #[test]
    fn a_whole_input_of_which_an_entry_is_padded() {
        let text = SYSTEM.split("  chip:ld1").next().unwrap().to_string() + "  chip:ld1: load w[layer:2=0, t] ← ext → w@0 : {t:5} f32 ^\n  chip:pd1: pad w@0 axis=t 5→6 → a : {t:5▹6/chip} f32  after(chip:ld1)\n  return a\n";
        let system = System::parse("f", &text).unwrap();
        let logs = [0, 1].map(|k| (String::new(), format!("moonlet log 1\nrank {} of 2\ninput w %0:float32[2,3]&0 at [0,{}]\n", k, 3 * k)));
        let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
        assert_eq!(found.iter().map(|i| (i.rank, i.ty.to_string(), i.block.clone())).collect::<Vec<_>>(), [
            (0, "{layer:2, t:5▹6/chip} f32".to_string(), vec![0..2, 0..3]),
            (1, "{layer:2, t:5▹6/chip} f32".to_string(), vec![0..2, 3..6]),
        ]);
    }
}
