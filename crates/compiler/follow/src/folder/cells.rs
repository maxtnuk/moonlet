//! Whether the cells that a rank had of an input are those of the whole one.

use moonlet::{code, codes};
use super::{files, Error};
use crate::{Finding, Input};
use crate::cells::number::is_whole;
use moonlet::ops::known;
use moonlet::{at_entry, without_entry, System, Type};
use moonlet_runtime::{npy, standard_codec, whole_shape, Format, Inputs, Padded, Tensor};
use moonlet_split::{split, DeviceList, DeviceProgram, DEVICES, PROGRAM};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::ops::Range;
use std::path::Path;

/// The whole inputs, by the names that the plan has for them.
#[derive(Clone, Copy)]
pub enum Given<'a> {
    /// A file `<name>.npy` for each.
    Folder(&'a Path),
    Tensors(&'a BTreeMap<String, Tensor>),
}

fn format(ty: &Type) -> Result<Format<'_>, Error> {
    Ok(Format::new(ty, standard_codec(&*ty.elem.dtype)?))
}

pub(super) struct Whole<'a> {
    given: Given<'a>,
    system: &'a System,
    /// Empty until an input needs them.
    loads: OnceCell<Loads>,
}

struct Loads {
    names: BTreeSet<String>,
    /// See [`DeviceProgram::padded_inputs`].
    padded: BTreeMap<String, Type>,
}

impl<'a> Whole<'a> {
    pub(super) fn new(given: Given<'a>, system: &'a System) -> Whole<'a> {
        Whole { given, system, loads: OnceCell::new() }
    }

    /// An error if a tensor is for an input that the plan does not have: its name would hide that the right one is missing.
    pub(super) fn check(&self) -> Result<(), Error> {
        let Given::Tensors(all) = self.given else { return Ok(()) };
        let names = &self.loads()?.names;
        match all.keys().find(|name| !names.contains(*name)) {
            Some(input) => Err(Error::NoInput { input: input.clone(), inputs: names.iter().cloned().collect() }),
            None => Ok(()),
        }
    }

    /// An error if the folder has no file for some of the inputs that were logged. `by`: how the inputs were given.
    pub(super) fn all_there(&self, inputs: &[Input], by: &str) -> Result<(), Error> {
        let Given::Folder(folder) = self.given else { return Ok(()) };
        let entries = match std::fs::read_dir(folder) {
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            entries => Some(entries.map_err(Error::io(folder))?),
        };
        let exists = entries.is_some();
        let mut there: Vec<String> = entries.into_iter().flatten().flatten().filter_map(|e| Some(e.file_name().to_str()?.strip_suffix(".npy")?.to_string())).collect();
        there.sort();
        let all: BTreeMap<&str, &Input> = inputs.iter().map(|i| (i.source.as_str(), i)).collect();
        let missing: Vec<String> = all.keys().filter(|n| !Inputs::file(folder, n).exists()).map(|n| n.to_string()).collect();
        if missing.is_empty() {
            return Ok(());
        }
        let left: Vec<(String, Vec<usize>)> = there.iter().filter(|n| !all.contains_key(n.as_str())).filter_map(|n| Some((n.clone(), npy::shape(&Inputs::file(folder, n)).ok()?))).collect();
        let want: Vec<(String, Vec<usize>)> = missing.iter().map(|n| (n.clone(), all[n.as_str()].whole.axes.iter().filter_map(|a| a.size.actual()).collect())).collect();
        let (known, open) = renamed(&want, &left);
        let open = codes(open.iter().map(|n| format!("{n}.npy")));
        let mut help: Vec<String> = known.iter().map(|(n, f)| format!("rename `{f}` to `{n}.npy`")).collect();
        if !open.is_empty() {
            help.push(if left.is_empty() { format!("save the whole inputs there, with `np.save`, as {open}") } else { format!("rename the right files to {open}") });
        }
        let mut help = vec![help.join(", ")];
        if by.ends_with('=') && !known.is_empty() {
            let arrays = known.iter().map(|(n, f)| format!("{n:?}: np.load({:?})", folder.join(f).display().to_string())).collect::<Vec<_>>().join(", ");
            help.push(format!("or give arrays for all inputs: `{by}{{{arrays}, …}}`"));
        }
        if !exists {
            return Err(Error::NoInputs { folder: folder.into(), missing, help });
        }
        Err(Error::NoFiles { folder: folder.into(), missing, there, help })
    }

    /// As for `moonlet run`, the input can have the padding that the program gives it, if that is 0.
    fn shape(&self, i: &Input) -> Result<Vec<usize>, Error> {
        let shape = whole_shape(&i.whole.without_padding())?;
        let there = match self.given {
            Given::Folder(folder) => npy::shape(&Inputs::file(folder, &i.source))?,
            Given::Tensors(all) => tensor(all, i)?.shape().to_vec(),
        };
        if there == shape {
            return Ok(shape);
        }
        let padded = self.loads()?.padded.get(&i.source).map(whole_shape).transpose()?;
        match self.given {
            Given::Folder(folder) => Ok(Inputs::shape(folder, &i.source, &shape, padded.clone().map(Padded::all).as_ref(), &format(&i.ty)?)?),
            Given::Tensors(_) if padded.as_ref() != Some(&there) => Err(Error::Shape { input: i.source.clone(), found: there, expected: shape }),
            Given::Tensors(all) => match tensor(all, i)?.without_padding(&shape) {
                Some(_) => Ok(there),
                None => Err(Error::Padding { input: i.source.clone(), found: there, expected: shape }),
            },
        }
    }

    fn loads(&self) -> Result<&Loads, Error> {
        if let Some(loads) = self.loads.get() {
            return Ok(loads);
        }
        let read = || -> Result<_, crate::Error> {
            let files = split(&self.system.to_string())?;
            let list = DeviceList::parse(DEVICES, &files[DEVICES])?;
            let mut loads = Loads { names: BTreeSet::new(), padded: BTreeMap::new() };
            for device in &list.devices {
                let name = format!("{}{PROGRAM}", device.program);
                let program = DeviceProgram::parse_with(&name, &files[&name], &known())?;
                loads.names.extend(program.loads().into_iter().map(|r| r.input));
                loads.padded.extend(program.padded_inputs());
            }
            Ok(loads)
        };
        let loads = read()?;
        Ok(self.loads.get_or_init(|| loads))
    }

    /// `all` is what [`Whole::shape`] gives.
    fn block(&self, i: &Input, all: &[usize], block: &[Range<usize>]) -> Result<Tensor, Error> {
        match self.given {
            Given::Folder(folder) => Ok(npy::read_block(&Inputs::file(folder, &i.source), all, block, &format(&i.ty)?)?),
            Given::Tensors(given) => {
                let x = tensor(given, i)?.block(block);
                format(&i.ty)?.check(&x).map_err(|error| Error::Value { input: i.source.clone(), error })?;
                Ok(x)
            }
        }
    }

    /// The cells that this rank should have, in the order of the axes of the type. What is after the end of the whole input is padding.
    pub(super) fn piece(&self, i: &Input) -> Result<Tensor, Error> {
        let sizes: Vec<usize> = i.block.iter().map(|r| r.len()).collect();
        let all = self.shape(i)?;
        let mut own = i.block.iter().cloned();
        let block = (0..i.whole.axes.len()).map(|k| if i.entry.iter().any(|e| e.0 == k) { 0..1 } else { own.next().expect("the others are those of the value") }).collect();
        // an axis of an entry has one cell, which changes nothing in the order of the others
        let there: Vec<_> = at_entry(block, &i.entry).iter().zip(&all).map(|(r, n)| r.start.min(*n)..r.end.min(*n)).collect();
        let mut want = Tensor::full(sizes.clone(), 0.0);
        if there.iter().all(|r| !r.is_empty()) {
            want.put(&vec![0; sizes.len()], &self.block(i, &all, &there)?.reshaped(without_entry(&there.iter().map(|r| r.len()).collect::<Vec<_>>(), &i.entry)));
        }
        Ok(want)
    }

    fn name(&self, i: &Input) -> String {
        match self.given {
            Given::Folder(folder) => code(Inputs::file(folder, &i.source).display()),
            Given::Tensors(_) => format!("the whole `{}`", i.source),
        }
    }
}

fn tensor<'a>(all: &'a BTreeMap<String, Tensor>, i: &Input) -> Result<&'a Tensor, Error> {
    all.get(&i.source).ok_or_else(|| Error::NotGiven { input: i.source.clone() })
}

/// (input, file) for each missing input whose file is known, because no other file and no other input has this shape. And the
/// inputs whose file is not known.
fn renamed(want: &[(String, Vec<usize>)], files: &[(String, Vec<usize>)]) -> (Vec<(String, String)>, Vec<String>) {
    let (mut known, mut open) = (vec![], vec![]);
    for (name, shape) in want {
        let own: Vec<&String> = files.iter().filter(|(_, s)| s == shape).map(|f| &f.0).collect();
        match own[..] {
            [file] if want.iter().filter(|w| w.1 == *shape).count() == 1 => known.push((name.clone(), format!("{file}.npy"))),
            _ => open.push(name.clone()),
        }
    }
    (known, open)
}

/// In the order of the axes of the type.
fn of_rank(i: &Input, file: &Path) -> Result<Vec<f64>, Error> {
    let sizes: Vec<usize> = i.block.iter().map(|r| r.len()).collect();
    let shape: Vec<usize> = i.order.iter().map(|axes| axes.iter().map(|k| sizes[*k]).product()).collect();
    Ok(in_order(npy::read(file, &shape, &format(&i.ty)?)?.data(), &i.order.concat(), &sizes))
}

/// The whole numbers that the ranks wrote next to their logs, of each input that one of them has whole. Not if they had different ones.
pub(super) fn numbers_of_ranks(inputs: &[Input], logs: &Path) -> Vec<(Input, Vec<f64>)> {
    let whole = |i: &&Input| is_whole(&i.ty.elem.to_string()) && i.block.iter().zip(&i.ty.axes).all(|(r, a)| a.size.actual() == Some(r.len()));
    let all: Vec<_> = inputs.iter().filter(whole).filter_map(|i| Some((i.clone(), of_rank(i, &files::cells(logs, i.rank, &i.name)).ok()?))).collect();
    all.iter().filter(|(i, had)| all.iter().all(|(j, other)| j.name != i.name || other == had)).cloned().collect()
}

/// An input of which a rank had other cells.
pub(super) struct Differs<'a> {
    pub(super) input: &'a Input,
    pub(super) finding: Finding,
    /// In the order of the axes of the type.
    pub(super) had: Vec<f64>,
    /// The first cell that differs, what it is and what it should be.
    pub(super) at: String,
    pub(super) is: f64,
    pub(super) should: f64,
}

pub(super) enum Cells<'a> {
    Same,
    Unknown(Finding),
    Differ(Differs<'a>),
}

/// The cells that a rank had must be those of the file, also in the last digit.
pub(super) fn cells<'a>(i: &'a Input, whole: &Whole, logs: &Path) -> Result<Cells<'a>, Error> {
    let finding = |sure, text| Finding { sure, ranks: vec![i.rank], place: String::new(), text, shapes: vec![], notes: vec![], help: None };
    let had = files::cells(logs, i.rank, &i.name);
    if !had.exists() {
        let help = Some("record with `Recorder(folder, cells=True)`. A dry run has no cells, so compare it without the inputs".to_string());
        return Ok(Cells::Unknown(Finding { help, ..finding(false, format!("did not write the cells of `{}`", i.name)) }));
    }
    let had = of_rank(i, &had)?;
    let want = whole.piece(i)?;
    let differ: Vec<usize> = (0..had.len()).filter(|k| had[*k] != want.data()[*k] && !(had[*k].is_nan() && want.data()[*k].is_nan())).collect();
    let Some(first) = differ.first().copied() else { return Ok(Cells::Same) };
    let mut rest = first;
    let mut at: Vec<String> = i.block.iter().zip(&i.ty.axes).rev().map(|(r, a)| {
        let k = rest % r.len();
        rest /= r.len();
        format!("{} {}", a.name, r.start + k)
    }).collect();
    at.reverse();
    let (at, is, should) = (format!("[{}]", at.join(", ")), had[first], want.data()[first]);
    let text = format!("{} of {} cells of `{}` are not those of {}: at {at} {is} and not {should}", differ.len(), had.len(), i.name, whole.name(i));
    Ok(Cells::Differ(Differs { input: i, finding: finding(true, text), had, at, is, should }))
}

/// In the order of axes that has these `sizes`; `order` says in which order the tensor has them.
/// `[0 1 2 3 4 5]` with order `[1 0]` and sizes `[2 3]` is columns of 2: `[0 2 4 1 3 5]`.
fn in_order(x: &[f64], order: &[usize], sizes: &[usize]) -> Vec<f64> {
    let mut steps = vec![0; sizes.len()];
    let mut step = 1;
    for k in order.iter().rev() {
        steps[*k] = step;
        step *= sizes[*k];
    }
    (0..x.len()).map(|cell| {
        let (mut rest, mut from) = (cell, 0);
        for (n, step) in sizes.iter().zip(&steps).rev() {
            from += rest % n * step;
            rest /= n;
        }
        x[from]
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Two ranks with `ids`, of which each has the cells `block`, and what they wrote.
    #[test_case(0..2, [Some([3, 1]), Some([3, 1])] => vec![vec![3.0, 1.0]; 2]; "both the same")]
    #[test_case(0..2, [Some([3, 1]), None] => vec![vec![3.0, 1.0]]; "only one wrote them")]
    #[test_case(0..2, [Some([3, 1]), Some([3, 2])] => Vec::<Vec<f64>>::new(); "others on the second rank")]
    #[test_case(2..4, [Some([3, 1]), Some([3, 1])] => Vec::<Vec<f64>>::new(); "a piece")]
    fn numbers_next_to_the_logs(block: Range<usize>, had: [Option<[i32; 2]>; 2]) -> Vec<Vec<f64>> {
        let dir = std::env::temp_dir().join(format!("moonlet-numbers-{}-{block:?}-{had:?}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let size = if block.start == 0 { 2 } else { 4 };
        let text = format!(r#"topology
  level chip device
  level node = chip × 2  link

program
  chip:ld1: load ids ← ext → ids : {{tok:{size}}} i32 ^
  return ids
"#);
        let ty = System::parse("s", &text).unwrap().program.instrs[0].instr.out.ty.clone();
        let input = |rank| Input { rank, name: "ids".into(), source: "ids".into(), whole: ty.clone(), entry: vec![], ty: ty.clone(), block: vec![block.clone()], order: vec![vec![0]], said: true };
        for (rank, cells) in had.iter().enumerate() {
            let write = |c: &[i32; 2]| npy::write(&files::cells(&dir, rank, "ids"), &Tensor::new(vec![2], c.iter().map(|n| f64::from(*n)).collect()), &Format::standard("i32")).unwrap();
            cells.iter().for_each(write);
        }
        let all = numbers_of_ranks(&[input(0), input(1)], &dir).into_iter().map(|x| x.1).collect();
        std::fs::remove_dir_all(&dir).unwrap();
        all
    }

    #[test_case(&[("up", 8), ("down", 6)], &[("a", 8), ("b", 6)] => (vec!["up a.npy".to_string(), "down b.npy".into()], vec![]); "each of its own size")]
    #[test_case(&[("up", 8), ("down", 8)], &[("a", 8)] => (vec![], vec!["up".to_string(), "down".into()]); "two inputs of one size")]
    #[test_case(&[("up", 8)], &[("a", 8), ("b", 8)] => (vec![], vec!["up".to_string()]); "two files of one size")]
    #[test_case(&[("up", 8)], &[("a", 9)] => (vec![], vec!["up".to_string()]); "none of this size")]
    fn which_file_it_is(want: &[(&str, usize)], files: &[(&str, usize)]) -> (Vec<String>, Vec<String>) {
        let all = |x: &[(&str, usize)]| x.iter().map(|(n, s)| (n.to_string(), vec![*s])).collect::<Vec<_>>();
        let (known, open) = renamed(&all(want), &all(files));
        (known.into_iter().map(|(n, f)| format!("{n} {f}")).collect(), open)
    }

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3} f32 ^
  chip:pd1: pad x axis=t 3→4 → a : {t:3▹4/chip} f32  after(chip:ld1)
  return a
";

    #[test_case("x", &[1.0, 2.0, 3.0] => "[3]"; "as in the plan")]
    #[test_case("x", &[1.0, 2.0, 3.0, 0.0] => "[4]"; "with padding")]
    #[test_case("x", &[1.0, 2.0, 3.0, 4.0] => "the whole input `x` is larger than in the plan, and the cells after that are not all 0\n  given   [4]\n           ^\n  plan    [3]\n           ^"; "a number in the padding")]
    #[test_case("x", &[1.0, 2.0] => "the whole input `x` has another shape than in the plan\n  given   [2]\n           ^\n  plan    [3]\n           ^"; "too few")]
    #[test_case("y", &[1.0, 2.0, 3.0] => "the plan has no input `y`. It has `x`"; "another name")]
    #[test_case("x", &[1.0, 2.0, 0.1] => matches s if s.starts_with("the whole input `x`: ") && s.contains("f32"); "a number that the type does not have")]
    fn whole_inputs_in_memory(name: &str, cells: &[f64]) -> String {
        let system = System::parse("s", SYSTEM).unwrap();
        let all = BTreeMap::from([(name.to_string(), Tensor::new(vec![cells.len()], cells.to_vec()))]);
        let ty = system.program.instrs[0].instr.out.ty.clone();
        let block: Vec<_> = std::iter::once(0..3).collect();
        let i = Input { rank: 0, name: "x".into(), source: "x".into(), whole: ty.clone(), entry: vec![], ty, block: block.clone(), order: vec![vec![0]], said: true };
        let whole = Whole::new(Given::Tensors(&all), &system);
        let read = || whole.check().and_then(|()| whole.shape(&i)).and_then(|s| whole.block(&i, &s, &block).map(|_| s));
        read().map_or_else(|e| e.to_string(), |s| format!("{s:?}"))
    }

    #[test]
    fn axes_in_another_order() {
        let x = [0., 1., 2., 3., 4., 5.];
        assert_eq!(in_order(&x, &[0, 1], &[3, 2]), x);
        assert_eq!(in_order(&x, &[1, 0], &[2, 3]), [0., 2., 4., 1., 3., 5.]);
        // 2 × 1 × 3 cells, whose axes are the last, the first and the second
        assert_eq!(in_order(&x, &[2, 0, 1], &[1, 3, 2]), [0., 3., 1., 4., 2., 5.]);
    }
}
