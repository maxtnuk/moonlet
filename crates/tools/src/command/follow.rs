//! `moonlet follow`.

use crate::error::Error;
use crate::trial::format;
use super::args;
use crate::{or_print, read};
use moonlet::verify::verify_system;
use moonlet::System;
use moonlet_follow::{follow, inputs, Answer, Finding, Input};
use moonlet_runtime::{input, npy, whole_shape, Tensor};
use std::collections::BTreeSet;
use std::path::Path;

/// The end of the names of the logs: `rank0.log`.
const LOG: &str = ".log";

pub fn run() -> Result<bool, Error> {
    let a = args(&["--inputs"])?;
    let [file, folder] = &a.rest[..] else { return Err(Error::Usage) };
    let Some(system) = or_print(System::parse(file, &read(Path::new(file))?).map_err(Error::from)) else { return Ok(false) };
    let broken = verify_system(&system)?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {} violations, so its types say nothing. The first is {first}", broken.len());
        return Ok(false);
    }
    let (logs, known) = (logs(Path::new(folder))?, moonlet::ops::known());
    let mut answer = follow(&system, &logs, &known);
    let whole = a.named.get("--inputs").map(Path::new);
    let named = if answer.is_ok() { inputs(&system, &logs, &known).expect("they were followed") } else { vec![] };
    if let (Some(whole), Ok(before)) = (whole, &mut answer) {
        let wrong = named.iter().map(|i| cells(i, whole, Path::new(folder))).filter_map(Result::transpose).collect::<Result<Vec<_>, _>>()?;
        *before = with(std::mem::replace(before, Answer::Matches(vec![])), wrong);
    }
    let all = |found: Vec<Finding>| found.iter().map(|f| f.to_string()).collect::<Vec<_>>();
    let note = |n: &String| format!("note: {n}");
    let taken = if whole.is_none() { taken(&named) } else { None };
    let (first, says) = match answer {
        Ok(Answer::Matches(notes)) => {
            let first = match (whole, &taken) {
                (Some(_), _) => "matches",
                (None, None) => "matches, if the inputs have the cells that the run says",
                (None, Some(_)) => "matches, if the inputs have the cells that the system says",
            };
            (first, taken.iter().chain(&notes).map(note).collect())
        }
        Ok(Answer::Different(found)) => ("different", all(found)),
        Ok(Answer::LooksEqual(found)) => {
            let first = "looks equal, for a few random inputs, which is no proof: a very small eps would not show";
            (first, all(found).into_iter().chain(taken.iter().map(note)).collect())
        }
        Ok(Answer::Unclear(found)) => ("unclear", all(found)),
        Err(e) => ("unclear", vec![e.to_string()]),
    };
    println!("{first}");
    says.iter().for_each(|s| println!("  {s}"));
    Ok(first.starts_with("matches"))
}

/// So many inputs are named in the note.
const NAMED: usize = 5;

/// What is said if the log leaves open which cells some of the inputs have.
fn taken(inputs: &[Input]) -> Option<String> {
    let open: BTreeSet<&str> = inputs.iter().filter(|i| !i.said).map(|i| i.name.as_str()).collect();
    let more = if open.len() > NAMED { format!(" and {} more", open.len() - NAMED) } else { String::new() };
    let names = open.iter().take(NAMED).copied().collect::<Vec<_>>().join(", ");
    (!open.is_empty()).then(|| format!("the run does not say which cells of {names}{more} each rank has, and they are taken for those of the system. --inputs compares them"))
}

/// An answer, with what was found about the cells of the inputs.
fn with(answer: Answer, cells: Vec<Finding>) -> Answer {
    let before = match answer {
        Answer::Matches(_) if !cells.is_empty() => vec![],
        Answer::LooksEqual(found) if !cells.is_empty() => found,
        Answer::Different(found) | Answer::Unclear(found) => found,
        matches => return matches,
    };
    // what is sure comes first
    let (sure, unsure): (Vec<_>, Vec<_>) = cells.into_iter().chain(before).partition(|f| f.sure);
    let different = !sure.is_empty();
    let all = [sure, unsure].concat();
    if different { Answer::Different(all) } else { Answer::Unclear(all) }
}

/// Compares the cells that a rank had with those of the file of the whole input. They must be equal, also in the last digit.
fn cells(i: &Input, whole: &Path, logs: &Path) -> Result<Option<Finding>, Error> {
    let finding = |sure, text| Ok(Some(Finding { sure, ranks: vec![i.rank], place: String::new(), text }));
    let had = logs.join(format!("rank{}.{}.npy", i.rank, i.name));
    if !had.exists() {
        return finding(false, format!("did not write the cells of {}. Log(folder, cells=True) does that", i.name));
    }
    let format = format(&i.ty)?;
    let sizes: Vec<usize> = i.block.iter().map(|r| r.len()).collect();
    let had = npy::read(&had, &i.order.iter().map(|k| sizes[*k]).collect::<Vec<_>>(), &format)?;
    let file = input(whole, &i.name);
    let want = npy::read_block(&file, &whole_shape(&i.ty)?, &i.block, &format)?;
    let had = in_order(&had, &i.order, &sizes);
    let differ: Vec<usize> = (0..had.len()).filter(|k| had[*k] != want.data()[*k] && !(had[*k].is_nan() && want.data()[*k].is_nan())).collect();
    let Some(first) = differ.first() else { return Ok(None) };
    let mut rest = *first;
    let mut at: Vec<String> = i.block.iter().zip(&i.ty.axes).rev().map(|(r, a)| {
        let k = rest % r.len();
        rest /= r.len();
        format!("{} {}", a.name, r.start + k)
    }).collect();
    at.reverse();
    let text = format!("{} of {} cells of {} are not those of {}: at [{}] {} and not {}", differ.len(), had.len(), i.name, file.display(), at.join(", "), had[*first], want.data()[*first]);
    finding(true, text)
}

/// The cells of a tensor in the order of axes that has these `sizes`; `order` says which of them each axis of the tensor is.
fn in_order(x: &Tensor, order: &[usize], sizes: &[usize]) -> Vec<f64> {
    let mut steps = vec![0; sizes.len()];
    let mut step = 1;
    for (k, n) in order.iter().zip(x.shape()).rev() {
        steps[*k] = step;
        step *= n;
    }
    (0..x.data().len()).map(|cell| {
        let (mut rest, mut from) = (cell, 0);
        for (n, step) in sizes.iter().zip(&steps).rev() {
            from += rest % n * step;
            rest /= n;
        }
        x.data()[from]
    }).collect()
}

/// Name and text of every log in a folder.
fn logs(folder: &Path) -> Result<Vec<(String, String)>, Error> {
    let mut all = vec![];
    for entry in std::fs::read_dir(folder).map_err(Error::io(folder))? {
        let path = entry.map_err(Error::io(folder))?.path();
        if path.to_string_lossy().ends_with(LOG) {
            all.push((path.display().to_string(), read(&path)?));
        }
    }
    if all.is_empty() { Err(Error::NoLogs { folder: folder.into() }) } else { Ok(all) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_in_another_order() {
        let x = Tensor::new(vec![3, 2], vec![0., 1., 2., 3., 4., 5.]);
        assert_eq!(in_order(&x, &[0, 1], &[3, 2]), x.data());
        assert_eq!(in_order(&x, &[1, 0], &[2, 3]), [0., 2., 4., 1., 3., 5.]);
        let y = Tensor::new(vec![2, 1, 3], vec![0., 1., 2., 3., 4., 5.]);
        // its axes are the last, the first and the second
        assert_eq!(in_order(&y, &[2, 0, 1], &[1, 3, 2]), [0., 3., 1., 4., 2., 5.]);
    }

    #[test]
    fn what_is_said_together() {
        let f = |sure, text: &str| Finding { sure, ranks: vec![0], place: String::new(), text: text.into() };
        assert_eq!(with(Answer::Matches(vec!["n".into()]), vec![]), Answer::Matches(vec!["n".into()]));
        assert_eq!(with(Answer::Matches(vec![]), vec![f(false, "a")]), Answer::Unclear(vec![f(false, "a")]));
        assert_eq!(with(Answer::Unclear(vec![f(false, "a")]), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        let equal = || Answer::LooksEqual(vec![f(false, "a")]);
        assert_eq!(with(equal(), vec![]), equal());
        assert_eq!(with(equal(), vec![f(false, "b")]), Answer::Unclear(vec![f(false, "b"), f(false, "a")]));
        assert_eq!(with(equal(), vec![f(true, "b")]), Answer::Different(vec![f(true, "b"), f(false, "a")]));
        assert_eq!(with(Answer::Different(vec![f(true, "a")]), vec![f(false, "b")]), Answer::Different(vec![f(true, "a"), f(false, "b")]));
    }
}
