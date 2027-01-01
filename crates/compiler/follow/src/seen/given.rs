//! Which cells the inputs of the ranks are, as far as the logs say it.
//!
//! ```text
//! rank 0: input w %0:float32[4,2] at [0,0]
//! rank 1: input w %0:float32[4,2] at [4,0]      w has 8 rows, and rank 1 the last 4 of them
//! rank 1: input w %0:float32[4,2]               nothing says which rows these are
//! ```

use moonlet::codes;
use std::collections::{BTreeMap, HashMap};
use crate::log::{Event, Joined, Log, Tensor};
use crate::piece::Piece;
use crate::ranks;
use crate::seen::value::{Basis, Place, Values};
use crate::seen::Found;

/// Whether two ranks have the same cells in an input that both saved. `None` if they did not save it.
pub type Saved<'a> = &'a dyn Fn(&str, usize, usize) -> Option<bool>;

/// What a line about an input says, on one rank.
struct Line<'a> {
    rank: usize,
    tensor: &'a Tensor,
    start: Option<&'a [usize]>,
    whole: Option<&'a [usize]>,
    axes: Option<&'a [Joined]>,
}

#[derive(Default)]
pub(super) struct Given {
    /// By rank, name, and how often the rank named an input so before.
    pub(super) pieces: HashMap<(usize, String, usize), Piece>,
    pub(super) unsaid: Vec<String>,
    /// With the name of the input.
    pub(super) found: Vec<(String, Found)>,
    /// The inputs without a start, by the ranks that do not say it.
    open: BTreeMap<String, Vec<String>>,
}

/// So many inputs are named in one sentence: a model can have hundreds.
pub(super) const NAMED: usize = 5;

/// The shape of the smallest tensor of which these are pieces of one size that leave nothing out.
fn smallest(lines: &[Line]) -> Option<Vec<usize>> {
    let shape = &lines[0].tensor.shape;
    if lines.iter().any(|l| l.tensor.shape != *shape) {
        return None;
    }
    let along = |(k, n): (usize, &usize)| {
        let mut starts = lines.iter().map(|l| l.start?.get(k).copied()).collect::<Option<Vec<_>>>()?;
        starts.sort_unstable();
        starts.dedup();
        starts.iter().enumerate().all(|(j, s)| *s == j * n).then_some(starts.len() * n)
    };
    shape.iter().enumerate().map(along).collect()
}

/// The piece of the value that has the whole tensor. `None` if it is not a whole number of such pieces away from its start.
fn cut_out(whole: Piece, line: &Line) -> Option<Piece> {
    let starts = line.start?;
    (starts.len() == whole.dims.len()).then_some(())?;
    line.tensor.shape.iter().zip(starts).enumerate().try_fold(whole, |p, (k, (n, s))| p.taken(k, *s, *n, true))
}

impl Given {
    pub(super) fn of(logs: &[Log], values: &mut Values, saved: Saved) -> Given {
        let mut all: BTreeMap<(&str, usize), Vec<Line>> = BTreeMap::new();
        for log in logs {
            let mut before: HashMap<&str, usize> = HashMap::new();
            for e in &log.events {
                let Event::Input { name, tensor, start, whole, axes } = e else { continue };
                let nth = before.entry(name).or_default();
                all.entry((name, *nth)).or_default().push(Line { rank: log.rank, tensor, start: start.as_deref(), whole: whole.as_deref(), axes: axes.as_deref() });
                *nth += 1;
            }
        }
        let mut given = Given::default();
        for ((name, nth), lines) in &all {
            // the file has the cells of only one of several tensors with this name
            let once = !all.contains_key(&(*name, 1));
            let saved = |a: usize, b: usize| if once { saved(name, a, b) } else { None };
            let without_start = lines.iter().any(|l| l.start.is_none());
            let why = if without_start { format!("no input says it: `rec.input(\"{name}\", …, start=, whole=)`") } else { format!("the recording does not make clear which cells of `{name}` the ranks have") };
            let placed = given.placed(values, name, *nth, lines, &saved, logs.len() == 1);
            for (l, p) in lines.iter().zip(placed) {
                let piece = p.unwrap_or_else(|| {
                    let twin = lines.iter().map(|x| x.rank).find(|r| *r < l.rank && saved(*r, l.rank) == Some(true));
                    let shared = twin.is_some() || lines.iter().any(|x| x.rank > l.rank && saved(l.rank, x.rank) == Some(true));
                    let key = format!("{name} {nth} of rank {} {} {:?}", twin.unwrap_or(l.rank), l.tensor.dtype, l.tensor.shape);
                    values.input(key, &l.tensor.shape, shown(name, l), Place::Unknown(why.clone()), shared.then(|| (Basis::Saved, name.to_string())))
                });
                given.pieces.insert((l.rank, name.to_string(), *nth), piece);
            }
        }
        for (ranks, names) in &given.open {
            let more = if names.len() > NAMED { format!(" and {} more", names.len() - NAMED) } else { String::new() };
            let names = codes(names.iter().take(NAMED));
            given.unsaid.push(format!("which cells of {names}{more} rank {ranks} has: `rec.input(…, start=, whole=)` says it"));
        }
        given
    }

    /// For each line its piece, if that is known.
    fn placed(&mut self, values: &mut Values, name: &str, nth: usize, lines: &[Line], saved: &dyn Fn(usize, usize) -> Option<bool>, single: bool) -> Vec<Option<Piece>> {
        let nobody = lines.iter().map(|_| None).collect();
        let first = &lines[0];
        if single && first.start.is_none() {
            return vec![Some(values.input(format!("{name} {nth} {} {:?}", first.tensor.dtype, first.tensor.shape), &first.tensor.shape, shown(name, first), Place::Known, None))];
        }
        let without: Vec<usize> = lines.iter().filter(|l| l.start.is_none()).map(|l| l.rank).collect();
        if !without.is_empty() {
            self.open.entry(ranks::listed(&without, " ")).or_default().push(name.to_string());
            return nobody;
        }
        for (k, a) in lines.iter().enumerate() {
            let same = |b: &&Line| b.start == a.start && b.tensor.shape == a.tensor.shape && saved(a.rank, b.rank) == Some(false);
            if let Some(b) = lines[k + 1..].iter().find(same) {
                let text = format!("the recording says that both have the cells of `{name}` from {:?} on, and the saved cells are not the same", a.start.unwrap_or_default());
                self.found.push((name.to_string(), Found { ranks: vec![a.rank, b.rank], place: String::new(), text, given: None, steps: vec![] }));
                return nobody;
            }
        }
        let said = lines.iter().find_map(|l| l.whole);
        let whole = if said.is_some() { said.filter(|w| lines.iter().all(|l| l.whole.is_none_or(|x| x == *w))).map(<[usize]>::to_vec) } else { smallest(lines) };
        let Some(whole) = whole.filter(|_| lines.iter().all(|l| l.tensor.dtype == first.tensor.dtype)) else {
            self.unsaid.push(format!("what the whole `{name}` is, of which the ranks have pieces of several sizes, or with cells between them"));
            return nobody;
        };
        if said.is_none() {
            self.unsaid.push(format!("how large `{name}` is: taken for {whole:?}, which all ranks have together"));
        }
        let basis = (lines.len() > 1).then(|| (Basis::Said, name.to_string()));
        let all = values.input(format!("{name} {nth} {} {whole:?}", first.tensor.dtype), &whole, shown(name, first), Place::Known, basis);
        let pieces: Vec<Option<Piece>> = lines.iter().map(|l| cut_out(all.clone(), l)).collect();
        if pieces.iter().any(Option::is_none) {
            self.unsaid.push(format!("which cells of `{name}` the ranks have: the pieces are not all of one size, which is not followed here yet"));
            return nobody;
        }
        values.divided(all.of, &first.tensor.shape);
        pieces
    }
}

fn shown(name: &str, line: &Line) -> impl Fn(usize) -> String {
    let axes: Vec<String> = line.axes.unwrap_or_default().iter().map(|a| a.join("·")).collect();
    let name = name.to_string();
    move |k| axes.get(k).cloned().unwrap_or_else(|| format!("{name}.{k}"))
}
