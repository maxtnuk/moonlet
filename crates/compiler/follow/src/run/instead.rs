//! An exchange of the system that a run does with one of another kind, with the same values.
//!
//! ```text
//! the system   all_reduce y.p            the run   all_gather y.p, and a sum of the parts
//! the system   all_gather x              the run   all_reduce of x among zeros
//! the system   all_to_all x              the run   all_gather x, or all_reduce of x among zeros, and each rank reads its piece
//! ```
//!
//! Only that is compared here: the same ranks, the same pieces, and one call for one line. The first one is right only once the parts are
//! added up. Until then the line is taken as done, and if a rank never does it, the call is judged as any other at the end.
//!
//! If the parts go into something that is not understood here, such as `parts.roll(1, 0)`, they can still be added up in the end. Then the call is
//! no mistake for sure, and the cells of the result tell.

use moonlet::code;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::rc::Rc;
use crate::cells::number::is_whole;
use crate::compute::{Computer, Lost, Step};
use crate::compute::apart::{Place, Terms};
use crate::log::Tensor;
use crate::log::views::View;
use crate::piece::Piece;
use crate::run::{Run, State};
use crate::run::end::NAMED;
use crate::system::{Exchange, Moves};

const GATHERED: &str = "`all_gather` and a sum";

/// A gather of the parts of a sum.
pub(super) struct Pending {
    /// The first of `lines`, by which a [`Terms`] says which gather it is from.
    exchange: usize,
    lines: Vec<usize>,
    calls: Vec<(usize, usize)>,
    places: Vec<String>,
    pieces: Vec<Vec<Piece>>,
    /// The ranks that added up the parts.
    added: BTreeSet<usize>,
    /// What a rank did with the parts that is not understood here, and where.
    unknown: Option<(String, String)>,
}

/// What a rank did for a line of the system.
pub(super) struct Instead {
    pub(super) how: Cow<'static, str>,
    pub(super) exchanges: Vec<usize>,
    pub(super) rank: usize,
    /// The bytes that the rank gives, and those that it has afterwards. `None` for a type whose size is not known here.
    pub(super) in_run: Option<[usize; 2]>,
    pub(super) in_system: [usize; 2],
}

impl<'a> Run<'a> {
    /// The line of the system that exchanges this between these ranks and that none of them did.
    pub(super) fn line(&self, calls: &[(usize, usize)], fits: impl Fn(&Exchange) -> bool) -> Option<usize> {
        let ranks: BTreeSet<usize> = calls.iter().map(|c| c.0).collect();
        let group = |x: &Exchange| ranks.iter().all(|r| x.groups[*r].iter().copied().collect::<BTreeSet<_>>() == ranks);
        self.program.exchanges.iter().enumerate().position(|(k, x)| !x.padded && group(x) && fits(x) && ranks.iter().all(|r| !self.ranks[*r].done.contains(&k)))
    }

    pub(super) fn take(&mut self, calls: &[(usize, usize)], k: usize) {
        for (r, call) in calls {
            self.ranks[*r].done.insert(k);
            self.ranks[*r].did.insert(*call, k);
        }
    }

    /// `bytes`: what a rank gives, and what it has afterwards, if it gives so many bytes.
    pub(super) fn instead(&self, calls: &[(usize, usize)], k: usize, how: &'static str, bytes: impl Fn(usize) -> [usize; 2]) -> Vec<Instead> {
        let x = &self.program.exchanges[k];
        let in_system = [x.bytes, x.bytes * if x.moves == Moves::Gather { calls.len() } else { 1 }];
        calls.iter().map(|(r, call)| Instead { how: how.into(), exchanges: vec![k], rank: *r, in_run: self.ranks[*r].started[*call].bytes().map(&bytes), in_system }).collect()
    }

    /// One line for each kind, since a model has as many of them as layers.
    pub(super) fn other_kinds(&self) -> Vec<String> {
        let kind = |x: &Instead| (x.how.clone(), x.exchanges.len() > 1);
        let kinds: BTreeSet<(Cow<str>, bool)> = self.instead.iter().map(kind).collect();
        kinds.into_iter().map(|(how, several)| {
            let all = || self.instead.iter().filter(|x| x.how == how && several == (x.exchanges.len() > 1));
            let lines: BTreeSet<usize> = all().flat_map(|x| x.exchanges.iter().copied()).collect();
            let named: Vec<String> = lines.iter().take(NAMED).map(|k| code(&self.program.exchanges[*k].line)).collect();
            let more = if lines.len() > NAMED { format!(" and {} more", lines.len() - NAMED) } else { String::new() };
            let moves = self.program.exchanges[*lines.first().expect("one of them")].moves.name();
            let what = if lines.len() == 1 { format!("the `{moves}` {}", named[0]) } else { format!("{}{more}, each an `{moves}`", named.join(", ")) };
            // what a rank does in all these lines
            let of_rank = |r: usize| all().filter(|x| x.rank == r).try_fold([0; 4], |n, x| Some([n[0] + x.in_run?[0], n[1] + x.in_run?[1], n[2] + x.in_system[0], n[3] + x.in_system[1]]));
            let each: BTreeSet<Option<[usize; 4]>> = all().map(|x| of_rank(x.rank)).collect();
            let bytes = each.iter().max_by_key(|n| n.map(|n| n[1])).copied().flatten().filter(|_| !each.contains(&None)).map_or(String::new(), |[gives, gets, own, back]| {
                {
                let most = if each.len() > 1 { "at most " } else { "" };
                format!(" (a rank gives {most}{gives} bytes and gets {gets}; in the plan {own} and {back})")
            }
            });
            let whole = lines.iter().all(|k| is_whole(&self.program.whole.all()[self.program.exchanges[*k].of].elem));
            let digits = if several && !whole { ". The last digits can differ" } else { "" };
            format!("{how}, where the plan has {what}{bytes}{digits}")
        }).collect()
    }

    /// An `all_gather` of parts that the system adds up in an exchange. `false` if it is not that.
    pub(super) fn gather_terms(&mut self, calls: &[(usize, usize)], places: &[String], given: &[Vec<Piece>]) -> bool {
        let n = calls.len();
        let whole = |p: &Piece| {
            let parts = given.iter().map(|g| p.like(g, true)).collect::<Option<Vec<_>>>()?;
            Piece::reduced(&parts).ok()
        };
        let wholes: Vec<Piece> = if n < 2 { vec![] } else { given[0].iter().filter(|p| !p.sums.is_empty()).filter_map(whole).collect() };
        let pieces = |x: &Exchange| calls.iter().zip(given).all(|((r, _), g)| g.iter().any(|a| a.of == x.of && a.fixed == x.pieces[*r]));
        let same = |x: &Exchange, moves: Moves| x.moves == moves && wholes.iter().any(|p| p.of == x.of) && pieces(x);
        // if the system gathers this value too, the call is that gather
        if self.line(calls, |x| same(x, Moves::Gather)).is_some() {
            return false;
        }
        let lines = self.line(calls, |x| same(x, Moves::Reduce)).map(|k| vec![k]).or_else(|| self.lines_over(calls, |x| same(x, Moves::Reduce)));
        let Some(lines) = lines else { return false };
        let k = lines[0];
        self.take(calls, k);
        calls.iter().for_each(|(r, _)| self.ranks[*r].done.extend(&lines));
        self.pending.push(Pending { exchange: k, lines, calls: calls.to_vec(), places: places.to_vec(), pieces: given.to_vec(), added: BTreeSet::new(), unknown: None });
        self.finish_as(calls, |place, (j, t, targets)| {
            let terms = if targets > 1 { Some(Terms::one(k, n, &wholes, j)) } else { Terms::every(k, n, &wholes, &t.shape) };
            terms.map_or_else(|| State::Lost(Lost::new(false, format!("the shape {:?} of what is gathered", t.shape), place)), |t| State::Step(Step::Terms(t)))
        });
        true
    }

    /// A rank added up the parts of a sum that it gathered.
    pub(super) fn added(&mut self, r: usize, terms: &Terms) {
        self.pending.iter_mut().filter(|p| p.exchange == terms.exchange && p.calls.iter().any(|c| c.0 == r)).for_each(|p| { p.added.insert(r); });
    }

    /// A rank gave the parts of a sum to something of which it is not known what it makes of them.
    pub(super) fn parts_unknown(&mut self, r: usize, terms: &Terms, op: &str, place: &str) {
        let of = self.pending.iter_mut().filter(|p| p.exchange == terms.exchange && p.calls.iter().any(|c| c.0 == r));
        of.for_each(|p| _ = p.unknown.get_or_insert_with(|| (op.into(), place.into())));
    }

    /// `p = all_gather(x)` of the parts of a sum is the `all_reduce` of the system if every rank does `p.sum(0)` later. If one does not, it is
    /// compared as the gather that it is.
    pub(super) fn settle(&mut self) {
        for p in std::mem::take(&mut self.pending) {
            if p.calls.iter().all(|c| p.added.contains(&c.0)) && p.lines.len() > 1 {
                self.did_in_one(&p.calls, &p.lines, GATHERED);
                continue;
            }
            if p.calls.iter().all(|c| p.added.contains(&c.0)) {
                let more = self.instead(&p.calls, p.exchange, GATHERED, |n| [n, n * p.calls.len()]);
                self.instead.extend(more);
                continue;
            }
            if let Some((op, at)) = &p.unknown {
                let text = format!("`all_gather` of {}, whose parts go into `{op}` at {at}, which is not understood here", self.program.name(&p.pieces[0][0]));
                p.calls.iter().zip(&p.places).for_each(|(c, place)| self.say_of_value(false, c.0, place, text.clone()));
                continue;
            }
            for (r, call) in &p.calls {
                p.lines.iter().for_each(|k| _ = self.ranks[*r].done.remove(k));
                self.ranks[*r].did.remove(call);
            }
            let all = p.pieces[0].clone();
            self.compare(&p.calls, &p.places, Moves::Gather, &all, &p.pieces);
        }
    }

    /// An `all_reduce` of pieces that each have their place among zeros. `false` if it is no gather of the system.
    pub(super) fn reduce_placed(&mut self, calls: &[(usize, usize)]) -> bool {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        if of(&calls[0]).reduce.as_deref() != Some("sum") {
            return false;
        }
        let placed = |c| if let Some(Step::Placed(p)) = &of(c).step { Some(&p.all) } else { None };
        let Some(all) = calls.iter().map(placed).collect::<Option<Vec<_>>>() else { return false };
        let mut found: Option<(usize, Vec<Piece>)> = None;
        for first in all[0] {
            let same = |p: &&Place| p.whole == first.whole && p.digit == first.digit;
            let Some(each) = all.iter().map(|x| x.iter().find(same)).collect::<Option<Vec<_>>>() else { continue };
            let numbers: BTreeSet<usize> = each.iter().map(|p| p.number).collect();
            if numbers.len() != calls.len() || numbers.len() != first.digit.count {
                continue;
            }
            let pieces = |x: &Exchange| calls.iter().zip(&each).all(|((r, _), p)| p.own.fixed == x.pieces[*r]);
            match &mut found {
                Some((_, wholes)) => wholes.push(first.whole.clone()),
                None => found = self.line(calls, |x| x.moves.alike(Moves::Gather) && x.of == first.whole.of && pieces(x)).map(|k| (k, vec![first.whole.clone()])),
            }
        }
        let Some((k, wholes)) = found else { return false };
        self.take(calls, k);
        let more = self.instead(calls, k, "`all_reduce` of pieces among zeros", |n| [n, n]);
        self.instead.extend(more);
        let all = self.program.alike(wholes);
        self.finish_as(calls, |_, _| State::Is(all.clone()));
        true
    }

    /// An `all_gather` for an `all_to_all` of the system. `false` if there is none.
    pub(super) fn gather_for_swap(&mut self, calls: &[(usize, usize)], given: &[Vec<Piece>]) -> bool {
        let pieces = |x: &Exchange| calls.iter().zip(given).all(|((r, _), g)| g.iter().any(|p| p.of == x.of && p.fixed == x.pieces[*r]));
        let Some(k) = self.line(calls, |x| x.moves == Moves::Swap && pieces(x)) else { return false };
        self.take(calls, k);
        let more = self.instead(calls, k, "`all_gather`", |n| [n, n * calls.len()]);
        self.instead.extend(more);
        true
    }

    /// The first tensor of a memory, which was 0 before, after `x` was written to this view of it.
    pub(super) fn placed_in(&self, r: usize, first: &Rc<Tensor>, view: &View, x: &[Piece]) -> Option<Step> {
        let rank = &self.ranks[r];
        let get = |t: &Tensor| rank.read(t, "", self.program, crate::system::chains::Reader::Other);
        let step = |t: &Tensor| rank.step(t);
        let computer = Computer { program: self.program, call: &view.call, rank: rank.log.rank, get: &get, step: &step, weighs: false };
        let outs: Vec<&Tensor> = view.outs.iter().map(|t| &**t).collect();
        computer.is_zero(first).then(|| computer.written_to(x, &outs, view.which))?
    }
}
