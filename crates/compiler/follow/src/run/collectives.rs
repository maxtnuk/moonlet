//! Calls that need several ranks: who meets whom, what each gets, and which line of the system it is.

use moonlet::counted;
use std::collections::BTreeSet;
use std::rc::Rc;
use crate::cells::number::{elem, is_whole};
use crate::compute::{Known, Lost, Proof, Step};
use crate::log::{Arg, Call, Tensor};
use crate::message::Message;
use crate::piece::{Piece, Unreduced};
use crate::ranks;
use crate::replay::Node;
use crate::run::{Begun, Moved, Run, Started, State};
use crate::run::found::Kind;
use crate::run::steps::{Does, Met};
use crate::run::uneven::Alike;
use crate::system::{Exchange, Moves, Program};
use crate::system::chains::Reader;

impl Call {
    pub(crate) fn tensors(&self, arg: &str) -> Vec<Rc<Tensor>> {
        self.arg(arg).tensors().into_iter().map(|(t, _)| t.clone()).collect()
    }

    /// What a collective is, what it sends, and the tensors that it writes to, if they are among its arguments.
    pub(crate) fn collective(&self) -> Option<(Moves, Rc<Tensor>, Vec<Rc<Tensor>>)> {
        // an option that is not known could change what it does
        if *self.arg("config") != Arg::None {
            return None;
        }
        let (moves, sent, targets) = match self.op.as_str() {
            "c10d::allreduce_" if *self.arg("sparse_indices") == Arg::None => (Moves::Reduce, "tensors", self.tensors("tensors")),
            "c10d::allgather_" => (Moves::Gather, "input_tensors", self.tensors("output_tensors")),
            "c10d::_allgather_base_" => (Moves::Gather, "input_tensor", self.tensors("output_tensor")),
            "_c10d_functional::all_reduce" => (Moves::Reduce, "input", vec![]),
            "_c10d_functional::all_reduce_" => (Moves::Reduce, "input", self.tensors("input")),
            "_c10d_functional::all_gather_into_tensor" => (Moves::Gather, "input", vec![]),
            _ => return None,
        };
        let [sent] = &self.tensors(sent)[..] else { return None };
        Some((moves, sent.clone(), targets))
    }
}

impl<'a> Run<'a> {
    pub(super) fn begin(&mut self, r: usize, Begun { work, call, group, reduce, strides }: Begun) {
        let rank = &mut self.ranks[r];
        call.args.iter().flat_map(|(_, a)| a.tensors()).for_each(|(t, _)| rank.sends_part(t));
        let k = rank.started.len();
        let number = rank.met.get(&group).copied().unwrap_or(0);
        let mut s = Started { work, group: group.clone(), number, reduce, strides, moves: None, sent: None, spread: None, root: None, scatter: None, given: Err(Lost::new(false, "", &call.place)), step: None, node: None, targets: vec![], made: None, nodes: vec![], waited: false, single: false, asked: None, call };
        if let Some((moves, sent, targets)) = s.call.collective() {
            s.given = rank.read(&sent, &s.call.place, self.program, Reader::Exchange(moves));
            s.step = rank.step(&sent);
            s.node = self.node_of(r, &sent);
            (s.moves, s.sent, s.targets) = (Some(moves), Some(sent), targets);
        } else if let Some((how, sent, targets)) = s.call.spread() {
            s.spread = self.spread(r, how, sent, group.ranks.len(), &s.call.place);
            s.given = s.spread.as_ref().map_or_else(|| Err(Lost::new(false, "", &s.call.place)), |x| x.first());
            s.targets = targets;
        } else if let Some(root) = s.call.root() {
            s.given = rank.read(&root.sent, &s.call.place, self.program, Reader::Other);
            s.targets = if s.call.op == "c10d::broadcast_" { vec![root.sent.clone()] } else { vec![] };
            s.node = self.node_of(r, &root.sent);
            s.root = Some(root);
        } else if let Some((number, sent, target)) = s.call.scatter() {
            s.scatter = Some(self.scatter(r, number, sent, &s.call.place));
            s.targets = vec![target];
        } else if s.call.op != "c10d::send" {
            if let [sent] = &s.call.tensors("input_tensors")[..] {
                s.given = rank.read(sent, &s.call.place, self.program, Reader::Other);
            }
            // a call that is not known here could write to any of its tensors
            s.targets = s.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone()).collect();
        }
        for (t, _) in s.call.args.iter().flat_map(|(_, a)| a.tensors()) {
            self.needs_an_order(r, t, &format!("the `{}`", s.name()), &s.call.place);
        }
        let kept = if self.inside_of(r).is_none() { self.kept(r, &s) } else { None };
        let operands = s.call.args.iter().flat_map(|(_, a)| a.tensors());
        let terms: Vec<_> = operands.filter_map(|(t, _)| if let Some(Step::Terms(terms)) = self.ranks[r].step(t) { Some(terms) } else { None }).collect();
        terms.iter().filter(|_| kept.is_none()).for_each(|x| self.parts_unknown(r, x, &s.call.op, &s.call.place));
        if let Some(e) = self.inside_of(r) {
            s.spread.iter_mut().for_each(|x| x.lose(&e));
            s.scatter = None;
            (s.given, s.step, s.node) = (Err(e), None, None);
        }
        let message = s.message();
        if let (Some((sends, ..)), [t]) = (message, &s.call.tensors("tensors")[..]) {
            (s.moves, s.sent) = (Some(Moves::Send), Some(t.clone()));
            if sends {
                s.given = self.ranks[r].read(t, &s.call.place, self.program, Reader::Other);
                s.node = self.node_of(r, t);
                // whether it has to wait for the other one depends on the library
                s.made = Some(vec![]);
            }
        }
        let rank = &mut self.ranks[r];
        for t in &s.targets {
            rank.write(t, State::Waiting(k), &s.call.place);
        }
        let (alone, place) = (s.is_message(), s.call.place.clone());
        let (known, text) = (s.moves.is_some(), format!("`{}` is not understood here", s.name()));
        rank.works.entry(work).or_insert(k);
        if !alone {
            *rank.met.entry(group.clone()).or_default() += 1;
        }
        rank.started.push(s);
        if let Some(kept) = kept {
            return self.give_back(r, k, kept);
        }
        if alone && known {
            return self.message(r, k);
        }
        if alone {
            self.say(false, r, &place, text);
            return self.finish(&[(r, k)], |place, _| Err(Lost { told: true, ..Lost::new(false, "a message", place) }));
        }
        let came = self.came.entry((group.clone(), number)).or_default();
        came.push((r, k));
        if came.len() == group.ranks.len() {
            let mut calls = came.clone();
            // in the order of the group
            calls.sort_by_key(|(r, _)| group.ranks.iter().position(|x| x == r));
            self.meet(&calls);
        }
    }

    fn meet(&mut self, calls: &[(usize, usize)]) {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let first = of(&calls[0]);
        let places: Vec<String> = calls.iter().map(|c| of(c).call.place.clone()).collect();
        let kind = |s: &Started| (s.moves, s.reduce.clone(), s.sent.as_ref().map(|t| (t.shape.clone(), t.dtype.clone())), if s.moves.is_some() { "" } else if s.root.is_some() { "broadcast" } else { &s.call.op }.to_string());
        if calls.iter().any(|c| kind(of(c)) != kind(first)) {
            return self.do_not_fit(calls);
        }
        if first.spread.is_some() && self.meet_spread(calls, &places) {
            return self.say_scrambled(calls, &places);
        }
        if self.meet_broadcast(calls, &places) || self.meet_scatter(calls, &places) {
            return self.say_scrambled(calls, &places);
        }
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let first = of(&calls[0]);
        let Some(moves) = first.moves else {
            // a barrier moves nothing, and every rank waits for all others in the same place
            if first.call.op != "c10d::barrier" {
                let text = format!("`{}` is not understood here", first.name());
                calls.iter().zip(&places).for_each(|(c, place)| self.say(false, c.0, place, text.clone()));
            }
            return self.finish(calls, |place, _| Err(told(place)));
        };
        // PyTorch refuses this, but the line of the call is there by then
        if let Some(s) = calls.iter().map(of).find(|s| moves == Moves::Gather && s.targets.len() > calls.len()) {
            let text = format!("`{}` over {}, with {} for the pieces", s.name(), counted(calls.len(), "rank"), counted(s.targets.len(), "tensor"));
            calls.iter().zip(&places).for_each(|(c, place)| self.say(false, c.0, place, text.clone()));
            return self.finish(calls, |place, _| Err(told(place)));
        }
        self.say_scrambled(calls, &places);
        if moves == Moves::Gather && self.gather_rows(calls, &places) {
            return;
        }
        let rows = self.rows_alike(calls, moves);
        for ((r, k), pieces) in calls.iter().zip(rows.iter().flat_map(|x| &x.pieces)) {
            self.ranks[*r].started[*k].given = Ok(pieces.clone());
        }
        if moves == Moves::Reduce && self.reduce_placed(calls) {
            return;
        }
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        if calls.iter().any(|c| of(c).given.is_err()) {
            return self.give_unknown(calls, moves);
        }
        let pieces: Vec<Vec<Piece>> = calls.iter().map(|c| of(c).given.clone().expect("no error")).collect();
        if moves == Moves::Gather && rows.is_none() && self.gather_terms(calls, &places, &pieces) {
            return;
        }
        // what is done to all rows alike is done to the whole value
        let given = rows.as_ref().map_or_else(|| pieces.clone(), |x| x.wholes.clone());
        let s = &self.ranks[calls[0].0].started[calls[0].1];
        // a mean is the sum with a factor, and the program can multiply by the number of ranks later
        let mean = rows.is_none() && s.reduce.as_deref() == Some("avg") && s.sent.as_ref().is_some_and(|t| !is_whole(elem(&t.dtype)));
        let result = match moves {
            Moves::Reduce => self.reduce(if mean { Some("sum") } else { s.reduce.as_deref() }, &given),
            Moves::Gather | Moves::Swap | Moves::Send => Ok(given[0].iter().filter(|p| given.iter().all(|g| p.like(g, false).is_some())).cloned().collect::<Vec<Piece>>()),
        };
        let all = match result {
            Ok(all) if !all.is_empty() => all,
            result => return self.give_no_value(calls, &places, moves, &given, result.err().flatten()),
        };
        self.compare(calls, &places, moves, &all, &pieces);
        let known = |all: Vec<Piece>| rows.as_ref().map_or_else(|| Ok(all.clone()).into(), |r| r.of(all.clone()));
        match moves {
            Moves::Reduce if mean => {
                let (program, by) = (self.program, 1.0 / calls.len() as f64);
                self.finish_as(calls, |place, (_, t, _)| program.scaled(&all, by, elem(&t.dtype), place).into());
            }
            Moves::Reduce => self.finish_as(calls, |_, _| known(all.clone())),
            Moves::Gather | Moves::Swap | Moves::Send => {
                let program = self.program;
                self.finish_as(calls, |place, (k, t, n)| {
                    // one tensor for each rank, or one for all
                    if n > 1 || given.len() == 1 && t.shape == given[0][0].shape() {
                        return known(given[k].clone());
                    }
                    gathered(program, &given, rows.as_ref(), place, t).map_or_else(|e| Err(e).into(), &known)
                });
            }
        }
    }

    fn do_not_fit(&mut self, calls: &[(usize, usize)]) {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let first = of(&calls[0]);
        let each: Vec<String> = calls.iter().map(|c| format!("rank {} has {} at {}", c.0, self.describe(of(c)), of(c).call.place)).collect();
        let text = format!("calls that do not fit met, number {} of group {}: {}", first.number, first.group.name, each.join(", "));
        // a list with a place for each piece can have places of several sizes. NCCL does this, and gloo fails
        let shapes = |all: &[Rc<Tensor>]| all.iter().map(|t| (t.shape.clone(), t.dtype.clone())).collect::<Vec<_>>();
        let sent: Vec<Rc<Tensor>> = calls.iter().filter_map(|c| of(c).sent.clone()).collect();
        let uneven = calls.iter().all(|c| of(c).moves == Some(Moves::Gather) && shapes(&of(c).targets) == shapes(&sent));
        calls.iter().for_each(|c| self.say(!uneven, c.0, "", text.clone()));
        self.finish(calls, |place, _| Err(told(place)));
    }

    /// Says what is wrong, or not known, if it is not known what some ranks give.
    fn give_unknown(&mut self, calls: &[(usize, usize)], moves: Moves) {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let all: Vec<_> = calls.iter().filter_map(|c| Some((c.0, of(c).call.place.clone(), of(c).given.clone().err()?))).collect();
        // if every rank adds it, it is there several times. If one does, only the cells can tell
        let by_one = moves == Moves::Reduce && calls.len() > 1 && all.iter().filter(|x| x.2.adds.is_some()).count() == 1;
        let sum = moves == Moves::Reduce && calls.iter().all(|c| of(c).reduce.as_deref() == Some("sum"));
        // the sum itself is sent, and this is all of it
        let direct = |c: &(usize, usize)| of(c).given.as_ref().err().and_then(|e| e.adds.as_ref()).filter(|a| a.made.is_some() && a.made == of(c).sent.as_ref().map(|t| t.id) && a.parts == calls.len());
        let added = direct(&calls[0]).filter(|a| sum && calls.len() > 1 && calls.iter().all(|c| direct(c).is_some_and(|b| (&b.name, b.later) == (&a.name, a.later)))).cloned();
        let twice = added.as_ref().map(|a| format!("adds {} {} times", a.name, calls.len()));
        let rows = |c: &&(usize, usize)| matches!((&of(c).step, &of(c).sent), (Some(Step::Rows(rows)), Some(t)) if sum && rows.is_added_up(self.program, &t.dtype));
        let looked: Vec<usize> = calls.iter().filter(rows).map(|c| c.0).collect();
        for (r, place, e) in all.into_iter().filter(|x| !x.2.told) {
            let seen = e.given_to(moves.name(), &place, twice.as_deref());
            let message = seen.message.clone();
            self.say_cause(if by_one && e.adds.is_some() { Proof::Missing } else { e.proof }, r, seen, &e);
            if let Some(a) = added.as_ref().filter(|a| a.later && !place.is_empty()) {
                self.repair(&message, &format!("add {} after the `{}` in {place}", a.name, moves.name()));
            }
            if looked.contains(&r) {
                self.repair(&message, &format!("before the `{}`, make the rows of these tokens 0. `no` is true for each token whose row is on another rank:\n        x.masked_fill(no[..., None], 0)", moves.name()));
            }
        }
        self.finish(calls, |place, _| Err(told(place)));
    }

    /// What the ranks give makes no value of the system together. `why` says it, if [`Self::reduce`] knows.
    fn give_no_value(&mut self, calls: &[(usize, usize)], places: &[String], moves: Moves, given: &[Vec<Piece>], why: Option<(Proof, String)>) {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let (first, ranks) = (of(&calls[0]), calls.iter().map(|c| c.0).collect::<Vec<_>>());
        let names: Vec<String> = given.iter().map(|g| self.program.name(&g[0])).collect();
        let one = names.iter().all(|n| *n == names[0]);
        let (proof, message) = why.map(|(proof, text)| (proof, Message::from(text))).unwrap_or_else(|| (Proof::Fact, {
            if one {
                let line = self.program.exchanges.iter().find(|x| x.moves == moves && given[0].iter().any(|g| g.of == x.of));
                let system = line.map_or(String::new(), |x| format!("; `{}` of the plan is over the ranks {}", x.line, ranks::group(&x.groups[ranks[0]])));
                format!("`{}` of {} over the ranks {}, which have different pieces of it{system}", moves.name(), names[0], ranks::group(&ranks)).into()
            } else {
                let each: Vec<String> = calls.iter().zip(&names).map(|(c, n)| format!("rank {} gives {n} at {}", c.0, of(c).call.place)).collect();
                Message::from(format!("number {} of group {} puts different values together: {}", first.number, first.group.name, each.join(", "))).note("the shapes are equal, so nothing fails")
            }
        }));
        // ranks with nothing but padding can give any of the last parts
        let padded = given.iter().flatten().flat_map(|p| p.sums.iter().flat_map(|s| s.keys())).any(|d| self.program.uneven.iter().any(|(u, _)| u.axis == d.axis));
        let sure = !padded && (one || !given.iter().flatten().any(|g| self.program.parted[g.of]));
        let kind = if proof == Proof::Off { Kind::Copies } else { Kind::Other };
        ranks.iter().zip(places).for_each(|(r, place)| self.say_kind(kind.clone(), proof.only_if(sure), *r, if one { place } else { "" }, message.clone()));
        self.finish(calls, |place, _| Err(told(place)));
    }

    /// What the ranks have after they added their parts. The error says why that is nothing of the system; `None` if they are different values.
    fn reduce(&self, how: Option<&str>, given: &[Vec<Piece>]) -> Result<Vec<Piece>, Option<(Proof, String)>> {
        let (mut all, mut why) = (vec![], None);
        for p in &given[0] {
            let Some(parts) = given.iter().map(|g| p.like(g, true)).collect::<Option<Vec<_>>>() else { continue };
            match Piece::reduced(&parts) {
                Ok(p) => all.push(p),
                Err(e) => _ = why.get_or_insert((p, e)),
            }
        }
        if let Some(p) = all.first() {
            let name = self.program.name(p);
            return match how {
                Some("sum") => Ok(all),
                Some(other) => Err(Some((Proof::Fact, format!("`all_reduce` computes `{other}`, and {name} is a sum")))),
                None => Err(Some((Proof::Fact, format!("`all_reduce`, but the recording does not say how it combines the parts of {name}")))),
            };
        }
        let n = given.len();
        Err(why.map(|(p, e)| {
            let name = self.program.name(p);
            match e {
                Unreduced::Whole => (Proof::Fact, format!("`all_reduce` of {name}, which every rank has whole, so it is counted {n} times")),
                // a program can divide by the number of copies, and then the cells of the results are right
                Unreduced::Twice => (Proof::Off, format!("`all_reduce` of {name} over ranks that have the same part of the sum, so it is counted several times")),
                Unreduced::Missing => (Proof::Fact, format!("`all_reduce` of {name} over ranks that have no complete share of the sum")),
                Unreduced::Other => (Proof::Fact, format!("`all_reduce` of different parts of {name}")),
            }
        }))
    }

    /// Whether the system has this exchange.
    pub(super) fn compare(&mut self, calls: &[(usize, usize)], places: &[String], moves: Moves, all: &[Piece], given: &[Vec<Piece>]) {
        let sorted = |v: &[usize]| v.iter().copied().collect::<BTreeSet<_>>();
        let (p, ranks) = (self.program, calls.iter().map(|c| c.0).collect::<Vec<_>>());
        let lines = || p.exchanges.iter().enumerate().filter(|(_, x)| x.moves == moves && !x.groups[ranks[0]].is_empty() && all.iter().any(|a| a.of == x.of));
        let open: Vec<(usize, &Exchange)> = lines().filter(|(k, _)| !self.ranks[ranks[0]].done.contains(k)).collect();
        let group = |x: &Exchange| ranks.iter().all(|r| sorted(&x.groups[*r]) == sorted(&ranks));
        let pieces = |x: &Exchange| ranks.iter().zip(given).all(|(r, g)| g.iter().any(|a| a.of == x.of && a.fixed == x.pieces[*r]));
        let line = open.iter().find(|(_, x)| group(x) && pieces(x)).or_else(|| open.iter().find(|(_, x)| group(x))).or(open.first());
        if moves == Moves::Gather && !line.is_some_and(|(_, x)| group(x) && pieces(x)) && self.gather_for_swap(calls, given) {
            return;
        }
        if moves == Moves::Reduce && lines().next().is_none() && self.reduce_of_sum(calls, all) {
            return;
        }
        let moved = if lines().next().is_none() { self.gather_of_same_cells(calls, moves, given) } else { None };
        let line = line.copied().or(moved);
        // the numbers can come after the exchange, and what comes then is compared. Two formulas can also be the same
        let later = |x: &Exchange| x.moves == moves && all.iter().any(|a| p.chains.alike(a.of, x.of) || p.look_equal(a.of, x.of) == Some(true)) && ranks.iter().zip(given).all(|(r, g)| g[0].fixed == x.pieces[*r]) && group(x);
        let later = if line.is_none() && lines().next().is_none() { p.exchanges.iter().enumerate().find(|(k, x)| later(x) && !self.ranks[ranks[0]].done.contains(k)) } else { None };
        // a value that is cut or joined can be this one in another form
        let parted = |x: &Exchange| all.iter().any(|a| (p.parted[a.of] || p.parted[x.of]) && p.look_equal(a.of, x.of) != Some(false));
        let row = |x: &Exchange| all.iter().any(|a| p.is_row_of(x.of, a.of));
        let guess = || p.exchanges.iter().enumerate().find(|(k, x)| x.moves == moves && group(x) && (parted(x) || row(x)) && !self.ranks[ranks[0]].done.contains(k));
        if later.is_none() && moved.is_none() && !line.is_some_and(|(_, x)| group(x) && pieces(x)) && let Some((k, x)) = guess() {
            let why = if parted(x) { "is made with `cut` or `join`" } else { "has the rows that an input says" };
            let text = format!("`{}` of {}, which can be `{}` of the plan: `{}` {why}", moves.name(), p.name(&given[0][0]), x.line, x.reads);
            self.guessed = true;
            for (r, place) in ranks.iter().zip(places) {
                self.ranks[*r].done.insert(k);
                self.say_of_value(false, *r, place, text.clone());
            }
            return;
        }
        let line = line.or(later);
        let text = match line {
            Some((_, x)) if later.is_some() => Some(format!("`{}` of {}, and of `{}` in the plan, which is not the same formula", moves.name(), p.name(&given[0][0]), x.reads)),
            None if lines().next().is_some() => Some(format!("`{}` of {} once more than in the plan", moves.name(), p.name(&given[0][0]))),
            None => Some(format!("`{}` of {}, which the plan does not do", moves.name(), p.name(&given[0][0]))),
            _ if moved.is_some() => None,
            Some((_, x)) if !group(x) => Some(format!("`{}` is over the ranks {}, and over {} in the plan", x.line, ranks::group(&ranks), ranks::group(&x.groups[ranks[0]]))),
            Some((_, x)) if !pieces(x) => Some(format!("`{}` gets another piece of `{}` than in the plan", x.line, x.reads)),
            Some(_) => None,
        };
        let again = moves == Moves::Gather && line.is_none() && lines().next().is_some();
        let kind = if again { Kind::GatheredAgain(given[0][0].of) } else { Kind::Other };
        if let Some((k, x)) = moved {
            let text = format!("`{}` of {}, and of `{}` in the plan", moves.name(), p.name(&given[0][0]), x.reads);
            // such as before a conversion
            if let Some(n) = self.ranks[calls[0].0].started[calls[0].1].bytes().filter(|n| *n != x.bytes) {
                self.notes.insert(format!("{text}. A rank gives {n} bytes, and in the plan it gives {}", x.bytes));
            }
            let one = |((r, place), g): ((&usize, &String), &Vec<Piece>)| Moved { rank: *r, place: place.clone(), text: text.clone(), given: g.iter().map(|p| p.of).collect(), exchange: k };
            self.moved.extend(ranks.iter().zip(places).zip(given).map(one));
        }
        // pieces of an axis that is padded are cut in another way if the run does not pad it
        let padded = line.is_some_and(|(_, x)| x.padded);
        let sure = later.is_none() && !padded && !self.guessed;
        let taken = line.map(|(k, _)| k);
        let does = if moves == Moves::Reduce { Does::Reduce(all.to_vec()) } else { Does::Gather };
        self.steps.met.push(Met { calls: calls.to_vec(), places: places.to_vec(), given: given.to_vec(), does, taken, said: text.clone().map(|t| (sure.into(), kind.clone(), t.into())) });
        if let Some((k, _)) = line {
            for (r, call) in calls {
                self.ranks[*r].done.insert(k);
                self.ranks[*r].did.insert(*call, k);
            }
        }
        if let Some(text) = text {
            ranks.iter().zip(places).for_each(|(r, place)| self.say_kind(kind.clone(), sure, *r, place, text.clone()));
        }
    }

    /// The gather of the system for a gather of what it computes that one from, or the other way round: `gather(x) + b` for `gather(x + b)`.
    fn gather_of_same_cells(&self, calls: &[(usize, usize)], moves: Moves, given: &[Vec<Piece>]) -> Option<(usize, &'a Exchange)> {
        let p = self.program;
        let fits = |x: &Exchange| calls.iter().zip(given).all(|((r, _), g)| {
            g.iter().any(|a| a.sums.is_empty() && a.fixed == x.pieces[*r] && p.one_of_the_other(a.of, x.of))
        });
        let k = if moves == Moves::Gather { self.line(calls, |x| x.moves == moves && fits(x))? } else { return None };
        Some((k, &p.exchanges[k]))
    }

    /// `made` gets the place of the call, and the number of the target, the target and how many there are.
    fn finish(&mut self, calls: &[(usize, usize)], made: impl Fn(&str, (usize, &Tensor, usize)) -> Known) {
        self.finish_as(calls, |place, target| made(place, target).into());
    }

    pub(super) fn finish_as(&mut self, calls: &[(usize, usize)], made: impl Fn(&str, (usize, &Tensor, usize)) -> State) {
        let sent: Vec<&Started> = calls.iter().map(|(r, k)| &self.ranks[*r].started[*k]).collect();
        let kind = |s: &Started| (s.moves, s.reduce.clone(), s.sent.as_ref().map(|t| (t.shape.clone(), t.dtype.clone())));
        let one = calls.len() == sent[0].group.ranks.len() && sent.iter().all(|s| kind(s) == kind(sent[0]));
        let parts: Vec<Option<usize>> = sent.iter().map(|s| s.node.filter(|_| one)).collect();
        for (r, k) in calls {
            let s = &mut self.ranks[*r].started[*k];
            let n = s.targets.len();
            s.made = Some(if n == 0 {
                // it is only known later which tensor this makes, and then there is one
                vec![s.sent.as_ref().map_or_else(|| State::Lost(Lost::new(false, "a collective", &s.call.place)), |t| {
                    let ranks = if s.moves == Some(Moves::Gather) { s.group.ranks.len() } else { 1 };
                    let mut shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
                    shape[0] *= ranks;
                    let out = if ranks == 1 { (**t).clone() } else { Tensor { shape, ..(**t).clone() } };
                    made(&s.call.place, (0, &out, 1))
                })]
            } else {
                s.targets.iter().enumerate().map(|(j, t)| made(&s.call.place, (j, t, n))).collect()
            });
            let whole: Vec<Tensor> = match (&s.sent, n) {
                (Some(t), 0) => {
                    let mut shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
                    shape[0] *= if s.moves == Some(Moves::Gather) { parts.len() } else { 1 };
                    vec![Tensor { shape: if s.moves == Some(Moves::Gather) { shape } else { t.shape.clone() }, ..(**t).clone() }]
                }
                _ => s.targets.iter().map(|t| (**t).clone()).collect(),
            };
            s.nodes = whole.iter().enumerate().map(|(j, t)| {
                // a tensor for each rank has only what that one sent
                let own = if s.moves == Some(Moves::Gather) && n > 1 { parts.get(j..=j)? } else { &parts[..] };
                let node = Node::met(s.moves?, s.reduce.as_deref(), own, t)?;
                self.nodes.push(node);
                Some(self.nodes.len() - 1)
            }).collect();
        }
    }

    pub(super) fn describe(&self, s: &Started) -> String {
        let what = s.given.as_ref().map_or("another value".into(), |g| self.program.name(&g[0]));
        let shape = s.sent.as_ref().map_or(String::new(), |t| format!(" `{}{:?}`", elem(&t.dtype), t.shape));
        format!("`{}` of {what}{shape}", s.name())
    }
}

/// How sure the reason is was said with it, and nothing asks for that again.
fn told(place: &str) -> Lost {
    Lost { told: true, ..Lost::new(false, "a collective", place) }
}

/// With `rows`, all rows of what `t` has some of.
fn gathered(program: &Program, given: &[Vec<Piece>], rows: Option<&Alike>, place: &str, t: &Tensor) -> Known {
    let other = || Lost::new(false, format!("the shape {:?} of what is gathered", t.shape), place);
    let shape = rows.map_or(Some(t.shape.clone()), |r| r.whole_shape(&t.shape)).ok_or_else(other)?;
    let row = |p: &Piece| if p.dims.is_empty() { p.viewed(&[1]) } else { Some(p.clone()) };
    let whole = program.joined(given, row, 0).map_err(|e| Lost { place: place.into(), ..e })?;
    let whole: Vec<Piece> = whole.iter().filter_map(|p| p.viewed(&shape)).collect();
    if whole.is_empty() { Err(other()) } else { Ok(whole) }
}

impl Piece {
    /// The piece of the same expression in the same form; for a sum, also the same cells.
    pub(super) fn like<'p>(&self, all: &'p [Piece], cells: bool) -> Option<&'p Piece> {
        let like = |q: &&Piece| q.of == self.of && q.dims == self.dims && q.sums.is_empty() == self.sums.is_empty() && (!cells || q.fixed == self.fixed);
        // a part of a sum can be counted in several ways
        let same = |q: &&Piece| like(q) && q.sums.len() == self.sums.len() && q.sums.iter().zip(&self.sums).all(|(a, b)| a.keys().eq(b.keys()));
        all.iter().find(same).or_else(|| all.iter().find(like))
    }
}

impl Started {
    pub(super) fn name(&self) -> &str {
        if self.message().is_some_and(|m| !m.0) {
            return "recv";
        }
        if let Some(x) = &self.spread {
            return x.how.name();
        }
        if self.root.is_some() {
            return "broadcast";
        }
        if self.scatter.is_some() {
            return "scatter";
        }
        self.moves.map_or(self.call.op.split_once("::").map_or(&self.call.op, |x| x.1), |m| m.name())
    }
}

#[cfg(test)]
mod tests {
    use crate::{Answer, follow};
    use crate::run::tests::told;
    use test_case::test_case;

    /// Both nodes have the same parts, and the run adds up those of both.
    #[test_case("f32", "aten::div(self=%2, other=2) -> %3:float32[4]&3 @ f.py:3\n" => "looks equal"; "and divides by the copies")]
    #[test_case("f32", "aten::div(self=%2, other=4) -> %3:float32[4]&3 @ f.py:3\n" => "different"; "and divides by the ranks")]
    #[test_case("f32", "aten::mul(self=%2, other=1) -> %3:float32[4]&3 @ f.py:3\n" => "different"; "and leaves it")]
    #[test_case("bf16", "aten::div(self=%2, other=2) -> %3:float32[4]&3 @ f.py:3\n" => "different"; "in a type whose rounding could hide it")]
    fn copies_of_a_part(ty: &str, then: &str) -> &'static str {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {h:4, k:4/chip} f32 ^node
  chip:e1: sum x[h, k/chip] over=k → y.p : {h:4} f32 ^node +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {h:4} f32 ^  after(chip:e1)
  return y
"#;
        let long = if ty == "bf16" { "bfloat16" } else { "float32" };
        let log = |r: usize| format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[4,2]&0 at [0,{}]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %2:float32[4]&2 @ f.py:1
begin 0 c10d::allreduce_(tensors=[!%2]) group 0 [0,1,2,3] reduce sum @ f.py:2
waited 0
{then}result %3
finished
"#, 2 * (r % 2)).replace("float32", long);
        let said = told(&system.replace("f32", ty), &[0, 1, 2, 3].map(|r| (r.to_string(), log(r))));
        let (kind, more) = said.split_once(": ").unwrap();
        assert_eq!(more, "rank 0 1 2 3, f.py:2: `all_reduce` of `y.p` over ranks that have the same part of the sum, so it is counted several times");
        ["looks equal", "different"].into_iter().find(|k| *k == kind).expect("one of them")
    }

    const SUM: &str = "return y";
    const MEAN: &str = "chip:e2: scale y[h] by=0.5 → m : {h:4} f32 ^  after(nvswitch:ar1)\n  return m";
    const TWICE: &str = "aten::mul(self=%2, other=2) -> %3:float32[4]&3 @ f.py:4\nresult %3 @ f.py:5";
    const AS_IT_IS: &str = "result %2 @ f.py:5";

    #[test_case("f32", SUM, "avg", TWICE => "matches"; "a mean times the number of ranks")]
    #[test_case("f32", SUM, "avg", "aten::silu(self=%2) -> %4:float32[4]&4 @ f.py:4\naten::mul(self=%2, other=2) -> %3:float32[4]&3 @ f.py:4\nresult %3 @ f.py:5" => "matches"; "a mean that something else reads too")]
    #[test_case("f32", SUM, "avg", AS_IT_IS => "different"; "a mean for a sum")]
    #[test_case("f32", SUM, "avg", "aten::mul(self=%2, other=3) -> %3:float32[4]&3 @ f.py:4\nresult %3 @ f.py:5" => "different"; "another number")]
    #[test_case("f32", MEAN, "avg", AS_IT_IS => "matches"; "a mean in the system")]
    #[test_case("f32", MEAN, "sum", AS_IT_IS => "different"; "a sum for a mean")]
    #[test_case("f32", SUM, "max", TWICE => "different"; "the largest")]
    #[test_case("bf16", SUM, "avg", TWICE => "matches"; "a mean in a small type")]
    #[test_case("i64", SUM, "avg", TWICE => "different"; "a mean of whole numbers, which are cut")]
    fn a_mean_over_the_ranks(elem: &str, end: &str, how: &str, run: &str) -> &'static str {
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:6/chip, h:4}} f32
  chip:e1: sum x[t/chip, h] over=t → y.p : {{h:4}} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {{h:4}} f32 ^  after(chip:e1)
  {end}
"#);
        let dtype = match elem {
            "bf16" => "bfloat16",
            "i64" => "int64",
            _ => "float32",
        };
        let log = |r: usize| {
            let text = format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[3,4]&0 at [{},0]
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %2:float32[4]&2 @ f.py:2
begin 0 c10d::allreduce_(tensors=[%2]) group 0 [0,1] reduce {how} @ f.py:3
waited 0
{run}
finished
"#, 3 * r);
            (format!("rank{r}.rec"), text.replace("float32", dtype))
        };
        match follow(&moonlet::System::parse("s", &system.replace("f32", elem)).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    const BIAS: &str = "input b %4:float32[H]&4 at [0]\n";
    const EARLY: &str = "aten::add(self=%3, other=%4, alpha=1) -> %5:float32[2,H]&5 @ f.py:2\n";
    const LATE: &str = "aten::add(self=%7, other=%4, alpha=1) -> %9:float32[2,H]&9 @ f.py:4\n";

    /// `x @ w + b`, where the ranks divide the rows of `w`. `early`: what a rank does before the all_reduce, which makes %5 of its part %3 if it does
    /// anything. `late`: what all do after it, which makes %9 of %7, the sum. `plan`: what the plan does with the bias.
    fn bias_run(plan: &str, ranks: usize, h: usize, early: fn(usize) -> String, how: &str, late: &str) -> Answer {
        let all = |by: &str| (0..ranks).map(|r| r.to_string()).collect::<Vec<_>>().join(by);
        let k = 2 * ranks;
        let system = format!(r#"topology
  level chip device
  level node = chip × {ranks}  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:2, k:{k}/chip}} f32
  chip:ld2: load w ← ext → w : {{k:{k}/chip, h:{h}}} f32
  chip:ld3: load b ← ext → b : {{h:{h}}} f32 ^
  chip:m1: matmul x[t, k/chip], w[k/chip, h] contract=k → y.p : {{t:2, h:{h}}} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[{}] → y : {{t:2, h:{h}}} f32 ^  after(chip:m1)
  chip:e1: {plan} y[t, h], b[h] → z : {{t:2, h:{h}}} f32 ^  after(nvswitch:ar1, chip:ld3)
  return z
"#, all(" "));
        let log = |r: usize| {
            let early = early(r);
            let sum = if early.contains("-> %5") { "%5" } else { "%3" };
            let end = if late.is_empty() { sum } else { "%9" };
            let text = format!(r#"moonlet recording 1
rank {r} of {ranks}
input x %0:float32[2,2]&0 at [0,{0}]
input w %1:float32[2,H]&1 at [{0},0]
aten::mm(self=%0, mat2=%1) -> %3:float32[2,H]&3 @ f.py:1
{early}begin 0 c10d::allreduce_(tensors=[{sum}]) group 0 [{1}] reduce {how} @ f.py:3
waited 0
{2}result {end} @ f.py:5
finished
"#, 2 * r, all(","), late.replace("%7", sum));
            (format!("rank{r}.rec"), text.replace('H', &h.to_string()))
        };
        follow(&moonlet::System::parse("s", &system).unwrap(), &(0..ranks).map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap()
    }

    fn a_bias(ranks: usize, h: usize, early: fn(usize) -> String, late: &str) -> String {
        match bias_run("add", ranks, h, early, "sum", late) {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }.into()
    }

    /// What the first rank does, and the others nothing.
    fn first(r: usize, lines: &[&str]) -> String {
        if r == 0 { lines.concat() } else { String::new() }
    }

    #[test_case(|_| String::new(), &[BIAS, LATE] => "matches"; "after it")]
    #[test_case(|r| first(r, &[BIAS, EARLY]), &[] => "looks equal"; "on one rank")]
    #[test_case(|r| first(1 - r.min(1), &[BIAS, EARLY]), &[] => "different"; "on all but one of them")]
    #[test_case(|_| [BIAS, EARLY].concat(), &[] => "different"; "on every rank")]
    #[test_case(|_| String::new(), &[] => "different"; "nowhere")]
    #[test_case(|r| if r == 0 { [BIAS, EARLY].concat() } else { BIAS.into() }, &[LATE] => "different"; "on one rank and after it")]
    #[test_case(|r| first(r, &[BIAS, &EARLY.replace("alpha=1", "alpha=2")]), &[] => "different"; "twice as much on one rank")]
    #[test_case(|r| first(r, &[BIAS, "aten::flip(self=%4, dims=[0]) -> %6:float32[H]&6 @ f.py:2\n", &EARLY.replace("%4", "%6")]), &[] => "different"; "other cells of it on one rank")]
    #[test_case(|r| first(r, &[BIAS, EARLY, "input c %8:float32[H]&8 at [0]\n"]), &[] => "unclear"; "on one rank, which reads something else too")]
    fn a_bias_before_the_sum(early: fn(usize) -> String, late: &[&str]) -> String {
        // with two ranks, all but one of them is one
        let [two, four] = [2, 4].map(|ranks| a_bias(ranks, 3, early, &late.concat()));
        if two == "looks equal" && four == "different" { four } else { assert_eq!(two, four); two }
    }

    /// It is only said if the sum itself is sent, and to all who have a part of it: what else is wrong has to be repaired in another way.
    #[test_case("add", 2, "sum", |_| [BIAS, EARLY].concat() => ("adds `b` 2 times".into(), Some("add `b` after the `all_reduce` in f.py:3".into())); "two ranks")]
    #[test_case("add", 4, "sum", |_| [BIAS, EARLY].concat() => ("adds `b` 4 times".into(), Some("add `b` after the `all_reduce` in f.py:3".into())); "four ranks")]
    #[test_case("add", 2, "sum", |_| [BIAS, &EARLY.replace("%5", "%6"), "aten::silu(self=%6) -> %5:float32[2,H]&7 @ f.py:2\n"].concat() => ("gets something else than in the plan".into(), None); "and a silu")]
    #[test_case("add", 2, "sum", |_| [BIAS, &EARLY.replace("%5", "%6"), "aten::view(self=%6, size=[2, H]) -> %7:float32[2,H]&5 @ f.py:2\naten::clone(self=%7, memory_format=none) -> %5:float32[2,H]&7 @ f.py:2\n"].concat() => ("adds `b` 2 times".into(), Some("add `b` after the `all_reduce` in f.py:3".into())); "and a copy")]
    #[test_case("add", 4, "sum", |r| [BIAS, EARLY, &format!("begin 1 c10d::allreduce_(tensors=[%5]) group 1 [{},{}] reduce sum @ f.py:3\nwaited 1\n", r / 2 * 2, r / 2 * 2 + 1)].concat() => ("gets something else than in the plan".into(), None); "the first of two sums")]
    #[test_case("add", 2, "max", |_| [BIAS, EARLY].concat() => ("gets something else than in the plan".into(), None); "the largest")]
    #[test_case("add", 2, "sum", |_| [BIAS, &EARLY.replace("aten::add", "aten::sub")].concat() => ("gets something else than in the plan".into(), None); "taken away")]
    #[test_case("mul", 2, "sum", |_| [BIAS, EARLY].concat() => ("adds `b` 2 times".into(), None); "a plan that does not add it")]
    fn how_to_repair_a_bias(plan: &str, ranks: usize, how: &str, early: fn(usize) -> String) -> (String, Option<String>) {
        let Answer::Different(found) = bias_run(plan, ranks, 3, early, how, "") else { panic!("it is different") };
        (found[0].notes[0].split("in f.py:3 ").last().unwrap().into(), found[0].help.clone())
    }

    /// If they are too many to compute, one rank can be right, and still not with every operation.
    #[test_case(|r| first(r, &[BIAS, EARLY]) => "unclear"; "added on one rank")]
    #[test_case(|_| [BIAS, EARLY].concat() => "different"; "added on every rank")]
    #[test_case(|r| first(r, &["aten::add(self=%3, other=2, alpha=1) -> %5:float32[2,H]&5 @ f.py:2\n"]) => "unclear"; "a number that one rank adds")]
    #[test_case(|r| first(r, &[BIAS, "aten::maximum(self=%3, other=%4) -> %5:float32[2,H]&5 @ f.py:2\n"]) => "different"; "the larger one on one rank")]
    fn a_bias_of_many_cells(early: fn(usize) -> String) -> String {
        a_bias(2, 4_000_000, early, "")
    }

    /// `scale` is a number in the text of the program on the other rank.
    #[test]
    fn a_number_that_one_rank_reads() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4/chip} f32
  chip:ld2: load s ← ext → s : {} f32 ^
  chip:e1: mul x[t/chip], s[] → y : {t:4/chip} f32  after(chip:ld1, chip:ld2)
  return y
"#;
        let log = |r: usize| {
            let by = if r == 0 { "input s %1:float32[]&1 at []\naten::mul(self=%0, other=%1)" } else { "aten::mul(self=%0, other=0.7)" };
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2]&0 at [{}]
{by} -> %2:float32[2]&2 @ f.py:1
result %2 @ f.py:2
finished
"#, 2 * r))
        };
        assert!(matches!(follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap(), Answer::Unclear(_)));
    }

    /// Each of two ranks has 2 of the 4 rows of `x`. `plan`: what the system computes, where `G` stands for the all_gather. `run`: the same for the run,
    /// whose rank `r` gathers its rows of `x` or what it made of them.
    fn gathered_at(plan: &[&str], run: &dyn Fn(usize) -> Vec<&'static str>) -> String {
        let (mut lines, mut value, mut own, mut after) = (String::new(), "x".to_string(), true, "chip:l1, chip:l2".to_string());
        let mut elem = "f32";
        for (k, step) in plan.iter().enumerate() {
            let piece = if own { ("t/chip", "t:4/chip", "") } else { ("t", "t:4", " ^") };
            lines += &if *step == "G" {
                own = false;
                format!("  nvswitch:g{k}: all_gather {value} group=chip axis=t order=[0 1] → v{k} : {{t:4, h:4}} {elem} ^  after({after})\n")
            } else {
                elem = if *step == "convert X" { "f64" } else { elem };
                format!("  chip:g{k}: {} → v{k} : {{{}, h:4}} {elem}{}  after({after})\n", step.replace('X', &format!("{value}[{}, h]", piece.0)), piece.1, piece.2)
            };
            (value, after) = (format!("v{k}"), format!("{}:g{k}, chip:l2", if *step == "G" { "nvswitch" } else { "chip" }));
        }
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {{t:4/chip, h:4}} f32
  chip:l2: load b ← ext → b : {{h:4}} f32 ^
{lines}  return {value}
"#);
        let log = |r: usize| {
            let (mut lines, mut n, mut at, mut elem) = (String::new(), 2, 0, "float32");
            for step in run(r) {
                let rows = if at < 4 && !lines.contains("begin") { 2 } else { 4 };
                lines += &if step == "G" {
                    format!("begin 0 c10d::_allgather_base_(output_tensor=%{n}:{elem}[4,4]&{n}, input_tensor=%{at}) group 0 [0,1] @ f.py:1\nwaited 0\n")
                } else {
                    elem = if step.starts_with("_to_copy") { "float64" } else { elem };
                    format!("aten::{} -> %{n}:{elem}[{rows},4]&{n} @ f.py:{n}\n", step.replace('X', &format!("%{at}")))
                };
                (at, n) = (n, n + 1);
            }
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2,4]&0 at [{},0]
input b %1:float32[4]&1 at [0]
{lines}result %{at}
finished
"#, 2 * r))
        };
        crate::run::tests::told(&system, &[log(0), log(1)])
    }

    const PLUS: &str = "add X, b[h]";
    const ADD: &str = "add(self=X, other=%1, alpha=1)";
    const SILU: &str = "silu(self=X)";
    const SOFTMAX: &str = "_softmax(self=X, dim=0, half_to_float=false)";

    #[test_case(&[PLUS, "G"], |_| vec!["G", ADD] => "matches"; "a bias after it")]
    #[test_case(&["G", PLUS], |_| vec![ADD, "G"] => "matches"; "a bias before it")]
    #[test_case(&[PLUS, "silu X", "G"], |_| vec!["G", ADD, SILU] => "matches"; "two steps after it")]
    #[test_case(&[PLUS, "silu X", "G"], |_| vec![ADD, "G", SILU] => "matches"; "one of two steps after it")]
    #[test_case(&["scale X by=0.5", "G"], |_| vec!["G", "mul(self=X, other=0.5)"] => "matches"; "a number after it")]
    #[test_case(&["clamp_min X by=0.5", "G"], |_| vec!["G", "clamp(self=X, min=0.5, max=none)"] => "matches"; "a bound after it")]
    #[test_case(&["softmax X over=h", "G"], |_| vec!["G", "_softmax(self=X, dim=1, half_to_float=false)"] => "matches"; "a softmax of each row after it")]
    #[test_case(&["G", "softmax X over=h"], |_| vec!["_softmax(self=X, dim=1, half_to_float=false)", "G"] => "matches"; "a softmax of each row before it")]
    #[test_case(&["convert X", "G"], |_| vec!["G", "_to_copy(self=X, dtype=?dtype)"] => "matches"; "a conversion after it")]
    #[test_case(&[PLUS, "G"], |_| vec!["G"] => "different"; "no bias")]
    #[test_case(&[PLUS, "G"], |_| vec!["G", ADD, ADD] => "different"; "the bias twice")]
    #[test_case(&[PLUS, "G"], |_| vec![ADD, "G", ADD] => "different"; "the bias before and after it")]
    #[test_case(&[PLUS, "silu X", "G"], |_| vec!["G", SILU, ADD] => "different"; "the steps in another order")]
    #[test_case(&[PLUS, "G"], |r| if r == 0 { vec!["G", ADD] } else { vec!["G", SILU] } => "different"; "another step on one rank")]
    #[test_case(&["softmax X over=h", "G"], |_| vec!["G", SOFTMAX] => "different"; "a softmax over what is gathered")]
    #[test_case(&["G", "softmax X over=t"], |_| vec![SOFTMAX, "G"] => "different"; "a softmax of each piece")]
    fn a_step_on_the_other_side_of_a_gather(plan: &[&str], run: fn(usize) -> Vec<&'static str>) -> String {
        let said = gathered_at(plan, &run);
        if said.starts_with("matches") { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    #[test]
    fn a_gather_of_fewer_bytes_is_told() {
        let said = gathered_at(&["convert X", "G"], &|_| vec!["G", "_to_copy(self=X, dtype=?dtype)"]);
        assert_eq!(said, "matches`all_gather` of `x`, and of `v0` in the plan. A rank gives 32 bytes, and in the plan it gives 64");
    }

    /// The system divides rows and gathers what `made` says, and each rank gathers its columns of `x`, of which it has everything.
    #[test_case("silu x[t/chip, h]", "aten::silu(self=%5) -> %6:float32[4,4]&6 @ f.py:3\n" => "different"; "other pieces, and a step after it")]
    #[test_case("scale x[t/chip, h] by=1", "aten::clone(self=%5, memory_format=none) -> %6:float32[4,4]&6 @ f.py:3\n" => "different"; "other pieces")]
    fn columns_for_rows(made: &str, then: &str) -> String {
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {{t:4/chip, h:4}} f32
  chip:e1: {made} → y.s : {{t:4/chip, h:4}} f32  after(chip:l1)
  nvswitch:g1: all_gather y.s group=chip axis=t order=[0 1] → y : {{t:4, h:4}} f32 ^  after(chip:e1)
  return y
"#);
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[4,4]&0 at [0,0]
aten::slice(self=%0, dim=1, start={}, end={}, step=1) -> %1:float32[4,2]&0 @ f.py:1
aten::clone(self=%1, memory_format=?memory_format) -> %2:float32[4,2]&2 @ f.py:1
begin 0 c10d::allgather_(output_tensors=[[%3:float32[4,2]&3, %4:float32[4,2]&4]], input_tensors=[%2]) group 0 [0,1] @ f.py:2
waited 0
aten::cat(tensors=[%3, %4], dim=1) -> %5:float32[4,4]&5 @ f.py:2
{then}result %6
finished
"#, 2 * r, 2 * r + 2));
        crate::run::tests::told(&system, &[log(0), log(1)]).split(':').next().unwrap().into()
    }

    /// The ranks gather the parts of a sum that they have to add up first, and what they do then is not known.
    #[test]
    fn parts_are_gathered_too_early() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:l1: load x ← ext → x : {t:4/node, k:4/chip} f32
  chip:e1: sum x[t/node, k/chip] over=k → s.p : {t:4/node} f32 +chip  after(chip:l1)
  nvswitch:r1: all_reduce s.p group=chip op=sum order=[0 1] → s : {t:4/node} f32 ^chip  after(chip:e1)
  chip:e2: silu s[t/node] → y.s : {t:4/node} f32 ^chip  after(nvswitch:r1)
  ib:g1: all_gather y.s group=node axis=t order=[0 1] → y : {t:4} f32 ^  after(chip:e2)
  return y
"#;
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2,2]&0 at [{},{}]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %1:float32[2]&1 @ f.py:1
begin 0 c10d::_allgather_base_(output_tensor=%2:float32[4]&2, input_tensor=%1) group {} [{},{}] @ f.py:2
waited 0
aten::unheard_of(self=%2) -> %3:float32[4]&3 @ f.py:3
result %3
finished
"#, r / 2 * 2, r % 2 * 2, r % 2, r % 2, r % 2 + 2));
        let said = crate::run::tests::told(system, &[0, 1, 2, 3].map(log));
        assert!(said.starts_with("different: rank 0 1 2 3, f.py:2: `all_gather` of `s.p`, which the plan does not do"), "{said}");
    }

    /// The system divides the product, and each rank gathers `x` and computes all of it.
    #[test]
    fn a_product_after_the_gather() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {t:4/chip, h:4} f32
  chip:l2: load w ← ext → w : {h:4, o:4} f32 ^
  chip:m1: matmul x[t/chip, h], w[h, o] contract=h → d : {t:4/chip, o:4} f32  after(chip:l1, chip:l2)
  nvswitch:g1: all_gather d group=chip axis=t order=[0 1] → z : {t:4, o:4} f32 ^  after(chip:m1)
  return z
"#;
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2,4]&0 at [{},0]
input w %1:float32[4,4]&1 at [0,0]
begin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,4]&2, input_tensor=%0) group 0 [0,1] @ f.py:1
waited 0
aten::mm(self=%2, mat2=%1) -> %3:float32[4,4]&3 @ f.py:2
result %3
finished
"#, 2 * r));
        let said = crate::run::tests::told(system, &[log(0), log(1)]);
        assert!(said.starts_with("different: rank 0 1, f.py:1: `all_gather` of `x`, which the plan does not do"), "{said}");
    }

    /// The system gathers what it cut off, after a `silu`.
    #[test]
    fn a_cut_value_is_gathered_first() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {t:4/chip, h:6} f32
  chip:e1: cut x[t/chip, h] h→a:2 from=0 → u : {t:4/chip, a:2} f32  after(chip:l1)
  chip:e2: silu u[t/chip, a] → y.s : {t:4/chip, a:2} f32  after(chip:e1)
  nvswitch:g1: all_gather y.s group=chip axis=t order=[0 1] → y : {t:4, a:2} f32 ^  after(chip:e2)
  return y
"#;
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2,6]&0 at [{},0]
aten::slice(self=%0, dim=1, start=0, end=2, step=1) -> %1:float32[2,2]&0 @ f.py:1
aten::clone(self=%1, memory_format=?memory_format) -> %2:float32[2,2]&2 @ f.py:1
begin 0 c10d::_allgather_base_(output_tensor=%3:float32[4,2]&3, input_tensor=%2) group 0 [0,1] @ f.py:2
waited 0
aten::silu(self=%3) -> %4:float32[4,2]&4 @ f.py:3
result %4
finished
"#, 2 * r));
        assert_eq!(crate::run::tests::told(system, &[log(0), log(1)]), "matches");
    }
}
