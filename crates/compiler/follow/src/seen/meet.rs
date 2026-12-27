//! What the ranks have after a collective, and whether it did something that nobody wants without saying so.

use moonlet::code;
use std::collections::BTreeSet;
use crate::log::Event;
use crate::piece::{Piece, Unjoined, Unreduced};
use crate::seen::apply::Known;
use crate::seen::given::NAMED;
use crate::seen::value::Basis;
use crate::seen::{Sent, Shared, State, Watch};
use crate::system::Moves;

impl Sent {
    pub(super) fn name(&self) -> &str {
        match self.moves {
            Some(m) => m.name(),
            None => self.call.plain().trim_end_matches('_'),
        }
    }

    fn kind(&self) -> (&str, Option<&String>) {
        (self.name(), self.reduce.as_ref())
    }

    pub(super) fn is_message(&self) -> bool {
        matches!(self.call.op.as_str(), "c10d::send" | "c10d::recv_")
    }

    /// Where it is, for a sentence.
    pub(super) fn at(&self) -> String {
        format!("`{}` at {}", self.name(), self.call.place)
    }
}

impl Watch<'_> {
    pub(super) fn begin(&mut self, r: usize, event: Event) {
        let Event::Begin { work, call, group, reduce, strides } = event else { return };
        let step = self.step_of(r, &call.op, &call.place);
        let lane = &mut self.lanes[r];
        let number = lane.sent.iter().filter(|s| s.group == group && !s.is_message()).count();
        let mut s = Sent { work, number, reduce, moves: None, root: None, given: Err(String::new()), reads: vec![], targets: vec![], made: None, waited: false, asked: false, step, group, call };
        let mut first = None;
        if let Some((moves, sent, targets)) = s.call.collective() {
            (s.moves, s.targets) = (Some(moves), targets);
            first = Some(sent);
        } else if let Some(root) = s.call.root() {
            s.root = Some(root.number);
            s.targets = if s.call.op == "c10d::broadcast_" { vec![root.sent.clone()] } else { vec![] };
            first = Some(root.sent);
        } else if s.call.op != "c10d::send" {
            // a call that is not known here could write to any of its tensors
            s.targets = s.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone()).collect();
        }
        if let Some(t) = first {
            s.given = self.read(r, step, &t, &s.call.place.clone());
            s.reads.push(t.memory);
            self.reads(r, step, &t, &s.given);
        } else {
            let all: Vec<_> = s.call.args.iter().filter(|_| s.call.op != "c10d::recv_").flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone()).collect();
            all.iter().for_each(|t| self.reads(r, step, t, &Err(format!("`{}` is not followed here", s.call.op))));
        }
        if !strides.is_empty() {
            s.given = Err(format!("the {} is of a tensor that is not contiguous", s.at()));
        }
        if s.is_message() {
            s.made = Some(Err(format!("`{}` is not followed here", s.call.op)));
        }
        let name = s.name().to_string() + &s.reduce.as_ref().map(|how| format!(" {how}")).unwrap_or_default();
        self.lanes[r].steps[step].shared = Some(Shared { name, ranks: s.group.ranks.clone(), meeting: None, done: None });
        let k = self.lanes[r].sent.len();
        for t in &s.targets {
            self.write(r, step, t, State::Waiting(k));
        }
        let (message, key) = (s.is_message(), (s.group.clone(), s.number));
        self.lanes[r].sent.push(s);
        self.promised(r, k);
        if message {
            return;
        }
        let came = self.came.entry(key.clone()).or_default();
        came.push((r, k));
        if came.len() == key.0.ranks.len() {
            let mut calls = came.clone();
            calls.sort_by_key(|(r, _)| key.0.ranks.iter().position(|x| x == r));
            let made = self.meet(&calls);
            let fit = calls.iter().all(|c| self.sent(*c).kind() == self.sent(calls[0]).kind());
            self.met += 1;
            for (r, k) in calls {
                let lane = &mut self.lanes[r];
                lane.sent[k].made = Some(made.clone());
                if let Some(shared) = lane.steps[lane.sent[k].step].shared.as_mut().filter(|_| fit) {
                    shared.meeting = Some(self.met);
                }
            }
        }
    }

    /// The step has its results from now on, though what they are is only known later.
    pub(super) fn promised(&mut self, r: usize, k: usize) {
        let s = &self.lanes[r].sent[k];
        let (targets, step, unknown) = (s.targets.clone(), s.step, Err(format!("the result of the {}, for which the program did not wait", s.at())));
        self.made(r, step, &targets.iter().map(|t| &**t).collect::<Vec<_>>(), &vec![unknown; targets.len()], |_| false);
    }

    fn sent(&self, (r, k): (usize, usize)) -> &Sent {
        &self.lanes[r].sent[k]
    }

    /// What every rank gets, a tensor after the other.
    fn meet(&mut self, calls: &[(usize, usize)]) -> Result<Vec<Piece>, String> {
        let first = self.sent(calls[0]);
        let (moves, reduce, at) = (first.moves, first.reduce.clone(), first.at());
        if calls.iter().any(|c| self.sent(*c).kind() != first.kind()) {
            let each: Vec<String> = calls.iter().map(|c| format!("rank {} has {}{}", c.0, self.sent(*c).at(), self.sent(*c).reduce.as_ref().map(|x| format!(" (`{x}`)")).unwrap_or_default())).collect();
            for c in calls {
                self.say((c.0, self.sent(*c).step), "", format!("calls that do not fit meet: {}", each.join(", ")), None);
            }
            return Err("calls that do not fit met".into());
        }
        if let Some(root) = first.root {
            let from = calls.get(root).ok_or("a `broadcast` from a rank that the group does not have")?;
            return if calls.iter().all(|c| self.sent(*c).root == Some(root)) { self.sent(*from).given.clone().map(|p| vec![p]) } else { Err("the ranks do not agree on who broadcasts".into()) };
        }
        let moves = moves.ok_or_else(|| format!("`{}` is not followed here", first.call.op))?;
        let apart = first.targets.len();
        let pieces = calls.iter().map(|c| self.sent(*c).given.clone()).collect::<Result<Vec<_>, _>>()?;
        let all: Vec<&Piece> = pieces.iter().collect();
        let shape = all[0].shape();
        if all.iter().any(|p| p.shape() != shape) {
            return Err(format!("the pieces of the {at} have several shapes, which is not followed here"));
        }
        match moves {
            Moves::Reduce => {
                let how = reduce.unwrap_or_default();
                let same = all.iter().all(|p| *p == all[0]);
                if matches!(how.as_str(), "avg" | "min" | "max") && same {
                    return Ok(vec![pieces[0].clone()]);
                }
                if how == "sum" {
                    match Piece::reduced(&all) {
                        Ok(p) => return Ok(vec![p]),
                        Err(Unreduced::Whole) => self.say_same(calls, &all, |n| format!("adds {n} copies of the same cells, so its result is {n} times what one rank gave")),
                        Err(Unreduced::Twice) => self.say_same(calls, &all, |n| format!("adds {n} copies of the same part of a sum")),
                        Err(Unreduced::Missing | Unreduced::Other) => {}
                    }
                }
                Ok(vec![self.values.met(&format!("all_reduce {how}"), &at, &pieces, &shape)])
            }
            Moves::Gather if self.sent(calls[0]).call.op == "c10d::allgather_" => {
                if apart != calls.len() {
                    return Err(format!("the {at} does not give one tensor for each rank"));
                }
                if all.len() > 1 && all.iter().all(|p| *p == all[0]) {
                    self.say_same(calls, &all, |n| format!("joins {n} copies of the same cells"));
                }
                Ok(pieces)
            }
            Moves::Gather => {
                if shape.is_empty() {
                    return Ok(vec![self.values.met("all_gather", &at, &pieces, &[calls.len()])]);
                }
                match Piece::joined(&all, 0) {
                    Ok(p) => return Ok(vec![p]),
                    Err(Unjoined::Same) => self.say_same(calls, &all, |n| format!("joins {n} copies of the same cells")),
                    Err(Unjoined::Order(order)) => self.say_of(calls, &all, format!("joins the pieces in the order {order:?}, which is not that of their cells")),
                    Err(Unjoined::Numbers(_) | Unjoined::Other) => {}
                }
                let long = [&[shape[0] * calls.len()], &shape[1..]].concat();
                Ok(vec![self.values.met("all_gather", &at, &pieces, &long)])
            }
            Moves::Swap | Moves::Send => Err("other pieces for each rank".into()),
        }
    }

    /// For the ranks that have the cells of another one. Numbers that no input is in, such as a count, are the same on purpose.
    fn say_same(&mut self, calls: &[(usize, usize)], all: &[&Piece], text: impl Fn(usize) -> String) {
        let twins = |p: &Piece| all.iter().filter(|x| **x == p).count();
        let (of, p): (Vec<_>, Vec<_>) = calls.iter().zip(all).filter(|(_, p)| twins(p) > 1).map(|(c, p)| (*c, *p)).unzip();
        if let Some(first) = p.first() {
            self.say_of(&of, &p, text(twins(first)));
        }
    }

    fn say_of(&mut self, calls: &[(usize, usize)], all: &[&Piece], text: String) {
        let Some(given) = self.because(all) else { return };
        for c in calls {
            let s = self.sent(*c);
            let (what, place, step) = (format!("`{}` {text}", s.name()), s.call.place.clone(), s.step);
            self.say((c.0, step), &place, what, Some(given.clone()));
        }
    }

    /// What has to be true for this. `None` if no input is in it.
    pub(super) fn because(&self, all: &[&Piece]) -> Option<String> {
        let basis: BTreeSet<_> = all.iter().flat_map(|p| &self.values.get(p.of).basis).collect();
        // what they have met is a sentence that has its backticks
        let of = |b: Basis| listed(&basis.iter().filter(|x| x.0 == b).map(|x| code(&x.1)).collect::<Vec<_>>());
        let (said, saved, met) = (of(Basis::Said), of(Basis::Saved), of(Basis::Met));
        let said = said.map(|names| format!("if the pieces of {names} begin where the recording says"));
        let saved = saved.map(|names| format!("since the ranks saved the same cells of {names}"));
        let met = met.map(|places| format!("since all of them have the result of the {places}"));
        let all: Vec<String> = said.into_iter().chain(saved).chain(met).collect();
        (!all.is_empty()).then(|| all.join(", and "))
    }

    /// The rank waited for its collective `k`. `false` if not all ranks were there yet.
    pub(super) fn waited(&mut self, r: usize, k: usize) -> bool {
        let s = &mut self.lanes[r].sent[k];
        let Some(made) = s.made.clone() else { return false };
        if std::mem::replace(&mut s.waited, true) {
            return true;
        }
        let (targets, step) = (s.targets.clone(), s.step);
        let result = |j: usize| -> Known { made.as_ref().map_err(String::clone).and_then(|all| all.get(j).cloned().ok_or_else(|| "a result that is not followed here".into())) };
        // something else may have been written there since
        let still: Vec<bool> = targets.iter().map(|t| matches!(self.lanes[r].states.get(&t.id), Some(State::Waiting(j)) if *j == k)).collect();
        for (j, t) in targets.iter().enumerate().filter(|(j, _)| still[*j]) {
            self.write(r, step, t, State::from(result(j)));
        }
        for (j, t) in targets.iter().enumerate() {
            let held = self.held(t, &result(j), false);
            let lane = &mut self.lanes[r];
            lane.steps[step].makes[j] = held;
            if still[j] {
                lane.from.insert(t.id, (step, Some(j)));
            }
        }
        let lane = &mut self.lanes[r];
        let begun = lane.steps.len();
        if let Some(shared) = &mut lane.steps[step].shared {
            shared.done = Some(begun);
        }
        true
    }
}

/// `a, b and c`, and of many only the first ones: a run can have hundreds of weights. `None` if there are none.
pub(super) fn listed(names: &[String]) -> Option<String> {
    let more = format!("{} more", names.len().saturating_sub(NAMED));
    let mut all: Vec<&str> = names.iter().take(NAMED).map(String::as_str).collect();
    if names.len() > NAMED {
        all.push(&more);
    }
    let last = all.pop()?;
    Some(if all.is_empty() { last.to_string() } else { format!("{} and {last}", all.join(", ")) })
}
