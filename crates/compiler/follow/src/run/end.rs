//! What is left when no rank can go on: what was never done, and in which order the rest was.

use crate::message::{Message, turned_round};
use moonlet::{code, codes};
use std::cell::LazyCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use crate::cells::number::is_whole;
use crate::inputs::names::unpaired;
use crate::run::help::partners;
use crate::run::parts::Unsummed;
use crate::log::Event;
use crate::run::{Moved, Run};
use crate::run::count::Sent;
use crate::system::Moves;

impl<'a> Run<'a> {
    pub(super) fn end(&mut self) {
        self.settle();
        self.in_other_steps();
        self.steps_in_other_ways();
        self.only_scattered();
        // the step on the other side of the gather can be what is missing
        if !self.found.is_empty() || !self.open.is_empty() {
            for Moved { rank: r, place, text, .. } in std::mem::take(&mut self.moved) {
                self.say_of_value(false, r, &place, text);
            }
        }
        for r in 0..self.ranks.len() {
            self.alone(r);
        }
        let mut first = 0;
        for r in 0..self.ranks.len() {
            let rank = &self.ranks[r];
            let (finished, stopped) = match rank.log.events.last() {
                Some(Event::Finished) => (true, None),
                Some(Event::Stopped { error }) => (false, Some(error.clone())),
                _ => (false, None),
            };
            if !finished {
                self.say(false, r, "", format!("did not finish: {}", stopped.unwrap_or_else(|| "its recording just ends".into())));
                continue;
            }
            if rank.at < rank.log.events.len() {
                continue; // it waits for others, which is said already
            }
            let wrong = rank.went_wrong();
            self.never_called(r);
            let rank = &self.ranks[r];
            let missing: Vec<(bool, Option<String>, Message, Option<String>)> = (0..self.program.exchanges.len()).filter(|k| !rank.done.contains(k) && self.program.exchanges[*k].groups[r].len() > 1).map(|k| {
                let x = &self.program.exchanges[k];
                // a program can do the same with messages that the system does not have
                let sure = !wrong && !self.guessed && !rank.has_other_messages() && !rank.handed;
                if let Some((place, text)) = self.in_a_group_of_one(r, x) {
                    return (sure, Some(place), text.into(), None);
                }
                if let Some(Unsummed { place, message, help }) = self.unsummed(r, x).filter(|_| sure) {
                    return (sure, Some(place), message, Some(help));
                }
                (sure, None, format!("never does `{}`: `{}` of `{}`", x.line, x.moves.name(), x.reads).into(), None)
            }).collect();
            let more = |n: &&String| !self.program.loads.contains_key(*n) || !self.program.loaded(n, r).is_empty();
            let names_more = rank.given.keys().any(|n| !self.program.loads.contains_key(n));
            let (results, unpaired) = (rank.results, unpaired(self.program.names_of(r, |n| rank.given.contains_key(n) || rank.received.contains(n)), rank.given.keys().chain(rank.received.iter().filter(|n| !rank.given.contains_key(*n))).filter(more)));
            // the names that do not fit say why the rest is not understood
            if let Some(message) = unpaired {
                // if an input is only missing, the cells of the results can still tell: another rank can add the bias for all
                self.unclear |= names_more;
                self.ask_names(r, &message);
                self.say_of_value(false, r, "", message.clone());
                let missing: Vec<&String> = self.missing(r).collect();
                if let [name] = missing[..] && !names_more && self.program.loads[name].iter().all(|(_, ty)| is_whole(&ty.elem.to_string())) {
                    let help = format!("if the program has `{name}` as a number, record a tensor `{name}`, or give the whole inputs");
                    self.repair(&message, &help);
                }
            }
            for (sure, place, text, help) in missing {
                let Some(place) = place else {
                    if sure || self.found.is_empty() {
                        self.say(sure, r, "", text);
                    }
                    continue;
                };
                self.unclear |= self.found.is_empty();
                let before = self.found.len();
                self.say_of_value(sure, r, &place, text.clone());
                // a missing step is the reason for what is wrong after it, so it is said before that. Several of them stay in their order
                if sure && self.found.len() > before {
                    self.found[first..].rotate_right(1);
                    first += 1;
                }
                if let Some(help) = help {
                    self.repair(&text, &help);
                    self.only_unsummed(r, &place);
                }
            }
            match &self.program.returned(r)[..] {
                [_] if results > 0 => {}
                [_] => self.say(false, r, "", "the recording does not say which tensor is the result"),
                all => {
                    let left: Vec<String> = all.iter().skip(results).map(|(_, v, _)| v.to_string()).collect();
                    if !left.is_empty() {
                        self.say(false, r, "", format!("the recording does not say which tensor is the result {}", codes(&left)));
                    }
                }
            }
        }
    }

    /// If a rank names inputs that the plan does not have, and the other way round.
    fn ask_names(&mut self, r: usize, text: &Message) {
        let (rank, p) = (&self.ranks[r], self.program);
        let run = rank.log.events.iter().filter_map(|e| if let Event::Input { name, tensor, .. } = e { Some((name.clone(), tensor.shape.clone())) } else { None });
        let run: Vec<_> = run.filter(|(name, _)| !p.loads.contains_key(name)).collect();
        let missing = p.names_of(r, |n| rank.given.contains_key(n)).filter(|n| !rank.given.contains_key(*n));
        let plan: Vec<_> = missing.filter_map(|n| Some((n.clone(), p.machine.local_shape(&p.loaded(n, r).first()?.1).ok()?))).collect();
        if !plan.is_empty() {
            partners(&run, &plan).into_iter().for_each(|(name, call)| self.names.ask(&name, call, false, text));
        }
    }

    /// The calls of the ranks of which it is not known which lines they are, by their number. Those that are a mistake for sure are said first.
    pub(super) fn count(&mut self) {
        // what is known to be wrong already says more than a number
        if self.has_facts() || self.has_copies() {
            return;
        }
        let mut all = vec![];
        for (r, rank) in self.ranks.iter().enumerate() {
            if rank.at < rank.log.events.len() || rank.log.events.last() != Some(&Event::Finished) || !rank.went_wrong() {
                continue;
            }
            // a collective that is not understood could be several of the missing exchanges at once, and that it is not understood is said already
            if rank.started.iter().any(|s| s.moves.is_none() && !s.single && s.call.op != "c10d::barrier") {
                continue;
            }
            let mut run = vec![];
            for x in self.steps.other.iter().filter(|x| x.rank == r) {
                let sent = rank.started[x.calls[0]].sent.as_deref().expect("what it sends is known");
                run.extend(x.lines.iter().map(|k| &self.program.exchanges[*k]).filter(|x| x.groups[r].len() > 1).map(|x| (Sent { moves: x.moves, ranks: x.groups[r].iter().copied().collect(), cells: x.cells }, sent)));
            }
            let other = self.steps.calls_of(r);
            for (k, s) in rank.started.iter().enumerate().filter(|(k, s)| !s.single && !other.contains(k)) {
                if let (Some(moves), Some(sent)) = (s.moves, &s.sent) {
                    // a run can leave out the padding of what it is known to send, or do a line in another way
                    let line = rank.did.get(&k).map(|x| &self.program.exchanges[*x]).filter(|x| x.padded || x.moves != moves);
                    let cells = line.map_or_else(|| sent.shape.iter().product(), |x| x.cells);
                    let ranks = s.message().map_or_else(|| s.group.ranks.iter().copied().collect(), |(_, other, _)| [r, other].into());
                    run.push((Sent { moves: line.map_or(moves, |x| x.moves), ranks, cells }, &**sent));
                }
            }
            let complete = rank.shared.is_empty() && rank.log.shows_all();
            all.extend(self.program.counted(r, &run, complete).into_iter().map(|c| (r, c)));
        }
        let (sure, open): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, c)| c.sure);
        let before = std::mem::take(&mut self.found);
        for (r, c) in sure {
            self.say_of_value(true, r, "", c.text());
        }
        // why the values are not known is said first: the numbers can follow from that
        let alone = before.is_empty();
        self.found.extend(before);
        let kinds: BTreeSet<&str> = open.iter().map(|(_, c)| c.what.as_str()).collect();
        let short = match &open[..] {
            [(_, c), ..] if !alone && kinds.len() > 1 => {
                let message = Message::from(format!("{} kinds of exchange are done another number of times than in the plan", kinds.len()));
                Some(message.note(format!("one is {}: {}, and {} in the plan", c.what, c.times[0], c.times[1])).note("this can follow from the lines above"))
            },
            _ => None,
        };
        for (r, c) in &open {
            self.say_of_value(false, *r, "", short.clone().unwrap_or_else(|| c.text().into()));
        }
    }

    /// A rank that waits for others which do not come.
    fn alone(&mut self, r: usize) {
        for k in 0..self.ranks[r].started.len() {
            let s = &self.ranks[r].started[k];
            if s.message().is_some() && s.moves.is_some() {
                self.unmet(r, k);
                continue;
            }
            if s.made.is_some() {
                continue;
            }
            let (what, place, group) = (self.describe(s), s.call.place.clone(), s.group.clone());
            let came: HashSet<usize> = self.came[&(group.clone(), s.number)].iter().map(|c| c.0).collect();
            for other in group.ranks.iter().filter(|x| !came.contains(x)) {
                let o = &self.ranks[*other];
                let waits = o.started.iter().find(|s| s.made.is_none()).map(|s| format!("rank {other} waits in {} at {}", self.describe(s), s.call.place));
                let (sure, why) = match (waits, o.log.events.last()) {
                    (Some(waits), _) => (true, waits),
                    (None, Some(Event::Finished)) => (true, format!("rank {other} finished without it")),
                    (None, Some(Event::Stopped { error })) => (true, format!("rank {other} never came: {error}")),
                    // it may have been killed before
                    _ => (false, format!("rank {other} did not come before its recording ends")),
                };
                self.say(sure, r, &place, format!("waits in {what}, and {why}"));
            }
        }
    }

    /// What a log cannot show about the sums.
    pub(super) fn sums(&self) -> Option<String> {
        let lines: Vec<String> = self.program.exchanges.iter().filter(|x| x.ordered).map(|x| x.line.to_string()).collect();
        let more = if lines.len() > NAMED { format!(" and {} more", lines.len() - NAMED) } else { String::new() };
        let named = codes(lines.iter().take(NAMED));
        (!lines.is_empty()).then(|| format!("a recording does not say in which order a library adds, so the `order=` of {named}{more} is not checked; the last digits can differ"))
    }

    /// All devices of a system communicate in one order. Ranks that begin two exchanges in different orders can wait for each other for ever,
    /// even if this run did not. If all ranks have the same other order, that is only good to know.
    pub(super) fn orders(&mut self) -> Vec<String> {
        self.orders_of_other_steps();
        let p = self.program;
        let mut notes = vec![];
        // most runs have the order of the system, and need no look at every two exchanges
        if self.ranks.iter().all(|r| r.did.values().is_sorted()) {
            return notes;
        }
        let at: Vec<HashMap<usize, usize>> = self.ranks.iter().map(|r| r.did.iter().map(|(call, x)| (*x, *call)).collect()).collect();
        for (b, y) in p.exchanges.iter().enumerate() {
            let before = LazyCell::new(|| p.before(&y.line));
            for (a, x) in p.exchanges[..b].iter().enumerate() {
                let both = (0..self.ranks.len()).filter_map(|r| Some((r, at[r].get(&a)? < at[r].get(&b)?)));
                let (first, second): (Vec<_>, Vec<_>) = both.partition(|(_, first)| *first);
                let ranks = |v: &[(usize, bool)]| v.iter().map(|x| x.0.to_string()).collect::<Vec<_>>().join(" ");
                let meet = second.iter().any(|(r, _)| first.iter().any(|(o, _)| x.groups[*r].contains(o) && y.groups[*r].contains(o)));
                if meet && (x.moves != Moves::Send && y.moves != Moves::Send || self.waits_for_ever([a, b], &at)) {
                    let message = turned_round(&code(&y.line), &code(&x.line), &ranks(&first));
                    second.iter().for_each(|(r, _)| self.say(true, *r, "", message.clone()));
                } else if first.is_empty() && !second.is_empty() && before.contains(&x.line) {
                    notes.push(format!("every rank does `{}` before `{}`, and the plan has them in the other order; no value depends on it", y.line, x.line));
                }
            }
        }
        notes
    }
}

/// So many lines are named in a note.
pub(super) const NAMED: usize = 5;

#[cfg(test)]
mod tests {
    
    use test_case::test_case;

    /// `y` is the sum of the parts of all chips.
    #[test_case(3, "f32", "[0 1 2]" => Some("a recording does not say in which order a library adds, so the `order=` of `nvswitch:ar1` is not checked; the last digits can differ".to_string()); "a promised order")]
    #[test_case(3, "f32", "any" => None; "no promise")]
    #[test_case(3, "i32", "[0 1 2]" => None; "whole numbers")]
    #[test_case(2, "f32", "[0 1]" => None; "two add in only one way")]
    fn the_order_of_a_sum(chips: usize, ty: &str, order: &str) -> Option<String> {
        let text = format!(r#"topology
  level chip device
  level node = chip × {chips}  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{h:6/chip}} {ty}
  chip:ld2: load w ← ext → w : {{h:6/chip, o:2}} {ty}
  chip:m1: matmul x[h/chip], w[h/chip, o] contract=h → y.p : {{o:2}} {ty} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order={order} → y : {{o:2}} {ty} ^  after(chip:m1)
  return y
"#);
        let program = crate::system::Program::of(&moonlet::System::parse("f", &text).unwrap(), &moonlet::ops::known()).unwrap();
        crate::run::Run::new(&program, vec![]).sums()
    }
}
