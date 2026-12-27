//! What is known of the tensors of one rank.

use crate::cells::number::elem;
use crate::compute::{Known, Lost, Step};
use crate::log::{Event, Tensor};
use crate::run::{Rank, State};
use crate::system::Program;
use crate::system::chains::Reader;
use std::collections::HashMap;

impl Rank {
    /// Whether it is not known which line of the system one of its calls is. It could be any then.
    pub(super) fn went_wrong(&self) -> bool {
        self.started.iter().any(|s| s.call.op != "c10d::barrier" && !s.single && (s.given.is_err() || s.made.iter().flatten().any(|m| matches!(m, State::Lost(_)))))
    }

    pub(super) fn read(&self, t: &Tensor, place: &str, program: &Program, reader: Reader) -> Known {
        if let Some(e) = self.shared.get(&t.memory) {
            return Err(e.clone());
        }
        match self.states.get(&t.id) {
            Some(State::Is(all)) if all.iter().all(|p| p.shape() == t.shape) => Ok(all.clone()),
            Some(State::Is(all)) => Err(Lost::new(false, format!("{} in the shape {:?}, which the recording does not explain", program.name(&all[0]), t.shape), place)),
            Some(State::Lost(e)) => Err(e.clone()),
            Some(State::Step(s)) => Err(s.lost(program, reader, place)),
            Some(State::Waiting(k)) => {
                let s = &self.started[*k];
                Err(match &s.asked {
                    Some(how) => Lost::new(false, format!("the result of the `{}` at {}, of which the program found out with `{how}` whether it is done", s.name(), s.call.place), place),
                    None => Lost::new(s.moves.is_some() || s.spread.is_some(), format!("the result of the `{}` at {} is used before it is waited for", s.name(), s.call.place), place),
                })
            }
            None => Err(Lost::new(false, format!("a tensor `{}{:?}` that the recording does not explain", elem(&t.dtype), t.shape), place)),
        }
    }

    pub(super) fn step(&self, t: &Tensor) -> Option<Step> {
        match self.states.get(&t.id) {
            Some(State::Step(s)) if !self.shared.contains_key(&t.memory) => Some(s.clone()),
            _ => None,
        }
    }

    pub(super) fn put(&mut self, t: &Tensor, state: State) {
        self.memory.entry(t.memory).or_default().insert(t.id);
        self.nodes.remove(&t.id);
        self.states.insert(t.id, state);
    }

    /// Whether no other tensor has its memory.
    pub(super) fn is_alone(&self, t: &Tensor) -> bool {
        self.memory.get(&t.memory).is_none_or(|all| all.iter().all(|id| *id == t.id))
    }

    /// The cells of `t` change. No value of the system is found for other tensors on the same memory.
    pub(super) fn write(&mut self, t: &Tensor, state: State, place: &str) {
        for other in self.memory.get(&t.memory).cloned().unwrap_or_default() {
            let e = Lost::new(false, "memory that was written through another tensor", place);
            self.nodes.remove(&other);
            self.states.insert(other, if let State::Waiting(k) = state { State::Waiting(k) } else { State::Lost(e) });
        }
        self.put(t, state);
    }

    /// `t` is the input `name`, and of what was made of its memory before the log cannot say what it is: `x = X[2:4]; log.input("x", X)`.
    pub(super) fn named_late(&mut self, name: &str, t: &Tensor) {
        let others: Vec<usize> = self.memory.get(&t.memory).into_iter().flatten().copied().filter(|id| *id != t.id).collect();
        if others.is_empty() {
            return;
        }
        let inputs: HashMap<usize, &String> = self.given.iter().map(|(n, id)| (*id, n)).collect();
        // a tensor from before the log has no line, so its views are found by the lines that made them
        let mut of: HashMap<usize, &str> = HashMap::new();
        for e in &self.log.events[..self.at] {
            let Event::Op { call, out } = e else { continue };
            let Some(from) = call.args.first().and_then(|a| a.1.tensor()).filter(|x| x.memory == t.memory) else { continue };
            let Some(place) = (if from.id == t.id { Some(call.place.as_str()) } else { of.get(&from.id).copied() }) else { continue };
            of.extend(out.tensors().into_iter().filter(|(x, _)| x.memory == t.memory && x.id != t.id).map(|(x, _)| (x.id, place)));
        }
        for other in &others {
            let Some(State::Lost(e)) = self.states.get_mut(other) else { continue };
            let (why, place, help) = match (inputs.get(other), of.get(other)) {
                (Some(own), _) => (format!("the input `{own}`, which has memory of the input `{name}`"), "", "give `rec.input` a copy of one of them, and compute with the copy".into()),
                (None, Some(place)) => (format!("a view of `{name}` from before the recording had `{name}` as an input"), *place, format!("call `rec.input({name:?}, …)` before this line")),
                (None, None) => (format!("another tensor with memory of the input `{name}`"), "", "call `rec.input` with the whole tensor, before the program cuts it".into()),
            };
            *e = Lost { help: Some(help.into()), ..Lost::new(false, why, place) };
        }
    }

    /// The rank waited for its collective `k`. `false` if not all ranks were there yet.
    pub(super) fn waited(&mut self, k: usize) -> bool {
        let Some(made) = self.started[k].made.clone() else { return false };
        if !std::mem::replace(&mut self.started[k].waited, true) {
            let (targets, place) = (self.started[k].targets.clone(), self.started[k].call.place.clone());
            // something else may have been written there since
            let still: Vec<bool> = targets.iter().map(|t| matches!(self.states.get(&t.id), Some(State::Waiting(j)) if *j == k)).collect();
            let nodes = self.started[k].nodes.clone();
            for (j, ((t, known), still)) in targets.iter().zip(made).zip(still).enumerate() {
                if still {
                    self.write(t, known, &place);
                    self.makers.insert(t.id, place.clone());
                    nodes.get(j).copied().flatten().and_then(|n| self.nodes.insert(t.id, n));
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::{Answer, follow};
    use test_case::test_case;

    const LATE: &str = "f.py:1: a view of `x` from before the recording had `x` as an input\n  note: the `all_reduce` at f.py:3 gets what comes from this / call `rec.input(\"x\", …)` before this line";
    const CUT: &str = "aten::slice(self=%0:float32[8,4]&0, dim=0, start=A, end=B, step=1) -> %1:float32[4,4]&0 @ f.py:1; ";
    const ALL: &str = "input x %0:float32[8,4]&0 at [0,0]; ";
    const OWN: &str = "input x %1:float32[4,4]&0 at [A,0]; ";
    const SUM: &str = "aten::sum(self=%1, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:2; ";
    const OF_ALL: &str = "aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:2; ";

    /// The first finding and its help. A rank adds up its 4 of the 8 rows of `x`.
    #[test_case(&[ALL, CUT, SUM] => "matches"; "before the cut")]
    #[test_case(&[CUT, ALL, SUM] => LATE; "after the cut")]
    #[test_case(&["aten::t(self=%0:float32[8,4]&0) -> %3:float32[4,8]&0 @ f.py:1; aten::slice(self=%3, dim=1, start=A, end=B, step=1) -> %4:float32[4,4]&0 @ f.py:9; aten::t(self=%4) -> %1:float32[4,4]&0 @ f.py:9; ", ALL, SUM] => LATE; "the first of several views")]
    #[test_case(&[CUT, ALL, "aten::slice(self=%0, dim=0, start=A, end=B, step=1) -> %1:float32[4,4]&0 @ f.py:1; ", SUM] => "matches"; "cut again")]
    #[test_case(&[CUT, OWN, SUM] => "matches"; "only the piece")]
    #[test_case(&["aten::clone(self=%5:float32[8,4]&5, memory_format=none) -> %0:float32[8,4]&0 @ f.py:0; ", CUT, OWN, OF_ALL] => "f.py:3: `all_reduce` of something else than the plan has: another tensor with memory of the input `x` / call `rec.input` with the whole tensor, before the program cuts it"; "the whole of a piece")]
    #[test_case(&[CUT, ALL, "aten::mul_(self=!%0, other=2) -> %0 @ f.py:2; ", SUM] => "f.py:2: memory that was written through another tensor\n  note: the `all_reduce` at f.py:3 gets what comes from this / "; "written after that")]
    #[test_case(&[CUT, "input z %1:float32[4,4]&0; ", ALL, SUM] => "f.py:3: `all_reduce` of something else than the plan has: the input `z`, which has memory of the input `x` / give `rec.input` a copy of one of them, and compute with the copy"; "two inputs")]
    fn an_input_after_its_view(steps: &[&str]) -> String {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f32
  chip:e1: sum x[tok/chip, h] over=tok → y.p : {h:4} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {h:4} f32 ^  after(chip:e1)
  return y
"#;
        let log = |r: usize| {
            let own = steps.concat().replace("=A", &format!("={}", 4 * r)).replace("=B", &format!("={}", 4 * r + 4)).replace("[A", &format!("[{}", 4 * r)).replace("; ", "\n");
            (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
{own}begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:3
waited 0
result %9 @ f.py:4
finished
"#))
        };
        let found = match follow(&moonlet::System::parse("s", system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Unclear(found) => found,
            Answer::Matches(_) => return "matches".into(),
            other => panic!("{other:?}"),
        };
        let f = found.iter().find(|f| !f.place.is_empty() && !f.text.contains("z is not")).unwrap();
        format!("{}: {} / {}", f.place, crate::message::tests::said(f), f.help.clone().unwrap_or_default())
    }
}
