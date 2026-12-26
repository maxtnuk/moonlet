//! What is known of the tensors of one rank.

use crate::cells::number::elem;
use crate::compute::{Known, Lost, Step};
use crate::log::Tensor;
use crate::run::{Rank, State};
use crate::system::Program;
use crate::system::chains::Reader;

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
            Some(State::Is(all)) => Err(Lost::new(false, format!("{} in the shape {:?}, which the log does not explain", program.name(&all[0]), t.shape), place)),
            Some(State::Lost(e)) => Err(e.clone()),
            Some(State::Step(s)) => Err(s.lost(program, reader, place)),
            Some(State::Waiting(k)) => {
                let s = &self.started[*k];
                Err(match &s.asked {
                    Some(how) => Lost::new(false, format!("the result of the {} at {}, of which the program found out with {how} whether it is done", s.name(), s.call.place), place),
                    None => Lost::new(s.moves.is_some() || s.spread.is_some(), format!("the result of the {} at {} is used before it is waited for", s.name(), s.call.place), place),
                })
            }
            None => Err(Lost::new(false, format!("a tensor {}{:?} that the log does not explain", elem(&t.dtype), t.shape), place)),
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
