//! One line and its surroundings, for instructions with conditions of their own.

use super::{join, Checker, Levels, Rule, State, Transfer};
use crate::types::{BinaryName, Instr, Name, Type, ValueName};

/// A line of the program that is being checked.
pub struct Line<'a> {
    pub(super) checker: &'a Checker<'a>,
    /// The place of the line.
    pub(super) at: usize,
}

impl<'a> Line<'a> {
    pub fn instr(&self) -> &'a Instr {
        &self.checker.all[self.at].instr
    }

    /// The type of the value that operand `k` reads. `None` if no line makes it.
    pub fn input(&self, k: usize) -> Option<&'a Type> {
        self.checker.made(&self.instr().op.operands().get(k)?.value)
    }

    /// The line that makes a value. `None` too for what a loop carries, which has a new one in every round.
    pub fn maker(&self, v: &ValueName) -> Option<&'a Instr> {
        self.checker.maker(v)
    }

    /// The lines that read a value.
    pub fn readers(&self, v: &ValueName) -> impl Iterator<Item = &'a Instr> {
        let all = &self.checker.all;
        self.checker.readers.get(v).into_iter().flatten().map(|r| &all[*r].instr)
    }

    /// Whether the lines that this one stands among, inside of a loop, yield the value.
    pub fn yielded(&self, v: &ValueName) -> bool {
        self.checker.yields().contains(v)
    }

    /// The binary of the line.
    pub fn binary(&self) -> &'a BinaryName {
        &self.checker.all[self.at].binary
    }

    /// The levels of the topology.
    pub fn levels(&self) -> &'a Levels {
        self.checker.levels
    }

    /// L8, for whatever reduces over `level`: partial sums over the levels inside it are reduced first.
    pub fn inner_first(&self, level: &Name, t: &mut Transfer) {
        let Some(x) = self.input(0) else { return };
        let mut other = State::of(x).partial;
        other.retain(|d| self.levels().inside(&d.level, level));
        if !other.is_empty() {
            t.bad(Rule::L8, format!("+{} is an inner level and must be reduced before {level}", join(&other)));
        }
    }
}
