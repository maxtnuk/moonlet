//! What an instruction can ask about the line that it is in, to check conditions of its own.

use super::{join, Checker, InferredResult, Levels, Rule, State};
use crate::types::{BinaryName, Instr, Name, Type, ValueName};

pub struct Line<'a> {
    pub(super) checker: &'a Checker<'a>,
    pub(super) at: usize,
}

impl<'a> Line<'a> {
    pub fn instr(&self) -> &'a Instr {
        &self.checker.all[self.at].instr
    }

    /// `None` if no line makes the value that operand `k` reads.
    pub fn input(&self, k: usize) -> Option<&'a Type> {
        self.checker.made(&self.instr().op.operands().get(k)?.value)
    }

    /// `None` too for what a loop carries, which has a new one in every round.
    pub fn maker(&self, v: &ValueName) -> Option<&'a Instr> {
        self.checker.maker(v)
    }

    pub fn readers(&self, v: &ValueName) -> impl Iterator<Item = &'a Instr> {
        let all = &self.checker.all;
        self.checker.readers.get(v).into_iter().flatten().map(|r| &all[*r].instr)
    }

    /// Whether the body that the line is in yields `v`. `false` outside of loops.
    pub fn yielded(&self, v: &ValueName) -> bool {
        self.checker.yields().contains(v)
    }

    pub fn binary(&self) -> &'a BinaryName {
        &self.checker.all[self.at].binary
    }

    pub fn levels(&self) -> &'a Levels {
        self.checker.levels
    }

    /// L8, for whatever reduces over `level`: partial sums over the levels inside it are reduced first.
    pub fn inner_first(&self, level: &Name, t: &mut InferredResult) {
        let Some(x) = self.input(0) else { return };
        let mut other = State::of(x).partial;
        other.retain(|d| self.levels().inside(&d.level, level));
        if !other.is_empty() {
            t.bad(Rule::L8, format!("`+{}` is an inner level and must be reduced before `{level}`", join(&other)));
        }
    }
}
