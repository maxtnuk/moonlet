use crate::Difference;
use moonlet::error::UnrollError;
use thiserror::Error;

/// Why it cannot be told whether the plan computes what the model does. That is not a difference.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum Unclear {
    #[error("the model has no function `{name}`")]
    NoFunction { name: String },
    /// A rename has a condition that cannot be computed with the instructions there are.
    #[error("{what}")]
    Condition { what: String },
    #[error("{at}: {what} is not known to this comparison")]
    Unknown { at: String, what: String },
    /// The definition of an instruction says what becomes of the axes, and nothing about the values.
    #[error("{at}: nothing says what `{op}` computes. The model does not have it")]
    Op { at: String, op: String },
    #[error("`{op}` cannot be taken on trust, because it is compared")]
    Compared { op: String },
    #[error("no line has the instruction `{op}`, which is to be taken on trust")]
    NoLine { op: String },
    #[error("{at}: `{op}` makes `{value}`, but the model has no value with this name that it could be taken for")]
    NoValue { at: String, op: String, value: String },
    /// Both lines have the same instruction, axes and attributes, so one kernel would have to compute both functions.
    #[error("`{op}` cannot be taken on trust, because it must compute two things. At {first}:{}\nAt {second}:{}", indented(.one), indented(.other))]
    TwoMeanings { op: String, first: String, one: String, second: String, other: String },
    /// `moonlet check` finds this too.
    #[error("{at} reads `{value}`, which is not there")]
    Unread { at: String, value: String },
    /// A line is not in the model, but the plan can still compute the same in another way.
    #[error("{}. The result can still be the same", .0.problem.message)]
    Unproven(Box<Difference>),
    #[error(transparent)]
    Unroll(#[from] UnrollError),
}

impl Unclear {
    pub(crate) fn unknown(at: impl ToString, what: impl Into<String>) -> Unclear {
        Unclear::Unknown { at: at.to_string().trim_end().to_string(), what: what.into() }
    }

    /// The system reads a value that is not there, or its loops cannot be written out, so no tool can run it.
    pub fn is_broken(&self) -> bool {
        match self {
            Unclear::Unread { .. } => true,
            Unclear::Unroll(e) => matches!(e, UnrollError::Line { .. } | UnrollError::Value { .. } | UnrollError::Body { .. }),
            _ => false,
        }
    }
}

fn indented(text: &str) -> String {
    text.lines().map(|l| format!("\n  {l}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{Name, ValueName};
    use test_case::test_case;

    #[test_case(Unclear::Unroll(UnrollError::TooLong { most: 1 }) => false; "too long to write out")]
    #[test_case(Unclear::Unroll(UnrollError::Value { value: Box::new(ValueName { base: Name::new("x").unwrap(), layer: None, suffix: vec![] }) }) => true; "two values with one name")]
    #[test_case(Unclear::Unread { at: "chip:e1".into(), value: "x".into() } => true; "a value that is not there")]
    #[test_case(Unclear::Op { at: "chip:e1".into(), op: "both".into() } => false; "an instruction that is not known")]
    fn a_system_that_is_broken(why: Unclear) -> bool {
        why.is_broken()
    }
}
