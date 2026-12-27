//! What a run was found to do, before it is an answer. What has to come first, and what is said already, follows from the [`Kind`] and never from
//! the text, so that a text can be changed alone.

use crate::Finding;
use crate::compute::{Proof, Shown, Unknown};
use crate::message::Message;
use moonlet_same::Id;

pub(super) struct Found {
    pub(super) proof: Proof,
    pub(super) kind: Kind,
    pub(super) finding: Finding,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Kind {
    /// A cell of a result differs, which does not say why.
    Cell,
    /// The result is a part of a sum.
    Part,
    /// The line that did something else, and not only one where that shows. The fields are those of [`crate::compute::Lost`].
    Cause { why: Message, early: bool, shown: Shown, turned: Option<Id>, unknown: Option<Box<Unknown>> },
    /// An `all_gather` of this value once more than in the plan.
    GatheredAgain(Id),
    /// Equal parts of a sum are counted several times. The program can divide by their number later.
    Copies,
    Other,
}

impl Found {
    pub(super) fn says(&self, message: &Message) -> bool {
        let f = &self.finding;
        (&f.text, &f.shapes, &f.notes) == (&message.text, &message.shapes, &message.notes)
    }

    /// Whether this rank has a part of a sum here, and nothing else is said of it.
    pub(super) fn is_part_at(&self, place: &str) -> bool {
        self.finding.place == place && matches!(self.kind, Kind::Part | Kind::Cause { early: true, shown: Shown::Here, .. })
    }
}

/// Where the wrong order of the pieces of a value is said, if an `all_gather` too many of it is said first. That one changes no number.
pub(super) fn wrong_order(found: &[Found], least: Proof) -> Option<usize> {
    let Kind::GatheredAgain(id) = found.first()?.kind else { return None };
    found.iter().position(|f| f.proof >= least && matches!(f.kind, Kind::Cause { turned: Some(t), .. } if t == id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const AGAIN: (Proof, Kind) = (Proof::Off, Kind::GatheredAgain(1));

    fn turned(proof: Proof, turned: Option<Id>) -> (Proof, Kind) {
        (proof, Kind::Cause { why: "".into(), early: false, shown: Shown::There, turned, unknown: None })
    }

    #[test_case(&[AGAIN, (Proof::Off, Kind::Cell), turned(Proof::Off, None), turned(Proof::Off, Some(1))] => Some(3); "of the same value")]
    #[test_case(&[AGAIN, turned(Proof::Off, Some(2))] => None; "of another value")]
    #[test_case(&[AGAIN, turned(Proof::Open, Some(1))] => None; "not sure")]
    #[test_case(&[(Proof::Off, Kind::Cell), AGAIN, turned(Proof::Off, Some(1))] => None; "something else is first")]
    fn the_wrong_order_first(all: &[(Proof, Kind)]) -> Option<usize> {
        let found = |(proof, kind): &(Proof, Kind)| Found { proof: *proof, kind: kind.clone(), finding: Finding { sure: false, ranks: vec![0], place: String::new(), text: String::new(), shapes: vec![], notes: vec![], help: None } };
        wrong_order(&all.iter().map(found).collect::<Vec<_>>(), Proof::Off)
    }
}
