//! What a run was found to do, before it is an answer. What has to come first, and what is said already, follows from the [`Kind`] and never from
//! the text, so that a text can be changed alone.

use crate::Finding;
use crate::compute::{Proof, Shown};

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
    /// The line that did something else, and not only one where that shows. `why` and `early` are those of [`crate::compute::Lost`].
    Cause { why: String, early: bool, shown: Shown },
    Other,
}

impl Found {
    /// Whether this rank has a part of a sum here, and nothing else is said of it.
    pub(super) fn is_part_at(&self, place: &str) -> bool {
        self.finding.place == place && matches!(self.kind, Kind::Part | Kind::Cause { early: true, shown: Shown::Here, .. })
    }
}
