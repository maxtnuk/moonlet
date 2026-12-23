//! The names of instructions and values.

use crate::passes::divided::local;
use moonlet::{Name, ValueName};

/// What an instruction is called: `m1` is the first product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Series {
    Load,
    Product,
    Other,
    Reduce,
    Gather,
    Pad,
    Trim,
    Send,
    Loop,
}

impl Series {
    pub(super) fn id(self, number: usize) -> Name {
        let s = match self {
            Series::Load => "ld",
            Series::Product => "m",
            Series::Other => "e",
            Series::Reduce => "ar",
            Series::Gather => "ag",
            Series::Pad => "pd",
            Series::Trim => "tr",
            Series::Send => "sd",
            Series::Loop => "lp",
        };
        Name::new(&format!("{s}{number}")).expect("letters and digits")
    }
}

/// `W.pd` is the input W with the padding that the placement needs.
pub(super) const PADDED: &str = "pd";

pub(super) fn named(name: &Name, suffix: Option<&str>) -> ValueName {
    let suffix = suffix.map(|s| Name::new(s).expect("letters and digits"));
    ValueName { suffix: suffix.into_iter().collect(), ..local(name) }
}

/// A value on its way: `y.p` is a partial sum, `y.s` is gathered later, and `y.ss.p` is a partial sum of what `y` is computed from.
pub(super) fn named_as(value: &crate::passes::divided::Value, suffix: Option<&str>) -> ValueName {
    let mut name = named(&value.name, suffix);
    name.suffix.splice(0..0, value.suffix.clone());
    name
}
