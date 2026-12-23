//! The names of instructions and values.

use crate::divided::Value;
use crate::plan::shape::local;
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

impl Value {
    /// A value on its way: `y.p` is a partial sum, `y.s` is gathered later, and `y.ss.p` is a partial sum of what `y` is computed from.
    pub(super) fn named(&self, suffix: Option<&str>) -> ValueName {
        let mut name = named(&self.name, suffix);
        name.suffix.splice(0..0, self.suffix.clone());
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::divided::Place;
    use crate::passes::testing::shape;
    use test_case::test_case;

    #[test_case(None, None, "y"; "the value")]
    #[test_case(None, Some("p"), "y.p"; "its partial sum")]
    #[test_case(Some("ss"), None, "y.ss"; "a sum that it is computed from")]
    #[test_case(Some("ss"), Some("p"), "y.ss.p"; "the partial sum of that")]
    fn values_on_their_way(own: Option<&str>, suffix: Option<&str>, want: &str) {
        let value = Value { name: Name::new("y").unwrap(), suffix: own.map(|s| Name::new(s).unwrap()), shape: shape(vec![]), place: Place::default() };
        assert_eq!(value.named(suffix).to_string(), want);
    }

    /// Two series with one name would make two instructions with one name.
    #[test]
    fn series_have_different_names() {
        let all = [Series::Load, Series::Product, Series::Other, Series::Reduce, Series::Gather, Series::Pad, Series::Trim, Series::Send, Series::Loop];
        let names: std::collections::BTreeSet<String> = all.iter().map(|s| s.id(1).to_string()).collect();
        assert_eq!(names.len(), all.len());
    }
}
