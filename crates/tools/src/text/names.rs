//! Names as text, with the layer that they are of.

use moonlet::{Layer, Name, ValueName};

/// What follows a name for its layer. Within the rounds of `round`, the number is written as the distance from it.
pub fn at(layer: &Option<Layer>, round: Option<usize>) -> String {
    match (layer, round) {
        (None, _) => String::new(),
        (Some(Layer::Number(k)), Some(r)) if k == &r => "@l".to_string(),
        (Some(Layer::Number(k)), Some(r)) if k > &r => format!("@l+{}", k - r),
        (Some(Layer::Number(k)), Some(r)) => format!("@l-{}", r - k),
        (Some(Layer::Number(k)), None) => format!("@{k}"),
        (Some(Layer::Loop(l)), _) => format!("@{l}"),
    }
}

/// A value with something else for its layer.
pub fn named(v: &ValueName, at: &str) -> String {
    let suffix: String = v.suffix.iter().map(|s: &Name| format!(".{s}")).collect();
    format!("{}{at}{suffix}", v.base)
}

pub fn value(v: &ValueName, round: Option<usize>) -> String {
    named(v, &at(&v.layer, round))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("x", None => "x"; "no layer")]
    #[test_case("x@7.to1", None => "x@7.to1"; "as it is")]
    #[test_case("x@7.to1", Some(7) => "x@l.to1"; "this round")]
    #[test_case("x@6", Some(7) => "x@l-1"; "the round before")]
    #[test_case("x@9", Some(7) => "x@l+2"; "a later one")]
    fn a_value_in_a_round(name: &str, round: Option<usize>) -> String {
        value(&name.parse().unwrap(), round)
    }
}
