//! The names of values and functions in the source.

use moonlet::ValueName;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;

/// The keywords of Rust, which cannot be the names of values.
const KEYWORDS: &str = "Self abstract as async await become box break const continue crate do dyn else enum extern false final fn for gen if impl in let loop macro \
    match mod move mut override priv pub ref return self static struct super trait true try type typeof union unsafe unsized use \
    virtual where while yield";

/// A Rust name for every value: `y.p` is `y_p`. If two values would get the same name, the later one gets a number.
pub(super) fn names<'a>(values: impl Iterator<Item = &'a ValueName>) -> HashMap<&'a ValueName, String> {
    let mut used: HashSet<String> = KEYWORDS.split_whitespace().map(|s| s.to_string()).collect();
    let mut names = HashMap::new();
    for v in values {
        let mut name: String = plain(v);
        if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
            name.insert(0, 'v');
        }
        let free = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}"))).find(|n| !used.contains(n)).expect("endless");
        used.insert(free.clone());
        names.insert(v, free);
    }
    names
}

pub(crate) fn plain(v: impl Display) -> String {
    v.to_string().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

/// The functions that compute. Lines of the IR with the same code share one, such as those of the layers of a model.
#[derive(Default)]
pub(super) struct Functions {
    /// The names, by the mnemonic and everything after the name.
    names: HashMap<(String, String), String>,
    pub text: String,
}

impl Functions {
    pub fn name(&mut self, mnemonic: &str, code: String) -> String {
        let key = (plain(mnemonic), code);
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let name = format!("{}_{}", key.0, self.names.keys().filter(|k| k.0 == key.0).count() + 1);
        self.text.push_str(&format!("\nfn {name}{}", key.1));
        self.names.insert(key, name.clone());
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_get_different_names() {
        let values: Vec<ValueName> = ["y.p", "y_p", "W", "match", "d", "_", "2x", "가", "a@1.to1", "Some"].iter().map(|v| v.parse().unwrap()).collect();
        let names = names(values.iter());
        let got: Vec<_> = values.iter().map(|v| names[v].as_str()).collect();
        assert_eq!(got, ["y_p", "y_p_2", "W", "match_2", "d", "v_", "v2x", "v__2", "a_1_to1", "Some"]);
    }

    /// Instructions with other sizes, or with another name, have functions of their own.
    #[test]
    fn functions_are_shared_by_their_code() {
        let mut f = Functions::default();
        let mut name = |mnemonic, code: &str| f.name(mnemonic, code.to_string());
        assert_eq!([name("mul", "(a)"), name("mul", "(b)"), name("mul_1", "(a)"), name("mul", "(a)")], ["mul_1", "mul_2", "mul_1_1", "mul_1"]);
        assert_eq!(f.text, "\nfn mul_1(a)\nfn mul_2(b)\nfn mul_1_1(a)");
    }
}
