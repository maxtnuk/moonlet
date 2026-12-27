use std::fmt::{self, Display, Formatter};

/// What to do about a problem. The lines of a placement are apart from the words, because not everybody writes them in a file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Help(pub Vec<Words>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Words {
    Text(String),
    /// `node,chip: kv` is `node,chip` and `kv`, `k → chip: h` is `k → chip` and `h`, and `k → whole` is `k →` and `whole`.
    Line { before: String, after: String },
}

impl Help {
    pub fn with(mut self, words: impl Into<Words>) -> Help {
        self.0.push(words.into());
        self
    }
    /// Whether it says nothing. Then it is not shown.
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|w| matches!(w, Words::Text(s) if s.is_empty()))
    }
}

impl Words {
    pub fn line(before: impl Into<String>, after: impl Into<String>) -> Words {
        Words::Line { before: before.into(), after: after.into() }
    }
}

impl From<String> for Words {
    fn from(s: String) -> Words {
        Words::Text(s)
    }
}

impl From<&str> for Words {
    fn from(s: &str) -> Words {
        Words::Text(s.to_string())
    }
}

impl<T: Into<Words>> From<T> for Help {
    fn from(words: T) -> Help {
        Help(vec![words.into()])
    }
}

/// One text, with the lines as they are in a file, between backticks.
impl Display for Help {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.0.iter().try_for_each(|w| match w {
            Words::Text(s) => f.write_str(s),
            line => write!(f, "`{line}`"),
        })
    }
}

impl Display for Words {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Words::Text(s) => f.write_str(s),
            Words::Line { before, after } if before.ends_with('→') => write!(f, "{before} {after}"),
            Words::Line { before, after } => write!(f, "{before}: {after}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("k →", "whole", "k → whole"; "after an arrow")]
    #[test_case("k → chip", "h", "k → chip: h"; "after an arrow and a level")]
    #[test_case("node,chip", "kv", "node,chip: kv"; "after levels")]
    fn lines(before: &str, after: &str, want: &str) {
        assert_eq!(Help::from("write ").with(Words::line(before, after)).with(", or not").to_string(), format!("write `{want}`, or not"));
    }

    #[test]
    fn nothing_to_say() {
        assert!(Help::default().is_empty() && Help::from("").is_empty() && !Help::from(Words::line("k →", "whole")).is_empty());
    }
}
