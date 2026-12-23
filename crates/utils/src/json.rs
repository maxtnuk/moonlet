//! The pieces of the JSON that commands print, made without a library.

use std::fmt::Display;

/// A JSON string.
pub fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

/// A JSON number, or a string for `NaN` and infinity, which JSON does not have.
pub fn number(x: f64) -> String {
    if x.is_finite() { format!("{x:?}") } else { format!("\"{x}\"") }
}

/// A JSON array of what is already JSON.
pub fn list(items: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", items.into_iter().collect::<Vec<_>>().join(", "))
}

/// What is already JSON, or `null`.
pub fn or_null(x: Option<impl Display>) -> String {
    x.map_or("null".to_string(), |x| x.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_string_cannot_hold_is_escaped() {
        assert_eq!(text("a \"b\" \\ c\n\t\u{1f} é"), r#""a \"b\" \\ c\u000a\u0009\u001f é""#);
    }

    #[test]
    fn numbers_that_json_lacks_are_strings() {
        assert_eq!([1.0, -0.0, 1e-300, f64::NAN, f64::NEG_INFINITY].map(number), ["1.0", "-0.0", "1e-300", "\"NaN\"", "\"-inf\""]);
    }

    #[test]
    fn nothing_is_null_and_not_a_string() {
        assert_eq!(list([or_null(None::<u64>), or_null(Some(0)), or_null(Some(text("null")))]), r#"[null, 0, "null"]"#);
        assert_eq!(list([]), "[]");
    }
}
