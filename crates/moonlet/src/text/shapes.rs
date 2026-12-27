//! Shapes under the first line of an error, one in each line, with marks under the axes that are wrong:
//!
//! ```
//! let (message, shapes) = moonlet::shapes::apart("+", &["tok", "hidden"], &["tok", "ffn"]);
//! assert_eq!(message, "`hidden` and `ffn` do not match in `+`");
//! assert_eq!(moonlet::shapes::draw(&shapes), "
//!   left    {tok, hidden}
//!                 ^^^^^^   not in the right side
//!   right   {tok, ffn}
//!                 ^^^      not in the left side
//! "[1..]);
//! ```

use super::code::codes;
use crate::Type;
use moonlet_utils::text::width;
use std::fmt::Display;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Row {
    /// What has it: `left`, `result`.
    pub name: String,
    pub axes: Vec<String>,
    /// Which of the axes are wrong, in order.
    pub wrong: Vec<usize>,
    /// What is wrong with them. It can be empty.
    pub note: String,
    /// `{}`, or `[]` for an array, whose axes have only sizes.
    pub brackets: [char; 2],
    /// What the type says besides, such as ` f32`.
    pub after: String,
}

impl Row {
    pub fn new(name: impl Into<String>, axes: &[impl Display]) -> Row {
        Row { name: name.into(), axes: axes.iter().map(|a| a.to_string()).collect(), wrong: vec![], note: String::new(), brackets: ['{', '}'], after: String::new() }
    }

    pub fn array(name: impl Into<String>, sizes: &[usize]) -> Row {
        Row { brackets: ['[', ']'], ..Row::new(name, sizes) }
    }

    /// With the sizes and how each axis is divided, and what follows the axes.
    pub fn of_type(name: impl Into<String>, ty: &Type) -> Row {
        let after = ty.to_string().split_once('}').map_or(String::new(), |(_, after)| after.to_string());
        Row { after, ..Row::new(name, &ty.axes) }
    }

    pub fn wrong(mut self, wrong: impl Fn(&str) -> bool) -> Row {
        self.wrong = (0..self.axes.len()).filter(|k| wrong(&self.axes[*k])).collect();
        self
    }

    pub fn note(mut self, note: &str) -> Row {
        self.note = note.to_string();
        self
    }

    fn those(&self) -> impl Iterator<Item = &str> {
        self.wrong.iter().map(|k| self.axes[*k].as_str())
    }

    /// The line under the shape, from its bracket on.
    fn marks(&self) -> String {
        let mut line = String::from(" ");
        for (k, a) in self.axes.iter().enumerate() {
            line += &if self.wrong.contains(&k) { "^" } else { " " }.repeat(width(a));
            line += "  ";
        }
        line.truncate(line.trim_end().len());
        line
    }
}

/// The lines of the shapes, each with its end.
pub fn draw(all: &[Row]) -> String {
    let names = all.iter().map(|s| width(&s.name)).max().unwrap_or(0) + 3;
    let marks: Vec<String> = all.iter().map(Row::marks).collect();
    let notes = marks.iter().map(|m| m.len()).max().unwrap_or(0) + 3;
    let mut out = String::new();
    for (s, marks) in all.iter().zip(marks) {
        let [open, close] = s.brackets;
        out += &format!("  {}{}{open}{}{close}{}\n", s.name, " ".repeat(names - width(&s.name)), s.axes.join(", "), s.after);
        if !marks.is_empty() {
            out += format!("  {}{marks:notes$}{}", " ".repeat(names), s.note).trim_end();
            out.push('\n');
        }
    }
    out
}

/// Two sides of `what`, and each has an axis that the other does not have.
pub fn apart(what: &str, left: &[impl Display], right: &[impl Display]) -> (String, Vec<Row>) {
    let [left, right] = differ(Row::new("left", left), Row::new("right", right));
    let message = format!("{} and {} do not match in `{what}`", codes(left.those()), codes(right.those()));
    (message, vec![left.note("not in the right side"), right.note("not in the left side")])
}

/// `what`, such as ``the result of `f` ``, has the axes of `found` in place of those of `want`. The order of axes says nothing.
pub fn mismatch(what: &str, want: Row, found: Row) -> (String, Vec<Row>) {
    let [want, found] = differ(want, found);
    (instead(what, &want, &found), vec![want, found])
}

/// The same for rows whose wrong axes are known, such as those of a function whose axes have other names than the axes of its caller.
pub fn instead(what: &str, want: &Row, found: &Row) -> String {
    match (want.wrong.len(), found.wrong.len()) {
        (0, 0) => format!("{what} has another type"),
        (_, 0) => format!("{what} has no {}", counted(want.those())),
        (0, _) => format!("{what} should not have the {}", counted(found.those())),
        _ => format!("{what} has {} instead of {}", codes(found.those()), codes(want.those())),
    }
}

/// An array for `what`, and the axes with their sizes that it should have.
pub fn sizes(what: &str, given: &[usize], axes: &[(String, usize)]) -> (String, Vec<Row>) {
    let mut rows = vec![Row::array("given", given), Row::new("needed", &axes.iter().map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>())];
    if given.len() != axes.len() {
        let needed = if axes.is_empty() { "should be one number".to_string() } else { format!("needs {}", counted(axes.iter().map(|a| a.0.as_str()))) };
        let n = given.len();
        return (format!("{what} has {n} {}, but {needed}", if n == 1 { "axis" } else { "axes" }), rows);
    }
    let wrong: Vec<usize> = (0..given.len()).filter(|k| given[*k] != axes[*k].1).collect();
    let each = wrong.iter().map(|k| format!("{} along `{}` instead of {}", given[*k], axes[*k].0, axes[*k].1));
    rows.iter_mut().for_each(|r| r.wrong = wrong.clone());
    (format!("{what} has the size {}", each.collect::<Vec<_>>().join(", and ")), rows)
}

fn differ(a: Row, b: Row) -> [Row; 2] {
    let (of_a, of_b) = (a.axes.clone(), b.axes.clone());
    [a.wrong(|x| !of_b.iter().any(|y| y == x)), b.wrong(|x| !of_a.iter().any(|y| y == x))]
}

/// ``axis `tok` ``, ``axes `tok`, `hidden` ``
fn counted<'a>(all: impl Iterator<Item = &'a str>) -> String {
    let all: Vec<&str> = all.collect();
    format!("{} {}", if all.len() == 1 { "axis" } else { "axes" }, codes(&all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn said((message, shapes): (String, Vec<Row>)) -> String {
        format!("{message}\n{}", draw(&shapes))
    }

    fn axes(s: &str) -> Vec<&str> {
        s.split_whitespace().collect()
    }

    #[test_case("a b c", "c d" => "`a`, `b` and `d` do not match in `*`
  left    {a, b, c}
           ^  ^   not in the right side
  right   {c, d}
              ^   not in the left side
"; "several axes, and the notes in one column")]
    #[test_case("a b c d e f g h", "h g f e d c b x" => "`a` and `x` do not match in `*`
  left    {a, b, c, d, e, f, g, h}
           ^                        not in the right side
  right   {h, g, f, e, d, c, b, x}
                                ^   not in the left side
"; "eight axes in another order")]
    #[test_case("토큰 h", "길이 h" => "`토큰` and `길이` do not match in `*`
  left    {토큰, h}
           ^^^^   not in the right side
  right   {길이, h}
           ^^^^   not in the left side
"; "characters that take two columns")]
    fn sides(left: &str, right: &str) -> String {
        said(apart("*", &axes(left), &axes(right)))
    }

    #[test_case("tok hidden", "tok ffn" => "it has `ffn` instead of `hidden`
  declared   {tok, hidden}
                   ^^^^^^
  result     {tok, ffn}
                   ^^^
"; "another axis")]
    #[test_case("tok hidden", "" => "it has no axes `tok`, `hidden`
  declared   {tok, hidden}
              ^^^  ^^^^^^
  result     {}
"; "a result without axes")]
    #[test_case("tok", "hidden tok" => "it should not have the axis `hidden`
  declared   {tok}
  result     {hidden, tok}
              ^^^^^^
"; "one too many")]
    fn result(want: &str, found: &str) -> String {
        said(mismatch("it", Row::new("declared", &axes(want)), Row::new("result", &axes(found))))
    }

    #[test_case(&[4, 16], &[("ffn", 16), ("h", 4)] => "`x` has the size 4 along `ffn` instead of 16, and 16 along `h` instead of 4
  given    [4, 16]
            ^  ^^
  needed   {ffn:16, h:4}
            ^^^^^^  ^^^
"; "both sizes")]
    #[test_case(&[8, 3], &[("t", 8), ("h", 4)] => "`x` has the size 3 along `h` instead of 4
  given    [8, 3]
               ^
  needed   {t:8, h:4}
                 ^^^
"; "one size")]
    #[test_case(&[8], &[("t", 8), ("h", 4)] => "`x` has 1 axis, but needs axes `t`, `h`
  given    [8]
  needed   {t:8, h:4}
"; "too few axes")]
    #[test_case(&[1, 1], &[] => "`x` has 2 axes, but should be one number
  given    [1, 1]
  needed   {}
"; "a number")]
    fn arrays(given: &[usize], axes: &[(&str, usize)]) -> String {
        said(sizes("`x`", given, &axes.iter().map(|(a, n)| (a.to_string(), *n)).collect::<Vec<_>>()))
    }

    #[test_case("{t:8, h:4/chip} f32", "{t:8, h:4} f32 ^" => "it has `h:4` instead of `h:4/chip`
  got        {t:8, h:4/chip} f32
                   ^^^^^^^^
  returned   {t:8, h:4} f32 ^
                   ^^^
"; "divided in another way")]
    #[test_case("{t:8} f32 ^", "{t:8} f64 ^" => "it has another type
  got        {t:8} f32 ^
  returned   {t:8} f64 ^
"; "the same axes")]
    fn types(got: &str, returned: &str) -> String {
        said(mismatch("it", Row::of_type("got", &got.parse().unwrap()), Row::of_type("returned", &returned.parse().unwrap())))
    }

    #[test]
    fn nothing_is_wrong() {
        assert_eq!(draw(&[Row::new("ids", &["tok"]).note("not shown")]), "  ids   {tok}\n");
        assert_eq!(draw(&[]), "");
    }
}
