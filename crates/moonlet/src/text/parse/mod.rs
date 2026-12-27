//! Reading IR text. Anything not in canonical form is an error; the crate documentation says why.

mod definition;
mod line;
mod types;

pub(crate) use definition::{op_def, Signs, RULES};
pub(crate) use line::placed;
pub(crate) use types::{binary_name, counted, digit, head, value_name};

use crate::text::code::code;
use crate::error::ParseReason;
use crate::ops::{self, Kind, Op};
use crate::rule::Rule;
use crate::types::{Instr, Name, Type, ValueName};
use line::{instr, op};
use types::ty;
use winnow::combinator::{alt, cut_err, eof, opt, preceded, separated, terminated};
use winnow::error::{AddContext, ErrMode, ParserError};
use winnow::prelude::*;
use winnow::stream::Stream;
use winnow::token::take_while;

impl std::str::FromStr for Instr {
    /// Only the reason, because a line alone has no place. [`crate::System::parse`] adds the file, line and column.
    type Err = ParseReason;
    /// Reads an instruction without its binary. [`Placed`](crate::Placed) reads a whole line. Knows the default table, [`ops::known`].
    fn from_str(line: &str) -> Result<Instr, ParseReason> {
        read(line, instr(&ops::known(), &[])).map_err(|e| e.reason)?.alone()
    }
}

impl Instr {
    /// Refuses a loop, whose body is on the lines that follow.
    pub(crate) fn alone(self) -> Result<Instr, ParseReason> {
        match self.op.kind() {
            Kind::Loop { .. } => Err(ParseReason::Form("a loop consists of several lines, so it can be read only as a part of a file".to_string())),
            _ => Ok(self),
        }
    }
}

impl std::str::FromStr for Op {
    type Err = ParseReason;
    /// Without its name and result: `sort x[tok, hidden] over=hidden`.
    fn from_str(text: &str) -> Result<Op, ParseReason> {
        read(text, op(&ops::known(), &[])).map_err(|e| e.reason)
    }
}

impl std::str::FromStr for Type {
    type Err = ParseReason;
    fn from_str(text: &str) -> Result<Type, ParseReason> {
        read(text, ty(ops::known().dtypes())).map_err(|e| e.reason)
    }
}

impl std::str::FromStr for ValueName {
    type Err = ParseReason;
    fn from_str(s: &str) -> Result<ValueName, ParseReason> {
        read(s, value_name).map_err(|e| e.reason)
    }
}

pub(crate) struct Broken {
    pub(crate) rule: Rule,
    /// From 1, in characters. 0 if the error is about the whole line.
    pub(crate) column: usize,
    pub(crate) reason: ParseReason,
    /// Bytes from the place of the error to the end of the line.
    pub(crate) left: usize,
    /// The text that has to be there, if it can be only one. For a field it is the key with the `=`: `over=`.
    pub(crate) want: Option<&'static str>,
    /// The text does not say what would be right, only what is expected.
    pub(crate) expected: bool,
}

/// The error inside the parsers. Trying an alternative makes one and throws it away, so it holds no formatted text;
/// [`read`] adds the column and the text found.
#[derive(Debug)]
pub(crate) struct Fail {
    /// Bytes from the place of the error to the end of the line.
    left: usize,
    rule: Rule,
    why: Why,
}

#[derive(Debug, Clone)]
pub(crate) enum Why {
    /// Named by a parser around the one that failed.
    Unnamed,
    Text(&'static str),
    Item(&'static str),
    Field(&'static str),
    /// Like `Field`, for a number that some instruction cannot do without.
    Decimal(&'static str),
    /// Like `Field`, for the order of a sum.
    ReduceOrder(&'static str),
    /// The arrow after the fields of this instruction.
    Arrow(&'static str),
    /// Well formed, but not allowed.
    Not(ParseReason),
}

pub(crate) type Res<T> = ModalResult<T, Fail>;

impl<'a> ParserError<&'a str> for Fail {
    type Inner = Fail;
    fn from_input(i: &&'a str) -> Fail {
        Fail { left: i.len(), rule: Rule::F1, why: Why::Unnamed }
    }
    fn into_inner(self) -> Result<Fail, Fail> {
        Ok(self)
    }
}

/// The innermost name stays.
impl<'a> AddContext<&'a str, Why> for Fail {
    fn add_context(mut self, _: &&'a str, _: &<&'a str as Stream>::Checkpoint, why: Why) -> Fail {
        if let Why::Unnamed = self.why {
            self.why = why;
        }
        self
    }
}

/// `at` is the rest of the line, from the mistake on.
pub(crate) fn not<T>(at: &str, rule: Rule, reason: String) -> Res<T> {
    refuse(at, rule, ParseReason::Form(reason))
}

/// Like [`not`], for what is not only a matter of form.
pub(crate) fn refuse<T>(at: &str, rule: Rule, reason: impl Into<ParseReason>) -> Res<T> {
    Err(ErrMode::Cut(Fail { left: at.len(), rule, why: Why::Not(reason.into()) }))
}

fn under<'a, T>(rule: Option<Rule>, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, T, ErrMode<Fail>> {
    item.map_err(move |e: ErrMode<Fail>| e.map(|f| Fail { rule: rule.unwrap_or(f.rule), ..f }))
}

pub(crate) fn read<'a, T>(line: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> Result<T, Broken> {
    terminated(item, eof.context(Why::Item("end of line"))).parse(line).map_err(|e| {
        let Fail { left, rule, why } = e.into_inner();
        let (before, rest) = line.split_at(line.len() - left);
        let column = before.chars().count() + 1;
        let found = match rest.char_indices().nth(40) {
            _ if rest.is_empty() => "end of line".to_string(),
            Some((i, _)) => code(format!("{}…", rest[..i].escape_debug())),
            None => code(rest.escape_debug()),
        };
        let want = match why {
            Why::Text(t) | Why::Field(t) | Why::Decimal(t) | Why::ReduceOrder(t) => Some(t),
            Why::Arrow(_) => Some(" → "),
            _ => None,
        };
        let form = match why {
            Why::Unnamed => format!("unexpected {found}"),
            Why::Text(t) => format!("expected `{t}`, found {found}"),
            Why::Item(t) => format!("expected {t}, found {found}"),
            Why::Field(key) => format!("missing field `{key}` (before {found})"),
            Why::Decimal(key) => format!("missing field `{key}` (before {found}); add the number, for example `{key}1e-5`"),
            Why::ReduceOrder(key) => format!("missing field `{key}` (before {found}); add the order in which the devices of the group are added, for example `{key}[0 1]` for two, or `{key}any` if it does not matter"),
            Why::Arrow(op) => format!("after the fields of `{op}`: expected ` → `, found {found}"),
            Why::Not(reason) => return Broken { rule, column, reason, left, want, expected: false },
        };
        Broken { rule, column, reason: ParseReason::Form(form), left, want, expected: true }
    })
}

// The first character decides between alternatives, so once `after` or `list` has seen its literal, errors are final.

pub(crate) fn text<'a>(t: &'static str) -> impl Parser<&'a str, &'a str, ErrMode<Fail>> {
    t.context(Why::Text(t))
}

/// `item` if `start` comes next.
pub(crate) fn after<'a, T>(start: &'static str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, Option<T>, ErrMode<Fail>> {
    opt(preceded(start, cut_err(item)))
}

/// One or more items separated by `sep`.
pub(crate) fn list<'a, T>(sep: &'static str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, Vec<T>, ErrMode<Fail>> {
    separated(1.., cut_err(item), sep)
}

/// Zero or more items separated by `, `, up to `close`.
fn list0<'a, T>(close: &'static str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, Vec<T>, ErrMode<Fail>> {
    alt((close.map(|_| vec![]), terminated(list(", ", item), text(close))))
}

pub(crate) fn name<'a>(what: &'static str) -> impl Parser<&'a str, Name, ErrMode<Fail>> {
    take_while(1.., Name::allows).verify_map(Name::new).context(Why::Item(what))
}

/// Without leading zeros.
pub(crate) fn num<T: std::str::FromStr>(i: &mut &str) -> Res<T> {
    let at = *i;
    let digits = take_while(1.., '0'..='9').verify(|s: &str| s == "0" || !s.starts_with('0'));
    let s = digits.context(Why::Item("a number")).parse_next(i)?;
    s.parse().or_else(|_| not(at, Rule::F1, format!("number too large: `{s}`")))
}

/// The value of the field that starts with `key` (` axis=`).
fn field<'a, T>(key: &'static str, value: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, T, ErrMode<Fail>> {
    preceded(key.context(Why::Field(key.trim_start())), value)
}

#[cfg(test)]
mod tests {
    use crate::{System, Topology};

    /// Columns count characters, not bytes: `←`, `→` and `▹` before the error count as one each.
    #[test]
    fn columns_count_characters() {
        let line = "  chip:ld1: load W ← ext → W : {hidden:4/chip.a, ffn:16▹18/chip.}";
        let text = format!("topology\n  level chip device\n  level node = chip × 8  nvswitch\n\nprogram\n{line}\n  return W\n");
        let e = System::parse("x.system.moonlet", &text).unwrap_err();
        assert!(e.to_string().starts_with("x.system.moonlet:6:65: expected one letter from a to z, which names a digit of the level, found `}`\n"), "{e}");
        assert_eq!(line.chars().nth(e.column - 1), Some('}'));
    }

    /// The indentation and the binary name count.
    #[test]
    fn columns_are_those_of_the_file() {
        let at = |text: &str| System::parse("x", text).map_err(|e| (e.line, e.column)).unwrap_err();
        let top = "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n";
        assert_eq!(at(&format!("{top}  chip:e1: silu x → y : {{}}\n  return y\n")), (6, 18));
        assert_eq!(at(&format!("{top}  return y z\n")), (6, 11));
        assert_eq!(at(&top.replace("  nvswitch", " nvswitch")), (3, 25));
        assert_eq!(at(&top.replace("× 2", "× two")), (3, 23));
    }

    /// `.topo` text has free spacing; the column is that of the line as written.
    #[test]
    fn columns_of_topology_text_count_all_spaces() {
        let e = Topology::parse("x", "level chip device\n  level   node =  chip  × two  nvswitch # note\n").unwrap_err();
        assert_eq!((e.line, e.column), (2, 27));
    }
}
