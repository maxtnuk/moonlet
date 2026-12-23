//! Reading IR text. Anything not in canonical form is an error; the crate documentation says why.

use crate::decimal::Decimal;
use crate::dtype::{DTypes, Elem};
use crate::error::{DTypeError, OpError, ParseReason};
use crate::ops::{self, Attr, AttrDef, AttrKind, AxisRule, Clause, Def, Instructions, Kind, Op, OpDef, Pattern, Slot, Var, REST};
use crate::order::{Addend, ReduceOrder};
use crate::rule::Rule;
use crate::sections::{Group, Head, Span};
use crate::system::Placed;
use crate::types::{
    Axis, BinaryName, Bound, Carry, Cond, Coord, Digit, Hop, Instr, InstrId, InstrRef, Layer, Mark, MarkKind, Name, Operand, OperandAxis,
    Placement, Range, ReduceGroup, ReduceOp, Rounds, Size, Type, Value, ValueName,
};
use std::sync::Arc;
use winnow::combinator::{alt, cut_err, delimited, eof, opt, peek, preceded, repeat, separated, terminated};
use winnow::error::{AddContext, ErrMode, ParserError};
use winnow::prelude::*;
use winnow::seq;
use winnow::stream::Stream;
use winnow::token::take_while;

impl std::str::FromStr for Instr {
    /// The reason only. [`crate::System::parse`] adds the file, line and column.
    type Err = ParseReason;
    /// Reads an instruction without its binary. [`Placed`] reads a whole line. Knows the default table, [`ops::known`].
    fn from_str(line: &str) -> Result<Instr, ParseReason> {
        alone(read(line, instr(&ops::known(), &[])).map_err(|e| e.reason)?)
    }
}

impl std::str::FromStr for Op {
    type Err = ParseReason;
    /// Reads an instruction without its name and result: `sort x[tok, hidden] over=hidden`.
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

/// A line that is read without those that follow it.
pub(crate) fn alone(i: Instr) -> Result<Instr, ParseReason> {
    match i.op.kind() {
        Kind::Loop { .. } => Err(ParseReason::Form("a loop consists of several lines, so it can be read only as a part of a file".to_string())),
        _ => Ok(i),
    }
}

// ---------------- errors ----------------

/// What is wrong with one line.
pub(crate) struct Broken {
    pub(crate) rule: Rule,
    /// From 1, in characters. 0 if the error is about the whole line.
    pub(crate) column: usize,
    pub(crate) reason: ParseReason,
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

/// An error at `at`, the rest of the line from there.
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

/// Reads a whole line with `item`.
pub(crate) fn read<'a, T>(line: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> Result<T, Broken> {
    terminated(item, eof.context(Why::Item("end of line"))).parse(line).map_err(|e| {
        let Fail { left, rule, why } = e.into_inner();
        let (before, rest) = line.split_at(line.len() - left);
        let column = before.chars().count() + 1;
        let found = match rest.char_indices().nth(40) {
            _ if rest.is_empty() => "end of line".to_string(),
            Some((i, _)) => format!("'{}…'", rest[..i].escape_debug()),
            None => format!("'{}'", rest.escape_debug()),
        };
        let form = match why {
            Why::Unnamed => format!("unexpected {found}"),
            Why::Text(t) => format!("expected '{t}', found {found}"),
            Why::Item(t) => format!("expected {t}, found {found}"),
            Why::Field(key) => format!("missing field {key} (before {found})"),
            Why::Decimal(key) => format!("missing field {key} (before {found}); add the number, for example {key}1e-5"),
            Why::ReduceOrder(key) => format!("missing field {key} (before {found}); add the order in which the devices of the group are added, for example {key}[0 1] for two, or {key}any if it does not matter"),
            Why::Arrow(op) => format!("after the fields of {op}: expected ' → ', found {found}"),
            Why::Not(reason) => return Broken { rule, column, reason },
        };
        Broken { rule, column, reason: ParseReason::Form(form) }
    })
}

// ---------------- pieces ----------------
// The first character decides between alternatives, so once `after` or `list` has seen its literal, errors are final.

/// Exactly this text.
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

fn axis_name(i: &mut &str) -> Res<Name> {
    name("axis name").parse_next(i)
}

/// A number without leading zeros.
pub(crate) fn num<T: std::str::FromStr>(i: &mut &str) -> Res<T> {
    let at = *i;
    let digits = take_while(1.., '0'..='9').verify(|s: &str| s == "0" || !s.starts_with('0'));
    let s = digits.context(Why::Item("a number")).parse_next(i)?;
    s.parse().or_else(|_| not(at, Rule::F1, format!("number too large: {s}")))
}

/// Padded cells are 0, and no text says so. A number after `start`, as `{0}` in a type or `value=0` after `pad`, is an error of its own.
fn no_value<'a>(start: &'static str, end: &'static str) -> impl Parser<&'a str, (), ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let at = i.trim_start();
        match opt(delimited(start, num::<u64>, end)).parse_next(&mut &**i)? {
            None => Ok(()),
            Some(0) => not(at, Rule::F1, format!("padded cells are always 0, so leave out {}0{end}", start.trim_start())),
            Some(n) => not(at, Rule::PD3, format!("padded cells are always 0, not {n}")),
        }
    }
}

/// The number of parts that padding is for.
fn positive(i: &mut &str) -> Res<usize> {
    let at = *i;
    match num(i)? {
        0 => not(at, Rule::F1, "a multiple of 0 does not exist; expected a number from 1".to_string()),
        n => Ok(n),
    }
}

/// A number that need not be whole. Other forms than the one that is printed can be read too.
fn decimal(key: &str, i: &mut &str) -> Res<Decimal> {
    let at = *i;
    let s: &str = take_while(1.., |c: char| !c.is_whitespace()).context(Why::Item("a number such as 1e-5")).parse_next(i)?;
    Decimal::read(key, s).or_else(|e| refuse(at, Rule::F1, e))
}

/// The value of the field that starts with `key` (` axis=`).
fn field<'a, T>(key: &'static str, value: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, T, ErrMode<Fail>> {
    preceded(key.context(Why::Field(key.trim_start())), value)
}

fn reduce_op(i: &mut &str) -> Res<ReduceOp> {
    let at = *i;
    match name("op").parse_next(i)?.as_str() {
        "sum" => Ok(ReduceOp::Sum),
        x => not(at, Rule::AR3, format!("unknown op={x}")),
    }
}

fn layer(i: &mut &str) -> Res<Option<Layer>> {
    let one = |i: &mut &str| {
        let word = &i[..i.find(|c| !Name::allows(c)).unwrap_or(i.len())];
        match !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
            true => num.map(Layer::Number).parse_next(i),
            false => name("a number or the name of a loop").map(Layer::Loop).parse_next(i),
        }
    };
    after("@", one).parse_next(i)
}

fn instr_id(i: &mut &str) -> Res<InstrId> {
    seq!(InstrId { name: name("instruction name"), layer: layer }).parse_next(i)
}

pub(crate) fn binary_name(i: &mut &str) -> Res<BinaryName> {
    take_while(1.., |c| Name::allows(c) || c == '.').verify_map(BinaryName::new).context(Why::Item("a binary name")).parse_next(i)
}

fn instr_ref(i: &mut &str) -> Res<InstrRef> {
    let mut section = opt(terminated(take_while(1.., Name::allows).verify_map(Name::new), "/"));
    seq!(InstrRef { section: section, binary: binary_name, _: text(":"), id: instr_id }).parse_next(i)
}

pub(crate) fn value_name(i: &mut &str) -> Res<ValueName> {
    let suffix = repeat(0.., preceded(".", cut_err(name("value name suffix"))));
    (name("value name"), layer, suffix).map(|(base, layer, suffix)| ValueName { base, layer, suffix }).parse_next(i)
}

pub(crate) fn digit(i: &mut &str) -> Res<Digit> {
    seq!(Digit { level: name("level name"), part: after("⟨", terminated(num, text("⟩"))) }).parse_next(i)
}

fn coord(i: &mut &str) -> Res<Coord> {
    seq!(Coord { digit: digit, _: text(":"), index: num }).parse_next(i)
}

fn split(i: &mut &str) -> Res<Vec<Digit>> {
    let at = *i;
    if let Some(digits) = after("/(", terminated(list("·", digit), text(")"))).parse_next(i)? {
        return match &digits[..] {
            [d] => not(at, Rule::F1, format!("a single digit is written without parentheses: /({d})")),
            _ => Ok(digits),
        };
    }
    Ok(after("/", digit).parse_next(i)?.into_iter().collect())
}

fn axis(i: &mut &str) -> Res<Axis> {
    let bounded = preceded("..", (num, after("▹×", terminated(positive, no_value("{", "}"))))).map(|(max, padded)| match padded {
        None => Size::UpTo(max),
        Some(parts) => Size::PaddedUpTo { max, parts },
    });
    let known = (num, after("▹", terminated(num, no_value("{", "}")))).map(|(actual, padded)| match padded {
        None => Size::Exact(actual),
        Some(to) => Size::Padded { actual, to },
    });
    let size = after(":", alt((bounded, known))).map(|s| s.unwrap_or(Size::Unknown));
    (axis_name, size, split).map(|(name, size, split)| Axis { name, size, split }).parse_next(i)
}

/// `bf16` or `nvfp4(hidden)`, with the space before it.
fn elem(known: &DTypes, i: &mut &str) -> Res<Elem> {
    let at = *i;
    let Ok(word) = preceded(" ", take_while(1.., Name::allows)).parse_next(i).map_err(|_: ErrMode<Fail>| ()) else {
        return not(at, Rule::DT1, "missing the element type after the axes; add it, for example '{tok:8} f32'".to_string());
    };
    let Some(dtype) = known.find(word) else { return refuse(&at[1..], Rule::DT1, unknown(word, known)) };
    Ok(Elem { dtype, along: after("(", terminated(axis_name, text(")"))).parse_next(i)? })
}

fn unknown(name: &str, known: &DTypes) -> DTypeError {
    DTypeError::Unknown { name: name.to_string(), known: known.names().join(", ") }
}

fn ty<'a>(known: &DTypes) -> impl Parser<&'a str, Type, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let (_, axes) = (text("{"), list0("}", axis)).parse_next(i)?;
        let elem = elem(known, i)?;
        let (placement, owner) = tail(i)?;
        let memory = after(" in ", name("name of a memory")).parse_next(i)?;
        Ok(Type { axes, elem, placement, owner, memory })
    }
}

fn tail(i: &mut &str) -> Res<(Placement, Vec<Coord>)> {
    // a single ` ^` or a list of marks; two spaces precede after, and `, ` another result, so they cannot be confused
    let full = terminated(" ^", peek(alt((eof, " ", ",")))).value(Placement::Full);
    let kind = alt((" ^".value(MarkKind::Replicated), " +".value(MarkKind::Partial)));
    let marks = repeat(0.., (kind, cut_err(digit)).map(|(kind, digit)| Mark { kind, digit })).map(Placement::Marks);
    let owner = repeat(0.., preceded(" @", cut_err(coord)));
    (alt((full, marks)), owner).parse_next(i)
}

fn operand(i: &mut &str) -> Res<Operand> {
    let axis = |i: &mut _| seq!(OperandAxis { name: axis_name, split: split }).parse_next(i);
    seq!(Operand { value: value_name, _: text("["), axes: list0("]", axis) }).parse_next(i)
}

/// `prep on cpu[0]`: what follows `program`.
pub(crate) fn head(i: &mut &str) -> Res<Head> {
    let span = |i: &mut _| (num, after("..", num)).map(|(lo, hi)| hi.map_or(Span::One(lo), |hi| Span::Range(lo, hi))).parse_next(i);
    let mut index = delimited(text("["), list(", ", span), text("]"));
    let mut on = seq!(Group { kind: name("a kind of device"), index: index });
    seq!(Head { name: name("the name of the program"), _: text(" on "), on: on }).parse_next(i)
}

// ---------------- instructions ----------------

/// `chip:ld1: load …`: an instruction line. `file` are the definitions of the file.
pub(crate) fn placed<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Placed, ErrMode<Fail>> {
    move |i: &mut &'a str| seq!(Placed { binary: binary_name, _: text(":"), instr: instr(known, file) }).parse_next(i)
}

fn instr<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Instr, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let (id, _) = (instr_id, text(": ")).parse_next(i)?;
        let op = op(known, file).parse_next(i)?;
        " → ".context(Why::Arrow(op.mnemonic())).parse_next(i)?;
        let value = |i: &mut &'a str| value(known.dtypes(), i);
        let out = value(i)?;
        let mut more = (1..op.results()).map(|_| preceded(text(", "), value).parse_next(i)).collect::<Res<Vec<_>>>()?;
        // what a loop puts together comes after what it carries, and only the body says how much that is
        while matches!(op.kind(), Kind::Loop { .. }) && i.starts_with(", ") {
            more.push(preceded(text(", "), value).parse_next(i)?);
        }
        let after = after("  after(", terminated(list(", ", instr_ref), text(")"))).parse_next(i)?.unwrap_or_default();
        Ok(Instr { id, op, out, more, after, bodies: vec![] })
    }
}

fn value(known: &DTypes, i: &mut &str) -> Res<Value> {
    seq!(Value { name: value_name, _: text(" : "), ty: ty(known) }).parse_next(i)
}

fn op<'a>(known: &Instructions, file: &[Arc<OpDef>]) -> impl Parser<&'a str, Op, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        let at = *i;
        let word = name("instruction").parse_next(i)?;
        let rest = *i;
        text(" ").parse_next(i)?;
        let of_file = || file.iter().find(|d| d.name() == word.as_str()).map(|d| Def::from(d.clone()));
        match known.find(word.as_str()).or_else(of_file) {
            Some(def) => {
                *i = rest;
                text(def.syntax().gap()).parse_next(i)?;
                fields(def, i)
            }
            None => refuse(at, Rule::F2, OpError::Unknown { name: word.as_str().to_string() }),
        }
    }
}

/// The operands and attributes that the syntax of an instruction says.
fn fields(def: Def, i: &mut &str) -> Res<Op> {
    let (at, s) = (*i, def.syntax());
    let mut operands = vec![];
    // only an operand can follow a comma
    while operands.len() < s.operands || s.more && i.starts_with(", ") {
        if !operands.is_empty() {
            text(", ").parse_next(i)?;
        }
        operands.push(if s.bare { value_name.map(|value| Operand { value, axes: vec![] }).parse_next(i)? } else { operand(i)? });
    }
    text(s.tail).parse_next(i)?;
    let mut attrs = vec![];
    for a in &s.attrs {
        if let Some((key, field)) = surplus(s, a, i) {
            return not(i.trim_start(), Rule::F1, format!("{} has no {key}=; remove {field}", s.name));
        }
        attrs.push(under(a.rule, |i: &mut _| attr(a, i)).parse_next(i)?);
    }
    Op::of(def, operands, attrs).or_else(|e| refuse(at, Rule::F1, e))
}

/// A field ` key=value` that the instruction does not have, if the one that has to be here, `a`, comes right after it.
fn surplus<'a>(s: &crate::ops::Syntax, a: &AttrDef, i: &'a str) -> Option<(&'a str, &'a str)> {
    let field = i.strip_prefix(' ')?.split(' ').next()?;
    let (key, _) = field.split_once('=')?;
    let there = !a.text.trim().is_empty() && i[1 + field.len()..].starts_with(a.text);
    (there && !key.is_empty() && s.attrs.iter().all(|b| b.key != key)).then_some((key, field))
}

fn attr(a: &AttrDef, i: &mut &str) -> Res<Attr> {
    match a.kind {
        AttrKind::Coords => return after(a.text, list(",", coord)).map(|at| Attr::Coords(at.unwrap_or_default())).parse_next(i),
        AttrKind::Hops => return hops(i).map(Attr::Hops),
        AttrKind::Carry => {
            let one = |i: &mut _| seq!(Carry { name: value_name, _: text("="), first: value_name }).parse_next(i);
            return after(a.text, list(", ", one)).map(|all| Attr::Carry(all.unwrap_or_default())).parse_next(i);
        }
        _ if a.key.is_empty() => text(a.text).void().parse_next(i)?,
        AttrKind::Decimal => a.text.context(Why::Decimal(a.text.trim_start())).void().parse_next(i)?,
        AttrKind::ReduceOrder => a.text.context(Why::ReduceOrder(a.text.trim_start())).void().parse_next(i)?,
        _ => field(a.text, winnow::combinator::empty).parse_next(i)?,
    }
    match a.kind {
        AttrKind::Axis => name(a.key).map(Attr::Axis).parse_next(i),
        AttrKind::Axes => list(",", axis_name).map(Attr::Axes).parse_next(i),
        AttrKind::NewAxis => (axis_name, text(":"), num).map(|(name, _, size)| Attr::NewAxis { name, size }).parse_next(i),
        AttrKind::Number => num.map(Attr::Number).parse_next(i),
        AttrKind::Decimal => decimal(a.key, i).map(Attr::Decimal),
        AttrKind::Resize => {
            let bounded = preceded("..", (num, text("→×"), positive)).map(|(max, _, parts)| Attr::ResizeUpTo { max, parts });
            let known = (num, text("→"), num).map(|(from, _, to)| Attr::Resize { from, to });
            terminated(alt((bounded, known)), no_value(" value=", "")).parse_next(i)
        }
        AttrKind::Renaming => renaming(i),
        AttrKind::Unflatten => {
            let one = |i: &mut _| (axis_name, text(":"), num).map(|(name, _, size)| (name, size)).parse_next(i);
            (axis_name, text("→"), list(",", one)).map(|(from, _, to)| Attr::Unflatten { from, to }).parse_next(i)
        }
        AttrKind::Flatten => (list(",", axis_name), text("→"), axis_name).map(|(from, _, to)| Attr::Flatten { from, to }).parse_next(i),
        AttrKind::Cut => (axis_name, text("→"), axis_name, text(":"), num).map(|(from, _, to, _, size)| Attr::Cut { from, to, size }).parse_next(i),
        AttrKind::Join => (list(",", axis_name), text("→"), axis_name).map(|(from, _, to)| Attr::Join { from, to }).parse_next(i),
        AttrKind::Level => name(a.key).map(|l| Attr::Group(ReduceGroup::Level(l))).parse_next(i),
        AttrKind::LevelOrStage => level_or_stage(a.key, i).map(Attr::Group),
        AttrKind::Order => delimited(text("["), list(" ", num), text("]")).map(Attr::Order).parse_next(i),
        AttrKind::ReduceOp => reduce_op(i).map(Attr::ReduceOp),
        AttrKind::ReduceOrder => reduce_order(i).map(Attr::ReduceOrder),
        AttrKind::Program => name("the name of a program").map(Attr::Program).parse_next(i),
        AttrKind::Rounds => rounds(i).map(Attr::Rounds),
        AttrKind::Coords | AttrKind::Hops | AttrKind::Carry => unreachable!("read above"),
    }
}

/// How a definition may write its arrow and its `≤`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signs {
    /// `→` and `≤`: a system file has one form for everything.
    One,
    /// Also `->` and `<=`, which model files use.
    Both,
}

impl Signs {
    /// Whether the arrow, or the beginning of one, comes next.
    fn arrow_next(self, i: &str) -> bool {
        i.starts_with(" →") || self == Signs::Both && i.starts_with(" -")
    }

    fn arrow(self, i: &mut &str) -> Res<()> {
        match self {
            Signs::One => text(" → ").void().parse_next(i),
            Signs::Both => alt((" → ", " -> ")).void().context(Why::Text(" -> ")).parse_next(i),
        }
    }

    fn at_most_next(self, i: &str) -> bool {
        i.starts_with(" ≤") || self == Signs::Both && i.starts_with(" <=")
    }

    /// `≤`, as a message writes it.
    fn at_most(self) -> &'static str {
        if self == Signs::Both { "<=" } else { "≤" }
    }
}

/// The text of a definition: `sort x{*, over} → {*, over} whole over`.
pub(crate) fn op_def<'a>(known: &DTypes, signs: Signs) -> impl Parser<&'a str, OpDef, ErrMode<Fail>> {
    move |i: &mut &'a str| definition(known, signs, i)
}

fn definition(known: &DTypes, signs: Signs, i: &mut &str) -> Res<OpDef> {
    let at = *i;
    let key = |what| name(what).map(|n: Name| ops::keep(n.as_str()));
    let (op, _) = (key("the name of an instruction"), text(" ")).parse_next(i)?;
    let operands = list(", ", |i: &mut _| seq!(Slot { name: name("the name of an operand"), pattern: pattern }).parse_next(i)).parse_next(i)?;
    let mut numbers = vec![];
    while !signs.arrow_next(i) {
        let kind = alt(("number".value(AttrKind::Number), "decimal".value(AttrKind::Decimal))).context(Why::Item("number or decimal"));
        numbers.push((delimited(text(" "), key("the name of a number"), text("=")), kind).parse_next(i)?);
    }
    signs.arrow(i)?;
    let results = list(", ", |i: &mut _| Ok((pattern(i)?, stored(known, signs, i)?))).parse_next(i)?;
    let clauses = after(" ", list(", ", |i: &mut _| clause(signs, i))).parse_next(i)?.unwrap_or_default();
    OpDef::build(op, operands, numbers, results, clauses).or_else(|e| refuse(at, Rule::F2, e))
}

fn pattern(i: &mut &str) -> Res<Pattern> {
    let var = |i: &mut _| (name("the name of an axis"), opt("...")).map(|(n, many)| Var { key: ops::keep(n.as_str()), many: many.is_some() }).parse_next(i);
    text("{").parse_next(i)?;
    let rest = opt(REST).parse_next(i)?.is_some();
    if rest && opt("}").parse_next(i)?.is_some() {
        return Ok(Pattern { rest, axes: vec![] });
    }
    if rest {
        text(", ").parse_next(i)?;
        return terminated(list(", ", var), text("}")).map(|axes| Pattern { rest, axes }).parse_next(i);
    }
    list0("}", var).map(|axes| Pattern { rest, axes }).parse_next(i)
}

/// The element type of a result, ` i32`, unless a rule or the next result comes.
fn stored(known: &DTypes, signs: Signs, i: &mut &str) -> Res<Option<Elem>> {
    let Some(rest) = i.strip_prefix(' ') else { return Ok(None) };
    let word = &rest[..rest.find(|c| !Name::allows(c)).unwrap_or(rest.len())];
    let next = &rest[word.len()..];
    let Some(dtype) = known.find(word).filter(|_| !signs.at_most_next(next)) else {
        // no rule is only one word
        let alone = next.is_empty() || next.starts_with(", {");
        return if alone && !RULES.contains(&word) { refuse(rest, Rule::DT1, unknown(word, known)) } else { Ok(None) };
    };
    if !dtype.adds() {
        return not(rest, Rule::DT5, format!("what is computed must have an element type whose values can be added, but this result is {word}; write another one, and convert the result"));
    }
    *i = next;
    Ok(Some(Elem { dtype, along: None }))
}

/// The words that start a rule of a definition, so no element type can have such a name.
pub(crate) const RULES: [&str; 4] = ["keep", "sum", "whole", "linear"];

/// `whole over`, `sum *`, `k ≤ over`, `linear a` or `linear (a, b)`.
fn clause(signs: Signs, i: &mut &str) -> Res<Clause> {
    let at = *i;
    let word = name("a rule").parse_next(i)?;
    let old = match after(" ≤ ", name("the name of an axis")).parse_next(i)? {
        None if signs == Signs::Both => after(" <= ", name("the name of an axis")).parse_next(i)?,
        old => old,
    };
    if let Some(old) = old {
        return Ok(Clause::Replaces { new: ops::keep(word.as_str()), old: ops::keep(old.as_str()) });
    }
    if word.as_str() == "linear" {
        return linear(i);
    }
    let rule = match word.as_str() {
        "keep" => AxisRule::Keep,
        "sum" => AxisRule::Sum,
        "whole" => AxisRule::Whole,
        x => return not(at, Rule::F1, format!("expected keep, sum or whole and an axis, '<new axis> {} <axis>', linear and an operand, or the element type of the result, found '{x}'", signs.at_most())),
    };
    text(" ").parse_next(i)?;
    alt((REST.value(REST), name("the name of an axis").map(|n| ops::keep(n.as_str())))).map(|key| Clause::Rule(rule, key)).parse_next(i)
}

/// ` a` or ` (a, b)`.
fn linear(i: &mut &str) -> Res<Clause> {
    let at = *i;
    if i.is_empty() || i.starts_with(',') {
        return not(at, Rule::F1, "expected an operand after linear, or several in parentheses, such as (a, b)".to_string());
    }
    text(" ").parse_next(i)?;
    let operand = |i: &mut _| name("the name of an operand").map(|n: Name| ops::keep(n.as_str())).parse_next(i);
    if opt("(").parse_next(i)?.is_none() {
        return operand(i).map(|one| Clause::Linear(vec![one]));
    }
    let all: Vec<_> = terminated(list(", ", operand), text(")")).parse_next(i)?;
    if let [one] = all[..] {
        return not(at, Rule::F1, format!("write one operand without parentheses: linear {one}"));
    }
    Ok(Clause::Linear(all))
}

/// `any`, `[0 1 2 3]` or `[[0 1] [2 3]]`.
fn reduce_order(i: &mut &str) -> Res<ReduceOrder> {
    /// As many as anybody writes, and few enough for the stack.
    const DEEP: usize = 64;
    fn items(deep: usize, i: &mut &str) -> Res<Vec<Addend>> {
        let at = *i;
        if deep > DEEP {
            return not(at, Rule::F1, format!("an order has more than {DEEP} brackets inside one another"));
        }
        let one = |i: &mut &str| if i.starts_with('[') { items(deep + 1, i).map(Addend::Sum) } else { num(i).map(Addend::Place) };
        let all: Vec<Addend> = delimited(text("["), list(" ", one), text("]")).parse_next(i)?;
        let alone = matches!(all[..], [Addend::Sum(_)]) || deep > 1 && all.len() == 1;
        if alone { not(at, Rule::F1, "brackets around a single summand: leave them out".to_string()) } else { Ok(all) }
    }
    if opt("any").parse_next(i)?.is_some() {
        return Ok(ReduceOrder::any());
    }
    let at = *i;
    if !i.starts_with('[') {
        return not(at, Rule::F1, "order= must be a list, such as [0 1 2 3] or [[0 1] [2 3]], or any".to_string());
    }
    let all = items(1, i)?;
    ReduceOrder::of(all).map_or_else(|| not(at, Rule::F1, "an empty list".to_string()), Ok)
}

fn level_or_stage(key: &'static str, i: &mut &str) -> Res<ReduceGroup> {
    let level = name(key).parse_next(i)?;
    let at = *i;
    let set = delimited("{", cut_err(list(" ", num)), cut_err(text("}")));
    let sets: Option<Vec<_>> = after("[", repeat(0.., set)).parse_next(i)?;
    match sets {
        None => Ok(ReduceGroup::Level(level)),
        Some(sets) if sets.is_empty() => not(at, Rule::F1, format!("{key}={level}[…] has no groups")),
        Some(sets) => text("]").value(ReduceGroup::Stage { level, sets }).parse_next(i),
    }
}

/// ` group=pod·node from=0·1 to=1·0`.
fn hops(i: &mut &str) -> Res<Vec<Hop>> {
    let at = i.trim_start();
    let digits = field(" group=", list("·", digit)).parse_next(i)?;
    let from: Vec<usize> = field(" from=", list("·", num)).parse_next(i)?;
    let to: Vec<usize> = field(" to=", list("·", num)).parse_next(i)?;
    if from.len() != digits.len() || to.len() != digits.len() {
        return not(at, Rule::F1, format!("group, from and to of send have different lengths ({}, {}, {})", digits.len(), from.len(), to.len()));
    }
    Ok(digits.into_iter().zip(from).zip(to).map(|((digit, from), to)| Hop { digit, from, to }).collect())
}

/// `l:3` or `l:16..31`.
fn rounds(i: &mut &str) -> Res<Rounds> {
    let (name, _) = (name("the name of a loop"), text(":")).parse_next(i)?;
    let at = *i;
    if i.starts_with("..") {
        return not(at, Rule::F1, format!("the number of rounds of {name} must be a number; one that is known only when the program starts is not supported yet"));
    }
    let n: usize = num(i)?;
    let Some(last) = after("..", num).parse_next(i)? else { return Ok(Rounds { name, first: 0, count: n }) };
    let count = usize::checked_sub(last, n).and_then(|d| d.checked_add(1));
    match count {
        Some(count) if n > 0 => Ok(Rounds { name, first: n, count }),
        Some(count) => not(at, Rule::F1, format!("a loop that begins at 0 is written with the number of rounds: {name}:{count}")),
        None => not(at, Rule::F1, format!("the last number of a loop must not be below the first: {n}..{last}")),
    }
}

fn renaming(i: &mut &str) -> Res<Attr> {
    if opt("{").parse_next(i)?.is_none() {
        let (from, _, to) = (axis_name, text("→"), axis_name).parse_next(i)?;
        return Ok(Attr::Renaming { from, to, range: None });
    }
    let (from, _, to, _) = (axis_name, text(" → "), axis_name, text(":")).parse_next(i)?;
    let at = *i;
    let of = axis_name(i)?;
    if of != from {
        return not(at, Rule::F1, format!("the new axis {to} takes its size from {of}, but the renamed axis is {from}"));
    }
    let range = match after(" ≤ ", bound).parse_next(i)? {
        Some(b) => Range::UpTo(b),
        None => {
            text(" | ").parse_next(i)?;
            let at = *i;
            let conds = list(" ∧ ", |i: &mut _| cond(&from, &to, i)).parse_next(i)?;
            let same = conds.iter().filter(|c| matches!(c, Cond::Same { .. })).count();
            if same > 1 || conds.len() - same > 1 {
                return not(at, Rule::F1, "the same kind of range condition appears twice".to_string());
            }
            Range::Where(conds)
        }
    };
    text("}").parse_next(i)?;
    Ok(Attr::Renaming { from, to, range: Some(range) })
}

fn cond(from: &Name, to: &Name, i: &mut &str) -> Res<Cond> {
    let at = *i;
    let first = axis_name(i)?;
    if let Some(b) = after(" ≤ ", bound).parse_next(i)? {
        if first != *to {
            return not(at, Rule::F1, format!("the left side of a range condition must be the new axis {to}: {first}"));
        }
        return Ok(Cond::UpTo(b));
    }
    if first.as_str() != "same" {
        return not(at, Rule::F1, format!("unknown range condition '{first}'"));
    }
    let (_, dim, _) = (text(" "), name("axis name of same"), text("(")).parse_next(i)?;
    let at = *i;
    let (a, _, b, _) = (axis_name, text(", "), axis_name, text(")")).parse_next(i)?;
    let new_first = a == *to && b == *from;
    if !new_first && !(a == *from && b == *to) {
        return not(at, Rule::F1, format!("the two axes of same {dim}(…) must be {from} and {to}: {a}, {b}"));
    }
    Ok(Cond::Same { dim, new_first })
}

fn bound(i: &mut &str) -> Res<Bound> {
    let n = name("end of a range").parse_next(i)?;
    Ok(match after("[", terminated(axis_name, text("]"))).parse_next(i)? {
        None => Bound::Axis(n),
        Some(axis) => Bound::Table { table: n, axis },
    })
}

#[cfg(test)]
mod tests {
    use crate::{System, Topology};

    /// Columns count characters, not bytes: `←`, `→`, `▹` and `⟨` before the error count as one each.
    #[test]
    fn columns_count_characters() {
        let line = "  chip:ld1: load W ← ext → W : {hidden:4/chip⟨4⟩, ffn:16▹18/chip⟨2}";
        let text = format!("topology\n  level chip device\n  level node = chip × 8  nvswitch\n\nprogram\n{line}\n  return W\n");
        let e = System::parse("x.system.moonlet", &text).unwrap_err();
        assert_eq!(e.to_string(), "x.system.moonlet:6:67: expected '⟩', found '}'");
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
