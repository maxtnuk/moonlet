//! Reading a file. Spacing and line breaks inside brackets are free. Each line is read by itself, so that one mistake
//! does not hide the next.
//!
//! The symbols of older files (`·[a]`, `⊙`, `→`, `≤`, `x⟨π a⟩`, `f over a (x)`, `rename x {a → b}`) are read as well.

mod lines;

use self::lines::{lines, one_line, Line};
use crate::problem::{Problem, MAX_PROBLEMS};
use crate::reading::{arrow, letters, need, not, read, separated, short, space, t, yes, Fail, In, Res, Why};
use crate::syntax::{
    AxisSize, Bound, Comments, Condition, Dim, DimSize, Elem, Expr, ExprKind, Field, File, Function, Ident, Input, Item, ItemKind, Layers,
    Named, NamedValue, Params, Pos, Statement, StatementKind, Type, MAX_NAME, RESERVED,
};
use moonlet::error::{DecimalError, ParseReason};
use moonlet::ops::{self, Instructions};
use moonlet::{Decimal, Name, OpDef};
use winnow::combinator::{alt, cut_err, eof, not as not_next, opt, peek, preceded, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::stream::{Location, LocatingSlice};
use winnow::token::{any, literal, one_of, take_while};

// ---------------- words ----------------

/// A name or a reserved word.
fn raw<'a>(i: &mut In<'a>) -> Res<&'a str> {
    letters.verify(|s: &str| !s.starts_with(|c: char| c.is_ascii_digit())).parse_next(i)
}

fn word<'a>(w: &'static str) -> impl Parser<In<'a>, (), ErrMode<Fail>> {
    raw.verify(move |s: &str| s == w).void()
}

/// The help for a name that begins with a digit.
const NAMES: &str = "a name begins with a letter or _";

/// What comes next, if it begins with a digit but is not a number: `2nd`.
fn digit_first<'a>(i: &mut In<'a>) -> Res<Option<&'a str>> {
    let s = peek(opt(letters)).parse_next(i)?;
    Ok(s.filter(|s| s.starts_with(|c: char| c.is_ascii_digit()) && s.parse::<f64>().is_err()))
}

fn ident(i: &mut In) -> Res<Ident> {
    let at = i.current_token_start();
    if let Some(s) = digit_first(i)? {
        return Err(ErrMode::Backtrack(Fail { at, why: Why::Not(format!("'{}' cannot be a name, because it begins with a digit", short(s)), NAMES) }));
    }
    let s = raw.parse_next(i)?;
    if s.chars().count() > MAX_NAME {
        return not(at, format!("this name is longer than {MAX_NAME} characters"), "");
    }
    if RESERVED.contains(&s) {
        return Err(ErrMode::Backtrack(Fail { at, why: Why::Not(format!("'{s}' cannot be a name, because it is a word of the grammar"), "choose another name") }));
    }
    Ok(Ident::read(s, at))
}

fn name<'a>(what: &'static str) -> impl Parser<In<'a>, Ident, ErrMode<Fail>> {
    cut_err(ident).context(Why::Want(what))
}

fn number(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    let s: &str = terminated(take_while(1.., |c: char| c.is_ascii_digit()), space).parse_next(i)?;
    s.parse().or_else(|_| not(at, "this number is too large", ""))
}

/// `3`, or `-1` for the last entry.
fn entry(i: &mut In) -> Res<i64> {
    let at = i.current_token_start();
    let digits = take_while(1.., |c: char| c.is_ascii_digit());
    let s: &str = terminated((opt(literal("-")), digits).take(), space).parse_next(i)?;
    s.parse().or_else(|_| not(at, "this number is too large", ""))
}

/// `0.5`, `-2` or `-inf` in a formula. In contrast to [`decimal`], a sign ends it: `1-x`.
fn constant(i: &mut In) -> Res<Option<Decimal>> {
    let at = i.current_token_start();
    let digits = || take_while(1.., |c: char| c.is_ascii_digit());
    let exponent = (one_of(['e', 'E']), opt(one_of(['+', '-'])), digits());
    // `inf` without a sign is read as a name, because a value can be called so
    let number = alt((literal("-inf").void(), (opt(literal("-")), digits(), opt((literal("."), digits())), opt(exponent)).void()));
    let number = (number, not_next(one_of(|c: char| c.is_alphanumeric() || c == '_' || c == '.'))).take();
    let Some(s) = opt(terminated(number, space)).parse_next(i)? else { return Ok(None) };
    let s: &str = s;
    s.parse().map(Some).or_else(|e: DecimalError| not(at, e.to_string(), ""))
}

/// The value of an attribute. What begins like a number has to be one.
fn decimal(key: &str, i: &mut In) -> Res<Decimal> {
    let at = i.current_token_start();
    let first = |c: char| c.is_ascii_digit() || matches!(c, '.' | '+' | '-');
    let s: &str = terminated(take_while(1.., |c: char| c.is_ascii_alphanumeric() || first(c)), space).verify(|s: &str| s.starts_with(first)).parse_next(i)?;
    Decimal::read(key, s).or_else(|e: DecimalError| match digit_first(&mut LocatingSlice::new(s)) {
        Ok(Some(word)) if word.len() == s.len() => not(at, format!("'{}' is not a number, and it cannot be a name, because it begins with a digit", short(s)), NAMES),
        _ => not(at, e.to_string(), "a number is written like 1e-5 or 0.5"),
    })
}

fn size(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    match cut_err(number).context(Why::Want("a size (a number)")).parse_next(i)? {
        0 => not(at, "a size has to be at least 1", ""),
        n => Ok(n),
    }
}

fn need_arrow(i: &mut In) -> Res<()> {
    cut_err(arrow).context(Why::Want("->")).parse_next(i)
}

/// Items with commas between them, up to `close`. A comma after the last one is allowed.
fn list<'a, T>(i: &mut In<'a>, close: &'static str, mut item: impl FnMut(&mut In<'a>) -> Res<T>) -> Res<Vec<T>> {
    let mut all = vec![];
    while !yes(i, close)? {
        all.push(item(i)?);
        if !yes(i, ",")? {
            need(close).context(Why::Want(close)).parse_next(i)?;
            break;
        }
    }
    Ok(all)
}

/// The axes of `*[a, b]`, after the bracket.
fn axes(i: &mut In) -> Res<Vec<Ident>> {
    let at = i.current_token_start();
    let all = list(i, "]", |i| name("an axis").parse_next(i))?;
    if all.is_empty() { not(at, "*[ ] needs the axes to sum over", "for a product of matching entries write *") } else { Ok(all) }
}

fn layers(i: &mut In) -> Res<Layers> {
    let axis = name("an axis").parse_next(i)?;
    let range = opt((t("["), cut_err(number).context(Why::Want("the first number")), need(".."), cut_err(number).context(Why::Want("the last number")), need("]"))).parse_next(i)?;
    Ok(Layers { axis, range: range.map(|r| (r.1, r.3)) })
}

// ---------------- expressions ----------------

fn node(at: usize, kind: ExprKind) -> Expr {
    Expr { pos: Pos::at(at), kind }
}

fn expr(i: &mut In) -> Res<Expr> {
    let mut a = product(i)?;
    loop {
        let at = i.current_token_start();
        let add = yes(i, "+")?;
        // not the arrow
        if !add && opt((literal("-"), not_next(">"), space)).parse_next(i)?.is_none() {
            return Ok(a);
        }
        let b = cut_err(product).context(Why::Want(if add { "a value to add" } else { "a value to subtract" })).parse_next(i)?;
        let (left, right) = (Box::new(a), Box::new(b));
        a = node(at, if add { ExprKind::Add(left, right) } else { ExprKind::Sub(left, right) });
    }
}

/// An expression that has to come here.
fn value<'a>(what: &'static str) -> impl Parser<In<'a>, Expr, ErrMode<Fail>> {
    cut_err(expr).context(Why::Want(what))
}

fn product(i: &mut In) -> Res<Expr> {
    let mut a = postfix(i)?;
    let mut before = None;
    loop {
        let at = i.current_token_start();
        let contract = opt((alt((literal("*"), literal("·"))), space, literal("["), space)).parse_next(i)?.is_some();
        let divide = !contract && yes(i, "/")?;
        if !contract && !divide && opt(alt((t("*"), t("⊙")))).parse_next(i)?.is_none() {
            return Ok(a);
        }
        if before.is_some_and(|b| b != contract) {
            return not(at, if divide { "*[…] and / are mixed without parentheses" } else { "* and *[…] are mixed without parentheses" }, "put parentheses around what is computed first");
        }
        before = Some(contract);
        let over = if contract { axes(i)? } else { vec![] };
        let b = cut_err(postfix).context(Why::Want(if divide { "a value to divide by" } else { "a value to multiply by" })).parse_next(i)?;
        let (left, right) = (Box::new(a), Box::new(b));
        a = node(at, if contract { ExprKind::Contract { left, right, over } } else if divide { ExprKind::Div(left, right) } else { ExprKind::Mul(left, right) });
    }
}

fn postfix(i: &mut In) -> Res<Expr> {
    let mut a = primary(i)?;
    loop {
        let at = i.current_token_start();
        if yes(i, "⟨")? {
            need("π").parse_next(i)?;
            let axis = name("an axis").parse_next(i)?;
            need("⟩").parse_next(i)?;
            let named = vec![Named { name: Ident::read("axis", at), value: NamedValue::Axis(axis) }];
            a = node(at, ExprKind::Call { function: Ident::read("rotate_half", at), args: vec![a], named });
            continue;
        }
        // the bracket of *[…] was read with the star, so this one selects
        if !yes(i, "[")? {
            return Ok(a);
        }
        let axis = opt(terminated(ident, t("="))).parse_next(i)?;
        let of = Box::new(a);
        if digit_first(i)?.is_some() {
            cut_err(ident).parse_next(i)?;
        }
        let index = if axis.is_some() { opt(entry).parse_next(i)? } else { None };
        if let (Some(axis), Some(index)) = (&axis, index) {
            need("]").parse_next(i)?;
            a = node(at, ExprKind::Entry { value: of, axis: axis.clone(), index });
            continue;
        }
        let ids = Box::new(value("what to select, as [axis=number] or [axis=value]").parse_next(i)?);
        let new = opt(preceded(alt((t("<-"), t("←"))), value("the value to write"))).parse_next(i)?;
        need("]").parse_next(i)?;
        a = node(at, match new {
            Some(v) => ExprKind::Update { table: of, axis, ids, value: Box::new(v) },
            None => ExprKind::Lookup { table: of, axis, ids },
        });
    }
}

fn primary(i: &mut In) -> Res<Expr> {
    let at = i.current_token_start();
    if yes(i, "(")? {
        return terminated(value("a value"), need(")")).parse_next(i);
    }
    if let Some(n) = constant(i)? {
        return Ok(node(at, ExprKind::Number(n)));
    }
    match peek(opt(raw)).parse_next(i)? {
        Some("repeat") => return repeat(i, at),
        Some("rename") => return rename(i, at),
        Some("unflatten") => return unflatten(i, at),
        Some("flatten") => return flatten(i, at),
        Some("cut") => return cut(i, at),
        Some("join") => return join(i, at),
        Some("convert") => return convert(i, at),
        Some("shift") => return not(at, "shift is only read as in X = f(shift(X, layer, +1, fill=x), …)", "write x = repeat f over layer (x, …)"),
        _ => {}
    }
    let f = ident(i)?;
    if opt(word("over")).parse_next(i)?.is_some() {
        // older: rmsnorm over hidden (x)
        let axis = name("an axis").parse_next(i)?;
        let x = (need("("), value("a value"), need(")")).parse_next(i)?.1;
        let named = vec![Named { name: Ident::read("over", at), value: NamedValue::Axis(axis) }];
        return Ok(node(at, ExprKind::Call { function: f, args: vec![x], named }));
    }
    if yes(i, "(")? {
        let (args, named) = arguments(i)?;
        return Ok(node(at, ExprKind::Call { function: f, args, named }));
    }
    let mut path = vec![f];
    while yes(i, ".")? {
        path.push(name("the name of a weight").parse_next(i)?);
    }
    Ok(node(at, ExprKind::Path(path)))
}

fn named(i: &mut In) -> Res<Named> {
    let word = alt((ident, |i: &mut In| {
        let at = i.current_token_start();
        word("over").parse_next(i)?;
        Ok(Ident::read("over", at))
    }));
    let name = terminated(word, t("=")).parse_next(i)?;
    let number = opt(|i: &mut In| decimal(name.as_str(), i)).parse_next(i)?;
    if let Some(n) = number {
        return Ok(Named { name, value: NamedValue::Decimal(n) });
    }
    let axis = cut_err(ident).context(Why::Want("an axis")).parse_next(i)?;
    let value = if yes(i, ":")? { NamedValue::NewAxis { axis, size: size(i)? } } else { NamedValue::Axis(axis) };
    Ok(Named { name, value })
}

/// Values, then `name=…`, up to the closing parenthesis.
fn arguments(i: &mut In) -> Res<(Vec<Expr>, Vec<Named>)> {
    let (mut args, mut names) = (vec![], vec![]);
    list(i, ")", |i| {
        let at = i.current_token_start();
        if let Some(n) = opt(named).parse_next(i)? {
            names.push(n);
        } else if names.is_empty() {
            args.push(value("a value or )").parse_next(i)?);
        } else {
            return not(at, "a value comes after name=axis", "write the values first");
        }
        Ok(())
    })?;
    Ok((args, names))
}

fn repeat(i: &mut In, at: usize) -> Res<Expr> {
    word("repeat").parse_next(i)?;
    let function = name("the function to repeat").parse_next(i)?;
    cut_err(word("over")).context(Why::Want("over")).parse_next(i)?;
    let layers = layers(i)?;
    need("(").parse_next(i)?;
    let first = i.current_token_start();
    let mut carried = vec![];
    loop {
        carried.push(value("a value that goes from layer to layer").parse_next(i)?);
        let more = yes(i, ",")?;
        if yes(i, ";")? {
            let (rest, named) = arguments(i)?;
            return Ok(node(at, ExprKind::Repeat { function, layers, carried, rest, named }));
        }
        if yes(i, ")")? {
            let rest = carried.split_off(1);
            return Ok(node(at, ExprKind::Repeat { function, layers, carried, rest, named: vec![] }));
        }
        if !more {
            need(")").parse_next(i)?;
        }
        if peek(opt(named)).parse_next(i)?.is_some() {
            let (none, named) = arguments(i)?;
            if carried.is_empty() || !none.is_empty() {
                return not(first, "repeat needs a value to start with", "");
            }
            let rest = carried.split_off(1);
            return Ok(node(at, ExprKind::Repeat { function, layers, carried, rest, named }));
        }
    }
}

fn rename(i: &mut In, at: usize) -> Res<Expr> {
    word("rename").parse_next(i)?;
    if yes(i, "(")? {
        let value = Box::new(value("a value").parse_next(i)?);
        need(",").parse_next(i)?;
        let from = name("an axis").parse_next(i)?;
        need_arrow(i)?;
        let to = name("the new name of the axis").parse_next(i)?;
        let only = if opt(word("where")).parse_next(i)?.is_some() { conditions(i, &from, &to)? } else { Condition::default() };
        need(")").parse_next(i)?;
        return Ok(node(at, ExprKind::Rename { value, from, to, only }));
    }
    // older: rename x {tok → t}, {tok → t:tok ≤ tok}, {tok → t:tok | same req(tok, t) ∧ t ≤ tok}
    let x = cut_err(ident).context(Why::Want("(")).parse_next(i)?;
    let value = Box::new(Expr { pos: x.pos, kind: ExprKind::Path(vec![x]) });
    need("{").parse_next(i)?;
    let from = name("an axis").parse_next(i)?;
    need_arrow(i)?;
    let to = name("the new name of the axis").parse_next(i)?;
    let mut only = Condition::default();
    if yes(i, ":")? {
        let here = i.current_token_start();
        let of = name("an axis").parse_next(i)?;
        if of != from {
            return not(here, format!("the new axis gets its size from {from}, not from {of}"), "");
        }
        if opt(alt((t("≤"), t("<=")))).parse_next(i)?.is_some() {
            only.until = Some(bound(i)?);
        } else if yes(i, "|")? {
            only = conditions(i, &from, &to)?;
        }
    }
    need("}").parse_next(i)?;
    Ok(node(at, ExprKind::Rename { value, from, to, only }))
}

/// The value of `unflatten`, `flatten` or `cut`, and whether it is written as in the flat form: `unflatten x {hidden → head:4, hd:2}`.
fn regrouped(i: &mut In) -> Res<(Box<Expr>, &'static str)> {
    if yes(i, "(")? {
        let value = Box::new(value("a value").parse_next(i)?);
        need(",").parse_next(i)?;
        return Ok((value, ")"));
    }
    let x = cut_err(ident).context(Why::Want("(")).parse_next(i)?;
    need("{").parse_next(i)?;
    Ok((Box::new(Expr { pos: x.pos, kind: ExprKind::Path(vec![x]) }), "}"))
}

fn unflatten(i: &mut In, at: usize) -> Res<Expr> {
    word("unflatten").parse_next(i)?;
    let (value, from, to) = apart(i)?;
    Ok(node(at, ExprKind::Unflatten { value, from, to }))
}

/// `cut(m, mix -> pre:4, post)`
fn cut(i: &mut In, at: usize) -> Res<Expr> {
    word("cut").parse_next(i)?;
    let (value, from, to) = apart(i)?;
    Ok(node(at, ExprKind::Cut { value, from, to }))
}

/// `(x, hidden -> head:4, hd)`: a value, an axis of it, and new axes, which can have a size.
fn apart(i: &mut In) -> Res<(Box<Expr>, Ident, Vec<AxisSize>)> {
    let (value, end) = regrouped(i)?;
    let from = name("an axis").parse_next(i)?;
    need_arrow(i)?;
    let mut to = vec![];
    loop {
        let axis = name("the name of a new axis").parse_next(i)?;
        let size = if yes(i, ":")? { Some(size(i)?) } else { None };
        to.push(AxisSize { axis, size });
        if !yes(i, ",")? {
            break;
        }
    }
    need(end).parse_next(i)?;
    Ok((value, from, to))
}

fn flatten(i: &mut In, at: usize) -> Res<Expr> {
    word("flatten").parse_next(i)?;
    let (value, end) = regrouped(i)?;
    let mut from = vec![name("an axis").parse_next(i)?];
    while yes(i, ",")? {
        from.push(name("an axis").parse_next(i)?);
    }
    need_arrow(i)?;
    let to = name("the name of the new axis").parse_next(i)?;
    need(end).parse_next(i)?;
    Ok(node(at, ExprKind::Flatten { value, from, to }))
}

/// `join(near, far, win, pick -> at)`, or as in the flat form `join near, far {win, pick → at}`. Only the arrow says how many of the
/// parts are values.
fn join(i: &mut In, at: usize) -> Res<Expr> {
    word("join").parse_next(i)?;
    let flat = !yes(i, "(")?;
    let mut values = vec![];
    loop {
        values.push((i.current_token_start(), value("a value, or an axis of one").parse_next(i)?));
        if !yes(i, ",")? {
            break;
        }
    }
    let mut from = vec![];
    if flat {
        need("{").parse_next(i)?;
        from.push(name("an axis").parse_next(i)?);
        while yes(i, ",")? {
            from.push(name("an axis").parse_next(i)?);
        }
    }
    need_arrow(i)?;
    let to = name("the name of the new axis").parse_next(i)?;
    need(if flat { "}" } else { ")" }).parse_next(i)?;
    let all = values.len() + from.len();
    if !all.is_multiple_of(2) || flat && values.len() != from.len() {
        return not(at, "join needs the name of an axis for every value", "write the values and then their axes: join(a, b, x, y -> z)");
    }
    for (at, e) in values.split_off(all / 2) {
        let axis = if let ExprKind::Path(p) = &e.kind { p.first().filter(|_| p.len() == 1) } else { None };
        let Some(axis) = axis else { return not(at, "this has to be the name of an axis", "write the values and then their axes: join(a, b, x, y -> z)") };
        from.push(axis.clone());
    }
    let values = values.into_iter().map(|(_, e)| e).collect();
    Ok(node(at, ExprKind::Join { values, from, to }))
}

/// `convert(x, to=bf16)`
fn convert(i: &mut In, at: usize) -> Res<Expr> {
    word("convert").parse_next(i)?;
    need("(").parse_next(i)?;
    let value = Box::new(value("a value").parse_next(i)?);
    need(",").parse_next(i)?;
    cut_err((word("to"), t("="))).context(Why::Want("to=<element type>")).parse_next(i)?;
    let to = elem(i)?;
    need(")").parse_next(i)?;
    Ok(node(at, ExprKind::Convert { value, to }))
}

fn bound(i: &mut In) -> Res<Bound> {
    let a = name("an axis, or a value as in slot[tok]").parse_next(i)?;
    if !yes(i, "[")? {
        return Ok(Bound::Axis(a));
    }
    let axis = name("an axis").parse_next(i)?;
    need("]").parse_next(i)?;
    Ok(Bound::Entry { value: a, axis })
}

/// `same req(tok, t) and t <= tok`
fn conditions(i: &mut In, from: &Ident, to: &Ident) -> Res<Condition> {
    let mut c = Condition::default();
    loop {
        let at = i.current_token_start();
        if opt(word("same")).parse_next(i)?.is_some() {
            let of = name("an axis").parse_next(i)?;
            need("(").parse_next(i)?;
            let both = list(i, ")", |i| name("an axis").parse_next(i))?;
            if !(both.len() == 2 && both.contains(from) && both.contains(to) && c.same.is_none()) {
                return not(at, format!("this condition can only be written same {of}({from}, {to}), and only once"), "");
            }
            c.same = Some(of);
        } else {
            let left = name("a condition such as t <= tok").parse_next(i)?;
            cut_err(alt((t("<="), t("≤")))).context(Why::Want("<=")).parse_next(i)?;
            if left != *to || c.until.is_some() {
                return not(at, format!("this condition can only be written {to} <= …, and only once"), "");
            }
            c.until = Some(bound(i)?);
        }
        if opt(alt((word("and"), t("∧")))).parse_next(i)?.is_none() {
            return Ok(c);
        }
    }
}

// ---------------- lines ----------------

/// `bf16` or `nvfp4(hidden)`
fn elem(i: &mut In) -> Res<Elem> {
    let dtype = name("an element type").parse_next(i)?;
    let along = if yes(i, "(")? { Some(terminated(name("an axis"), need(")")).parse_next(i)?) } else { None };
    Ok(Elem { dtype, along })
}

/// An element type, if a name comes next.
fn maybe_elem(i: &mut In) -> Res<Option<Elem>> {
    // a name and : is the next input, after a comma that is missing. At the end of the line, the : ends a head
    let input = peek(opt((ident, t(":"), any))).parse_next(i)?.is_some();
    if !input && peek(opt(ident)).parse_next(i)?.is_some() { elem(i).map(Some) } else { Ok(None) }
}

fn ty(i: &mut In) -> Res<Type> {
    let at = i.current_token_start();
    if yes(i, "{")? {
        let axes = list(i, "}", |i| Ok(AxisSize { axis: name("an axis").parse_next(i)?, size: if yes(i, ":")? { Some(size(i)?) } else { None } }))?;
        return Ok(Type::Shape(Pos::at(at), axes, maybe_elem(i)?));
    }
    let name = name("a type: {axis, …} or the name of a params group").parse_next(i)?;
    let axes = if yes(i, "(")? { list(i, ")", |i| (self::name("an axis"), need("="), self::name("an axis")).map(|x| (x.0, x.2)).parse_next(i))? } else { vec![] };
    let elem = maybe_elem(i)?;
    let over = opt(preceded(word("over"), layers)).parse_next(i)?;
    Ok(Type::Params { name, axes, elem, over })
}

fn field(i: &mut In) -> Res<Field> {
    let names = separated(i, ",", |i| name("the name of a weight").parse_next(i))?;
    need(":").parse_next(i)?;
    Ok(Field { comments: Comments::default(), names, ty: ty(i)? })
}

/// `X = f(shift(X, layer, +1, fill=x), …)`, after the `=`
fn stack(i: &mut In, x: &Ident) -> Res<StatementKind> {
    let function = (ident, t("("), word("shift")).map(|p| p.0).parse_next(i)?;
    need("(").parse_next(i)?;
    let at = i.current_token_start();
    if name("the name to the left of =").parse_next(i)? != *x {
        return not(at, format!("shift can only read {x}, which this line makes"), "");
    }
    need(",").parse_next(i)?;
    let axis = name("an axis").parse_next(i)?;
    need(",").parse_next(i)?;
    (need("+1"), need(","), need("fill"), need("=")).parse_next(i)?;
    let first = value("the value of the first layer").parse_next(i)?;
    need(")").parse_next(i)?;
    let args = if yes(i, ",")? { list(i, ")", |i| value("a value or )").parse_next(i))? } else { need(")").map(|_| vec![]).parse_next(i)? };
    Ok(StatementKind::Stack { name: x.clone(), function, axis, first, args })
}

fn statement(i: &mut In) -> Res<StatementKind> {
    let pos = Pos::at(i.current_token_start());
    if opt(word("return")).parse_next(i)?.is_some() {
        // older: return (a, b)
        let several = |i: &mut In| -> Res<Vec<Expr>> {
            t("(").parse_next(i)?;
            let all = separated(i, ",", |i| expr(i))?;
            (t(")"), eof).verify(|_| all.len() > 1).parse_next(i)?;
            Ok(all)
        };
        let values = match opt(several).parse_next(i)? {
            Some(v) => v,
            None => separated(i, ",", |i| value("a value to return").parse_next(i))?,
        };
        return Ok(StatementKind::Return { pos, values });
    }
    let names = if yes(i, "(")? { list(i, ")", |i| name("a name").parse_next(i))? } else { separated(i, ",", |i| name("'name = value' or return").parse_next(i))? };
    let ty = if names.len() == 1 && yes(i, ":")? { Some(ty(i)?) } else { None };
    need("=").parse_next(i)?;
    if let [x] = &names[..] && let Some(s) = opt(|i: &mut In| stack(i, x)).parse_next(i)? {
        return Ok(s);
    }
    Ok(StatementKind::Let { names, ty, value: value("a value").parse_next(i)? })
}

fn dim(i: &mut In) -> Res<Dim> {
    let axis = name("an axis").parse_next(i)?;
    need(":").parse_next(i)?;
    let whole = peek(opt((number, alt((t(","), eof.void()))))).parse_next(i)?.is_some();
    if whole {
        return Ok(Dim { axis, size: DimSize::Known(size(i)?) });
    }
    if opt(t("..")).parse_next(i)?.is_some() {
        return Ok(Dim { axis, size: DimSize::UpTo(size(i)?) });
    }
    let text: &str = cut_err(take_while(1.., |c| !matches!(c, ',' | '#' | '\n'))).context(Why::Want("a size")).parse_next(i)?;
    space(i)?;
    Ok(Dim { axis, size: DimSize::Symbolic(text.trim_end().to_string()) })
}

fn head(i: &mut In) -> Res<ItemKind> {
    if opt(word("dim")).parse_next(i)?.is_some() {
        return Ok(ItemKind::Dims(separated(i, ",", dim)?));
    }
    if opt(word("params")).parse_next(i)?.is_some() {
        let name = name("the name of the group").parse_next(i)?;
        need(":").parse_next(i)?;
        return Ok(ItemKind::Params(Params { name, fields: vec![] }));
    }
    let name = name("dim, params, or the head of a function").parse_next(i)?;
    need("(").parse_next(i)?;
    let inputs = list(i, ")", |i| Ok(Input { name: self::name("the name of an input").parse_next(i)?, ty: if yes(i, ":")? { Some(ty(i)?) } else { None } }))?;
    let returns = if opt(arrow).parse_next(i)?.is_some() { separated(i, ",", ty)? } else { vec![] };
    need(":").parse_next(i)?;
    Ok(ItemKind::Function(Function { name, inputs, returns, body: vec![] }))
}

/// `system ckpt = file` and `Wqkv : {…} as […] @ckpt = (Wq | Wk) along slot`
fn is_storage(line: &str) -> bool {
    let system = line.strip_prefix("system ").and_then(|r| r.split_once('=')).is_some_and(|(a, b)| [a, b].iter().all(|x| Ident::new(x.trim()).is_some()));
    let layout = line.split_once(':').is_some_and(|(a, r)| Ident::new(a.trim()).is_some() && r.contains(" as [") && r.contains(" along "));
    system || layout
}

/// Where the definition begins in a line `op <name> …`. A function can be called `op` too, and its head has a bracket there.
fn definition(line: &str) -> Option<usize> {
    let rest = line.strip_prefix("op")?;
    let text = rest.trim_start();
    (text.len() < rest.len() && text.starts_with(Name::allows)).then(|| line.len() - text.len())
}

/// What follows `op ` in a line. It begins at the byte `at` of the file.
fn op(text: &str, at: usize, known: &Instructions) -> Result<ItemKind, Problem> {
    let def = OpDef::read_ascii(text, known).map_err(|e| {
        let (column, reason) = if let ParseReason::NotDefinition { column, reason, .. } = e { (column, *reason) } else { (1, e) };
        let byte = text.char_indices().nth(column.saturating_sub(1)).map_or(text.len(), |(b, _)| b);
        Problem::error(Pos::at(at + byte), reason.to_string()).help(format!("an op line is written like op {}", crate::ops::LINES[0]))
    })?;
    let name = def.name();
    let wrong = |message: String, help: &str| Err(Problem::error(Pos::at(at), message).help(help));
    if Ident::new(name).is_none() {
        return wrong(format!("'{name}' cannot be the name of an operation"), "choose another name");
    }
    if let Some((key, _)) = def.attributes().find(|(key, _)| *key != "over" && Ident::new(key).is_none()) {
        return wrong(format!("no call could name the argument '{key}' of {name}, because it is a word of the grammar or no name"), "choose another name for it");
    }
    if crate::ops::standard().contains_key(name) {
        return wrong(format!("{name} is always there, so no op line can define it"), "leave out the line, or choose another name");
    }
    if Instructions::standard().find(name).is_some() {
        return wrong(format!("{name} is an instruction of the IR, so no op line can define it"), "choose another name");
    }
    // the same definition can say more here than its text, such as how to do it in parts
    let mut own = vec![];
    known.declare(&mut own, def).map_err(|e| Problem::error(Pos::at(at), e.to_string()).help("choose another name"))?;
    Ok(ItemKind::Op(Pos::at(at), own.remove(0)))
}

/// Reads a whole line with `item`.
fn read_line<'a, T>(text: &'a str, line: &Line, item: impl FnMut(&mut In<'a>) -> Res<T>) -> Result<T, Problem> {
    let whole = &text[line.start..line.end];
    read(text, line.start, line.end, item, |rest| guess(rest, whole)).map_err(|p| match import(whole) {
        // where reading stopped says nothing about it
        Some(word) => Problem::error(Pos::at(line.start), format!("there are no {word} lines: a model is one file")).help("write the functions and params of the other file here"),
        None => p,
    })
}

/// The first word of a line that was meant to bring in another file. A function or a value can have such a name too.
fn import(line: &str) -> Option<&str> {
    let end = line.find(|c| !Name::allows(c)).unwrap_or(line.len());
    let (word, rest) = line.split_at(end);
    let other = rest.trim_start().starts_with(['(', '=', ',', ':']);
    (matches!(word, "use" | "import" | "from" | "include") && !other).then_some(word)
}

/// What someone probably wanted who wrote `rest` where it cannot be read.
fn guess(rest: &str, line: &str) -> &'static str {
    let first = line.split_whitespace().next().unwrap_or("");
    match rest.chars().next() {
        _ if first == "def" => "a function starts with its name: mlp(x, p):",
        Some('@') => "a matrix product is written a *[axis] b, with the axis to sum over",
        _ => "",
    }
}

impl File {
    /// Reads a file. All lines with mistakes are reported, at most [`MAX_PROBLEMS`]. Whether names and axes make sense
    /// is checked by [`crate::flatten`]. The element types in `op` lines are those of [`moonlet::ops::known`].
    pub fn parse(text: &str) -> Result<File, Vec<Problem>> {
        File::parse_with(text, &ops::known())
    }

    /// Like [`File::parse`], with another table. An `op` line that it has too gets what it says beyond the text.
    pub fn parse_with(text: &str, known: &Instructions) -> Result<File, Vec<Problem>> {
        let mut problems = vec![];
        let (lines, end) = lines(text, &mut problems);
        let mut file = File { items: vec![], end };
        /// What indented lines belong to. After a head that cannot be read, they are read all the same.
        enum Below {
            Nothing,
            Fields,
            Body,
        }
        let mut below = Below::Nothing;
        for line in lines {
            if problems.len() >= MAX_PROBLEMS {
                break;
            }
            let whole = &text[line.start..line.end];
            let mut add = |r: Result<(), Problem>| problems.extend(r.err());
            if !line.indented {
                if let Some(at) = definition(whole) {
                    add(op(&whole[at..], line.start + at, known).map(|kind| file.items.push(Item { comments: line.comments, kind })));
                    below = Below::Nothing;
                    continue;
                }
                if is_storage(whole) {
                    file.items.push(Item { kind: ItemKind::Storage(Pos::at(line.start), one_line(whole)), comments: line.comments });
                    below = Below::Nothing;
                    continue;
                }
                let r = read_line(text, &line, head);
                below = match &r {
                    Ok(ItemKind::Function(_)) => Below::Body,
                    Ok(ItemKind::Params(_)) => Below::Fields,
                    Err(_) if whole.starts_with("params ") => Below::Fields,
                    Err(_) if !whole.starts_with("dim ") => Below::Body,
                    _ => Below::Nothing,
                };
                add(r.map(|kind| file.items.push(Item { comments: line.comments, kind })));
                continue;
            }
            match below {
                Below::Nothing => add(Err(Problem::error(Pos::at(line.start), "this line is indented, but it is not below the head of a function or of params"))),
                Below::Fields => add(read_line(text, &line, field).map(|f| {
                    if let Some(Item { kind: ItemKind::Params(p), .. }) = file.items.last_mut() {
                        p.fields.push(Field { comments: line.comments, ..f });
                    }
                })),
                Below::Body => add(read_line(text, &line, statement).map(|kind| {
                    if let Some(Item { kind: ItemKind::Function(g), .. }) = file.items.last_mut() {
                        g.body.push(Statement { comments: line.comments, kind });
                    }
                })),
            }
        }
        if problems.is_empty() {
            return Ok(file);
        }
        problems.sort_by_key(|p| p.pos.byte());
        Err(problems)
    }
}

impl std::str::FromStr for File {
    type Err = Vec<Problem>;
    fn from_str(text: &str) -> Result<File, Vec<Problem>> {
        File::parse(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Reads all of `text`, or gives the message.
    fn all<T>(text: &str, mut item: impl FnMut(&mut In) -> Res<T>) -> Result<T, String> {
        read(text, 0, text.len(), |i| item(i), |_| "").map_err(|p| p.message)
    }

    #[test_case(MAX_NAME => true; "the longest")]
    #[test_case(MAX_NAME + 1 => false; "one character more")]
    fn long_names(n: usize) -> bool {
        // two bytes each
        all(&"é".repeat(n), ident).is_ok()
    }

    /// Without a semicolon only the first value goes from layer to layer, also if a name ends the values.
    #[test]
    fn what_a_repeat_gets() {
        let e = all("repeat f over layer (x, w, k=h)", expr).unwrap();
        let ExprKind::Repeat { carried, rest, named, .. } = e.kind else { panic!("{e}") };
        assert_eq!((carried.len(), rest.len(), named.len()), (1, 1, 1));
    }

    #[test_case("t <= tok and same req(t, tok)" => Ok(()); "in any order")]
    #[test_case("t <= tok and t <= a" => Err("this condition can only be written t <= …, and only once".to_string()); "two limits")]
    #[test_case("same a(tok, t) and same b(tok, t)" => Err("this condition can only be written same b(tok, t), and only once".to_string()); "same twice")]
    #[test_case("same a(t, t)" => Err("this condition can only be written same a(tok, t), and only once".to_string()); "one axis twice")]
    #[test_case("same a(tok, t, t)" => Err("this condition can only be written same a(tok, t), and only once".to_string()); "three axes")]
    fn conditions_of_a_rename(text: &str) -> Result<(), String> {
        let axis = |a| Ident::new(a).unwrap();
        all(text, |i| conditions(i, &axis("tok"), &axis("t"))).map(|_| ())
    }

    #[test_case("from, x = f(y)" => None; "one of several values")]
    #[test_case("use : {t} = x" => None; "a value with a type")]
    fn another_file(line: &str) -> Option<&str> {
        import(line)
    }

    #[test_case("op gelu x{*} -> {*}" => Some(3); "a definition")]
    #[test_case("op  gelu" => Some(4); "two blanks")]
    #[test_case("op(x):" => None; "a function")]
    #[test_case("op (x) -> {t}:" => None; "a function with a blank")]
    #[test_case("option(x):" => None; "a longer word")]
    #[test_case("op" => None; "nothing after it")]
    fn definitions(line: &str) -> Option<usize> {
        definition(line)
    }

    #[test_case("system ckpt = f(x)" => false; "not a name")]
    #[test_case("systems = file" => false; "a longer word")]
    #[test_case("W : {a} as [b]" => false; "not along an axis")]
    #[test_case("W(x) : {a} as [b] along f" => false; "a head")]
    fn storage(line: &str) -> bool {
        is_storage(line)
    }
}
