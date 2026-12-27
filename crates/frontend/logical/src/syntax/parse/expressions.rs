use super::elem;
use super::words::{axes, constant, decimal, digit_first, entry, ident, layers, list, name, need_arrow, number, raw, size, word};
use crate::reading::{need, not, space, t, yes, Fail, In, Res, Why};
use crate::syntax::{AxisSize, Bound, Condition, Expr, ExprKind, Ident, Named, NamedValue, Pos, Reach};
use winnow::combinator::{alt, cut_err, not as not_next, opt, peek, preceded, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::stream::Location;
use winnow::token::literal;

pub(super) fn node(at: usize, kind: ExprKind) -> Expr {
    Expr { pos: Pos::at(at), kind }
}

pub(super) fn expr(i: &mut In) -> Res<Expr> {
    let mut a = product(i)?;
    loop {
        let at = i.current_token_start();
        let add = yes(i, "+")?;
        // a `-` before a `>` is an arrow, and no minus
        if !add && opt((literal("-"), not_next(">"), space)).parse_next(i)?.is_none() {
            return Ok(a);
        }
        let b = cut_err(product).context(Why::Want(if add { "a value to add" } else { "a value to subtract" })).parse_next(i)?;
        let (left, right) = (Box::new(a), Box::new(b));
        a = node(at, if add { ExprKind::Add(left, right) } else { ExprKind::Sub(left, right) });
    }
}

pub(super) fn value<'a>(what: &'static str) -> impl Parser<In<'a>, Expr, ErrMode<Fail>> {
    cut_err(expr).context(Why::Want(what))
}

pub(super) fn product(i: &mut In) -> Res<Expr> {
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
            return not(at, if divide { "`*[…]` and `/` are mixed without parentheses" } else { "`*` and `*[…]` are mixed without parentheses" }, "put parentheses around what is computed first");
        }
        before = Some(contract);
        let over = if contract { axes(i)? } else { vec![] };
        let b = cut_err(postfix).context(Why::Want(if divide { "a value to divide by" } else { "a value to multiply by" })).parse_next(i)?;
        let (left, right) = (Box::new(a), Box::new(b));
        a = node(at, if contract { ExprKind::Contract { left, right, over } } else if divide { ExprKind::Div(left, right) } else { ExprKind::Mul(left, right) });
    }
}

pub(super) fn postfix(i: &mut In) -> Res<Expr> {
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
            if i.as_ref().starts_with(['+', '-', '*', '/', '·', '⊙']) {
                return not(i.current_token_start(), "a computation that begins with a number cannot stand here", "compute it on a line before, and write its name here");
            }
            need("]").parse_next(i)?;
            a = node(at, ExprKind::Entry { value: of, axis: axis.clone(), index });
            continue;
        }
        let ids = Box::new(value("what to select, as `[axis=number]` or `[axis=value]`").parse_next(i)?);
        let new = opt(preceded(alt((t("<-"), t("←"))), value("the value to write"))).parse_next(i)?;
        need("]").parse_next(i)?;
        a = node(at, match new {
            Some(v) => ExprKind::Update { table: of, axis, ids, value: Box::new(v) },
            None => ExprKind::Lookup { table: of, axis, ids },
        });
    }
}

pub(super) fn primary(i: &mut In) -> Res<Expr> {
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
        Some("window") if is_window(i)? => return window(i, at),
        Some("join") => return join(i, at),
        Some("convert") => return convert(i, at),
        Some("shift") => return not(at, "`shift` is only read as in `X = f(shift(X, layer, +1, fill=x), …)`", "write `x = repeat f over layer (x, …)`"),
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

pub(super) fn named(i: &mut In) -> Res<Named> {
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
    let at = i.current_token_start();
    if let Some(all) = opt(preceded(t("("), |i: &mut _| list(i, ")", ident))).parse_next(i)? {
        let [a, .., b] = &all[..] else { return not(at, format!("the axis of `{name}` stands without parentheses"), "") };
        return not(at, format!("`{name}` takes one axis, not {}", all.len()), format!("name one axis in a call. A sum over several is `sum(sum(x, over={a}), over={b})`"));
    }
    let axis = cut_err(ident).context(Why::Want("an axis")).parse_next(i)?;
    let value = if yes(i, ":")? { NamedValue::NewAxis { axis, size: size(i)? } } else { NamedValue::Axis(axis) };
    Ok(Named { name, value })
}

/// Values, then `name=…`, up to the closing parenthesis.
pub(super) fn arguments(i: &mut In) -> Res<(Vec<Expr>, Vec<Named>)> {
    let (mut args, mut names) = (vec![], vec![]);
    list(i, ")", |i| {
        let at = i.current_token_start();
        if let Some(n) = opt(named).parse_next(i)? {
            names.push(n);
        } else if names.is_empty() {
            args.push(value("a value or `)`").parse_next(i)?);
        } else {
            return not(at, "a value comes after `name=axis`", "write the values first");
        }
        Ok(())
    })?;
    Ok((args, names))
}

pub(super) fn repeat(i: &mut In, at: usize) -> Res<Expr> {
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
                return not(first, "`repeat` needs a value to start with", "");
            }
            let rest = carried.split_off(1);
            return Ok(node(at, ExprKind::Repeat { function, layers, carried, rest, named }));
        }
    }
}

pub(super) fn rename(i: &mut In, at: usize) -> Res<Expr> {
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
            return not(here, format!("the new axis gets its size from `{from}`, not from `{of}`"), "");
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

/// The value, and the bracket that will end it all: `)`, or `}` as in the flat form `unflatten x {hidden → head:4, hd:2}`.
pub(super) fn regrouped(i: &mut In) -> Res<(Box<Expr>, &'static str)> {
    if yes(i, "(")? {
        let value = Box::new(value("a value").parse_next(i)?);
        need(",").parse_next(i)?;
        return Ok((value, ")"));
    }
    let x = cut_err(ident).context(Why::Want("(")).parse_next(i)?;
    need("{").parse_next(i)?;
    Ok((Box::new(Expr { pos: x.pos, kind: ExprKind::Path(vec![x]) }), "}"))
}

pub(super) fn unflatten(i: &mut In, at: usize) -> Res<Expr> {
    word("unflatten").parse_next(i)?;
    let (value, from, to) = apart(i)?;
    Ok(node(at, ExprKind::Unflatten { value, from, to }))
}

/// `cut(m, mix -> pre:4, post)`
pub(super) fn cut(i: &mut In, at: usize) -> Res<Expr> {
    word("cut").parse_next(i)?;
    let (value, from, to) = apart(i)?;
    Ok(node(at, ExprKind::Cut { value, from, to }))
}

/// `(x, hidden -> head:4, hd)`: a value, an axis of it, and new axes, which can have a size.
pub(super) fn apart(i: &mut In) -> Res<(Box<Expr>, Ident, Vec<AxisSize>)> {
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

/// `window` is no reserved word, because values and axes are called so: only `window(` and `window x {` begin one.
fn is_window(i: &mut In) -> Res<bool> {
    Ok(peek(opt((word("window"), alt((t("(").void(), (ident, t("{")).void()))))).parse_next(i)?.is_some())
}

/// `window(x, row -> out, a:3, stride=2, before=1, after=1)`
pub(super) fn window(i: &mut In, at: usize) -> Res<Expr> {
    word("window").parse_next(i)?;
    let (value, end) = regrouped(i)?;
    let from = name("an axis").parse_next(i)?;
    need_arrow(i)?;
    let to = name("the name of the axis of the windows").parse_next(i)?;
    need(",").parse_next(i)?;
    let axis = name("the name of the axis inside of a window").parse_next(i)?;
    let by = AxisSize { axis, size: if yes(i, ":")? { Some(size(i)?) } else { None } };
    let (mut reach, mut said) = (Reach::default(), [false; Reach::WORDS.len()]);
    while yes(i, ",")? {
        let here = i.current_token_start();
        let key = name("`stride=`, `dilation=`, `before=` or `after=`").parse_next(i)?;
        let Some(k) = Reach::WORDS.iter().position(|(w, _)| *w == key.as_str()).filter(|k| !said[*k]) else {
            return not(here, format!("`window` does not take `{key}` here"), "it is written `window(x, row -> out, a:3, stride=2, dilation=1, before=1, after=1)`, and the last four can be left out");
        };
        need("=").parse_next(i)?;
        said[k] = true;
        *reach.number(k) = if Reach::WORDS[k].1 == 0 { cut_err(number).context(Why::Want("a whole number")).parse_next(i)? } else { size(i)? };
    }
    need(end).parse_next(i)?;
    Ok(node(at, ExprKind::Window { value, from, to, by, reach }))
}

pub(super) fn flatten(i: &mut In, at: usize) -> Res<Expr> {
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
pub(super) fn join(i: &mut In, at: usize) -> Res<Expr> {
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
        return not(at, "`join` needs the name of an axis for every value", "write the values and then their axes: `join(a, b, x, y -> z)`");
    }
    for (at, e) in values.split_off(all / 2) {
        let axis = if let ExprKind::Path(p) = &e.kind { p.first().filter(|_| p.len() == 1) } else { None };
        let Some(axis) = axis else { return not(at, "this has to be the name of an axis", "write the values and then their axes: `join(a, b, x, y -> z)`") };
        from.push(axis.clone());
    }
    let values = values.into_iter().map(|(_, e)| e).collect();
    Ok(node(at, ExprKind::Join { values, from, to }))
}

/// `convert(x, to=bf16)`
pub(super) fn convert(i: &mut In, at: usize) -> Res<Expr> {
    word("convert").parse_next(i)?;
    need("(").parse_next(i)?;
    let value = Box::new(value("a value").parse_next(i)?);
    need(",").parse_next(i)?;
    cut_err((word("to"), t("="))).context(Why::Want("`to=<element type>`")).parse_next(i)?;
    let to = elem(i)?;
    need(")").parse_next(i)?;
    Ok(node(at, ExprKind::Convert { value, to }))
}

pub(super) fn bound(i: &mut In) -> Res<Bound> {
    let a = name("an axis, or a value as in `slot[tok]`").parse_next(i)?;
    if !yes(i, "[")? {
        return Ok(Bound::Axis(a));
    }
    let axis = name("an axis").parse_next(i)?;
    need("]").parse_next(i)?;
    Ok(Bound::Entry { value: a, axis })
}

/// `same req(tok, t) and t <= tok`
pub(super) fn conditions(i: &mut In, from: &Ident, to: &Ident) -> Res<Condition> {
    let mut c = Condition::default();
    loop {
        let at = i.current_token_start();
        if opt(word("same")).parse_next(i)?.is_some() {
            let of = name("an axis").parse_next(i)?;
            need("(").parse_next(i)?;
            let both = list(i, ")", |i| name("an axis").parse_next(i))?;
            if !(both.len() == 2 && both.contains(from) && both.contains(to) && c.same.is_none()) {
                return not(at, format!("this condition can only be written `same {of}({from}, {to})`, and only once"), "");
            }
            c.same = Some(of);
        } else {
            let left = name("a condition such as `t <= tok`").parse_next(i)?;
            cut_err(alt((t("<="), t("≤")))).context(Why::Want("<=")).parse_next(i)?;
            if left != *to || c.until.is_some() {
                return not(at, format!("this condition can only be written `{to} <= …`, and only once"), "");
            }
            c.until = Some(bound(i)?);
        }
        if opt(alt((word("and"), t("∧")))).parse_next(i)?.is_none() {
            return Ok(c);
        }
    }
}
