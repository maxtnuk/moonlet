//! Reading a file. Spacing and line breaks inside brackets are free. Each line is read by itself, so that one mistake
//! does not hide the next.
//!
//! The symbols of older files (`·[a]`, `⊙`, `→`, `≤`, `x⟨π a⟩`, `f over a (x)`, `rename x {a → b}`) are read as well.

mod expressions;
mod lines;
mod words;

use self::expressions::{expr, named, node, value};
use self::lines::{lines, one_line, Line};
use self::words::{ident, layers, list, name, number, size, word};
use crate::error::{Problem, MAX_PROBLEMS};
use crate::reading::{arrow, need, not, read, separated, space, t, yes, In, Res, Why};
use crate::syntax::signs::signed;
use crate::syntax::{AxisSize, Comments, Dim, DimSize, Elem, Expr, ExprKind, Field, File, Function, Ident, Input, Item, ItemKind, Named, Params, Pos, Statement, StatementKind, Type};
use moonlet::error::ParseReason;
use moonlet::ops::{self, Instructions};
use moonlet::{Name, OpDef};
use winnow::combinator::{alt, cut_err, eof, opt, peek, preceded, terminated};
use winnow::prelude::*;
use winnow::stream::{Location, LocatingSlice};
use winnow::token::{any, take_while};

/// `bf16` or `nvfp4(hidden)`
fn elem(i: &mut In) -> Res<Elem> {
    let dtype = name("an element type").parse_next(i)?;
    let along = if yes(i, "(")? { Some(terminated(name("an axis"), need(")")).parse_next(i)?) } else { None };
    Ok(Elem { dtype, along })
}

/// Only if a name comes next.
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
    let name = name("a type: `{axis, …}` or the name of a `params` group").parse_next(i)?;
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
    if name("the name to the left of `=`").parse_next(i)? != *x {
        return not(at, format!("`shift` can only read `{x}`, which this line makes"), "");
    }
    need(",").parse_next(i)?;
    let axis = name("an axis").parse_next(i)?;
    need(",").parse_next(i)?;
    (need("+1"), need(","), need("fill"), need("=")).parse_next(i)?;
    let first = value("the value of the first layer").parse_next(i)?;
    need(")").parse_next(i)?;
    let args = if yes(i, ",")? { list(i, ")", |i| value("a value or `)`").parse_next(i))? } else { need(")").map(|_| vec![]).parse_next(i)? };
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
    let names = if yes(i, "(")? { list(i, ")", |i| name("a name").parse_next(i))? } else { separated(i, ",", |i| name("`name = value` or `return`").parse_next(i))? };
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
    let name = name("`dim`, `params`, or the head of a function").parse_next(i)?;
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
        Problem::error(Pos::at(at + byte), reason.to_string()).help(format!("an `op` line is written like `op {}`", crate::ops::LINES[0]))
    })?;
    let name = def.name();
    let wrong = |message: String, help: &str| Err(Problem::error(Pos::at(at), message).help(help));
    if Ident::new(name).is_none() {
        return wrong(format!("`{name}` cannot be the name of an operation"), "choose another name");
    }
    if let Some((key, _)) = def.attributes().find(|(key, _)| *key != "over" && Ident::new(key).is_none()) {
        return wrong(format!("no call could name the argument `{key}` of `{name}`, because it is a word of the grammar or no name"), "choose another name for it");
    }
    if crate::ops::standard().contains_key(name) {
        return wrong(format!("`{name}` is always there, so no `op` line can define it"), "leave out the line, or choose another name");
    }
    if Instructions::standard().find(name).is_some() {
        return wrong(format!("`{name}` is an instruction of the IR, so no `op` line can define it"), "choose another name");
    }
    // the same definition can say more here than its text, such as how to do it in parts
    let mut own = vec![];
    known.declare(&mut own, def).map_err(|e| Problem::error(Pos::at(at), e.to_string()).help("choose another name"))?;
    Ok(ItemKind::Op(Pos::at(at), own.remove(0)))
}

impl Line {
    fn read<'a, T>(&self, text: &'a str, item: impl FnMut(&mut In<'a>) -> Res<T>) -> Result<T, Problem> {
        let whole = &text[self.start..self.end];
        read(text, self.start, self.end, item, |rest| guess(rest, whole)).map_err(|p| match import(whole) {
            // the place where reading stopped says nothing about this mistake
            Some(word) => Problem::error(Pos::at(self.start), format!("there are no `{word}` lines: a model is one file")).help("write the functions and `params` of the other file here"),
            None => p,
        })
    }
}

/// The first word of a line that was meant to bring in another file. A function or a value can have such a name too.
fn import(line: &str) -> Option<&str> {
    let end = line.find(|c| !Name::allows(c)).unwrap_or(line.len());
    let (word, rest) = line.split_at(end);
    let other = rest.trim_start().starts_with(['(', '=', ',', ':']);
    (matches!(word, "use" | "import" | "from" | "include") && !other).then_some(word)
}

fn guess(rest: &str, line: &str) -> String {
    let first = line.split_whitespace().next().unwrap_or("");
    match rest.chars().next() {
        _ if first == "def" => "a function starts with its name: `mlp(x, p):`".to_string(),
        Some('@') => "a matrix product is written `a *[axis] b`, with the axis to sum over".to_string(),
        _ => as_in_a_plan(line.strip_suffix(rest).unwrap_or_default(), rest).unwrap_or_default(),
    }
}

/// A computation as a line of the IR has it: `dot x[t, h], w[h, o] over=h`, without parentheses and with the axes of the values.
fn as_in_a_plan(before: &str, rest: &str) -> Option<String> {
    let word = before.trim_end().rsplit(|c| !Name::allows(c)).next()?;
    let def = crate::ops::standard().get(word);
    // a name after a name can be any mistake, if the first one is no operation
    let usual = signed(word, &[], &[]).or_else(|| def.map(|d| format!("`{word}` is called as `{}`", crate::ops::usage(d))))?;
    if !rest.starts_with(Name::allows) {
        return None;
    }
    let Ok((args, named)) = operands.parse(LocatingSlice::new(rest)) else { return Some(usual) };
    let function = Ident::new(word)?;
    Some(signed(word, &args, &named).unwrap_or_else(|| format!("write `{}`", Expr { pos: Pos::NONE, kind: ExprKind::Call { function, args, named } })))
}

fn operands(i: &mut In) -> Res<(Vec<Expr>, Vec<Named>)> {
    let read = separated(i, ",", |i| {
        let at = i.current_token_start();
        let name = ident(i)?;
        let axes = if yes(i, "[")? { Some(list(i, "]", ident)?) } else { None };
        Ok((node(at, ExprKind::Path(vec![name])), axes))
    })?;
    // x[i] alone can be an entry of x
    if read.iter().any(|(_, axes)| axes.is_some()) && read.iter().all(|(_, axes)| axes.as_ref().is_none_or(|a| a.len() < 2)) {
        return not(0, "these can be entries", "");
    }
    let mut keys = vec![];
    while !i.is_empty() {
        keys.push(named(i)?);
    }
    Ok((read.into_iter().map(|(x, _)| x).collect(), keys))
}

impl File {
    /// Reads a file. All lines with mistakes are reported, at most [`MAX_PROBLEMS`]. Whether names and axes make sense
    /// is checked by [`crate::flatten`]. The element types in `op` lines are those of [`moonlet::ops::known`].
    pub fn parse(text: &str) -> Result<File, Vec<Problem>> {
        File::parse_with(text, &ops::known())
    }

    /// Like [`File::parse`], with the instructions of another table. If the table has the same definition as an `op` line, the one in the table is
    /// used, which can say more than the text.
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
                let r = line.read(text, head);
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
                Below::Nothing => add(Err(Problem::error(Pos::at(line.start), "this line is indented, but it is not below the head of a function or of `params`"))),
                Below::Fields => add(line.read(text, field).map(|f| {
                    if let Some(Item { kind: ItemKind::Params(p), .. }) = file.items.last_mut() {
                        p.fields.push(Field { comments: line.comments, ..f });
                    }
                })),
                Below::Body => add(line.read(text, statement).map(|kind| {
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
    use super::expressions::conditions;
    use super::*;
    use crate::syntax::MAX_NAME;
    use test_case::test_case;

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
    #[test_case("t <= tok and t <= a" => Err("this condition can only be written `t <= …`, and only once".to_string()); "two limits")]
    #[test_case("same a(tok, t) and same b(tok, t)" => Err("this condition can only be written `same b(tok, t)`, and only once".to_string()); "same twice")]
    #[test_case("same a(t, t)" => Err("this condition can only be written `same a(tok, t)`, and only once".to_string()); "one axis twice")]
    #[test_case("same a(tok, t, t)" => Err("this condition can only be written `same a(tok, t)`, and only once".to_string()); "three axes")]
    fn conditions_of_a_rename(text: &str) -> Result<(), String> {
        let axis = |a| Ident::new(a).unwrap();
        all(text, |i| conditions(i, &axis("tok"), &axis("t"))).map(|_| ())
    }

    #[test_case("from, x = f(y)" => None; "one of several values")]
    #[test_case("use : {t} = x" => None; "a value with a type")]
    fn another_file(line: &str) -> Option<&str> {
        import(line)
    }

    #[test_case("y = dot ", "x[t, h], w[h, o] over=h" => "write `x *[h] w`"; "a sum of products")]
    #[test_case("y = matmul ", "x[t, h], w[h, o] contract=h" => "write `x *[h] w`"; "its name in the IR")]
    #[test_case("y = é + dot ", "x, w over=h" => "write `x *[h] w`"; "no axes, after other letters")]
    #[test_case("return softmax ", "x[t, h] over=h" => "write `softmax(x, over=h)`"; "a key")]
    #[test_case("return softmax ", "x[h] over=h" => "`softmax` is called as `softmax(x, over=<axis>)`"; "one axis, or an entry")]
    #[test_case("return silu ", "x + y" => "`silu` is called as `silu(x)`"; "more than operands")]
    #[test_case("return silu ", "'x'" => ""; "no operand")]
    #[test_case("from = x ", "x" => ""; "no operation")]
    fn lines_of_a_plan(before: &str, rest: &str) -> String {
        as_in_a_plan(before, rest).unwrap_or_default()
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
