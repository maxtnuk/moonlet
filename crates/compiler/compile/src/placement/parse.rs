//! Reading a placement. Spacing is free, and each line is read by itself, so that one mistake does not hide the next.

use crate::placement::{InputAxis, LevelRef, Line, LineKind, Part, Placement, Target, Use, Uses, ValueRef, What};
use moonlet::Name;
use moonlet_logical::reading::{arrow, blank, letters, need, not, read, separated, separated_by, space, t, yes, Fail, In, Res, Why};
use moonlet_logical::syntax::Comments;
use moonlet_logical::{Ident, Pos, Problem, MAX_PROBLEMS};
use winnow::combinator::{alt, cut_err, opt, peek, repeat};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::stream::Location;
use winnow::token::literal;

/// What a value becomes that nothing divides.
const WHOLE: &str = "whole";
const LOGICAL: &str = ".logical.moonlet";
const TOPOLOGY: &str = ".topo.moonlet";

// ---------------- words ----------------

/// The name of something in the logical file.
fn name<'a>(what: &'static str) -> impl Parser<In<'a>, Ident, ErrMode<Fail>> {
    cut_err(|i: &mut In| {
        let at = i.current_token_start();
        let s = letters(i)?;
        match Ident::new(s) {
            Some(mut n) => {
                n.pos = Pos::at(at);
                Ok(n)
            }
            None if s.starts_with(|c: char| c.is_ascii_digit()) => Err(ErrMode::Backtrack(Fail { at, why: Why::Unnamed })),
            None => not(at, "nothing in a logical file can have this name", "it is a word of the grammar, or too long"),
        }
    })
    .context(Why::Want(what))
}

fn level(i: &mut In) -> Res<LevelRef> {
    let at = i.current_token_start();
    let s = cut_err(letters).context(Why::Want("a level of the topology")).parse_next(i)?;
    Ok(LevelRef { name: Name::new(s).expect("both have the same letters"), pos: Pos::at(at) })
}

fn size(i: &mut In) -> Res<usize> {
    let at = i.current_token_start();
    let s = cut_err(letters).context(Why::Want("a number")).parse_next(i)?;
    match s.parse() {
        Ok(0) => not(at, "a size has to be at least 1", ""),
        Ok(n) => Ok(n),
        Err(_) if s.bytes().all(|c| c.is_ascii_digit()) => not(at, "this number is too large", ""),
        Err(_) => Err(ErrMode::Cut(Fail { at, why: Why::Want("a number") })),
    }
}

/// `·` or `*`, which mean the same.
fn dot(i: &mut In) -> Res<()> {
    alt((t("·"), t("*"))).parse_next(i)
}

// ---------------- lines ----------------

/// `place model on G:`
fn head(i: &mut In) -> Res<(Ident, Ident)> {
    letters(i)?;
    let function = name("the function to place").parse_next(i)?;
    cut_err(letters.verify(|w: &str| w == "on")).context(Why::Want("on")).parse_next(i)?;
    let on = name("a name for the topology").parse_next(i)?;
    need(":").parse_next(i)?;
    Ok((function, on))
}

fn line(i: &mut In) -> Res<LineKind> {
    let order = peek(opt((letters, arrow, literal("(")))).parse_next(i)?.is_some();
    let change = peek(opt((repeat::<_, _, (), _, _>(1.., (alt((letters.void(), literal(",").void(), literal(".").void())), space)), arrow))).parse_next(i)?.is_some();
    if change && !order {
        return self::change(i);
    }
    if order {
        let axis = name("an axis").parse_next(i)?;
        arrow(i)?;
        need("(").parse_next(i)?;
        let levels = separated_by(i, dot, level)?;
        need(")").parse_next(i)?;
        return Ok(LineKind::Order { axis, levels });
    }
    let levels = separated(i, ",", level)?;
    need(":").parse_next(i)?;
    Ok(LineKind::Divide { levels, what: what(i)? })
}

/// `k, attention.v → whole`
fn change(i: &mut In) -> Res<LineKind> {
    let values = separated(i, ",", |i| Ok(ValueRef(separated(i, ".", |i| name("a value").parse_next(i))?)))?;
    arrow(i)?;
    let at = i.current_token_start();
    if yes(i, "(")? {
        return not(at, "an order of levels is for one axis, and this names values", "write → whole, or the levels and an axis: → chip: hidden");
    }
    let first = cut_err(letters).context(Why::Want("whole, or a level and an axis, or an order of levels in parentheses")).parse_next(i)?;
    if first == WHOLE && peek(opt(alt((literal(":"), literal(","))))).parse_next(i)?.is_none() {
        return Ok(LineKind::Change { values, to: Target::Whole });
    }
    let mut levels = vec![LevelRef { name: Name::new(first).expect("both have the same letters"), pos: Pos::at(at) }];
    if peek(opt(dot)).parse_next(i)?.is_some() {
        return not(at, "an order of levels stands in parentheses", "as in ffn → (chip·node)");
    }
    while yes(i, ",")? {
        levels.push(level(i)?);
    }
    if !yes(i, ":")? {
        return not(at, format!("after → comes {WHOLE}, or a level and what is divided over it"), "as in k → whole, k → chip: hidden, or k → chip: whole");
    }
    let axis = Some(name("an axis, or whole").parse_next(i)?).filter(|a| a.as_str() != WHOLE);
    Ok(LineKind::Change { values, to: Target::Over { levels, axis } })
}

fn what(i: &mut In) -> Res<What> {
    if yes(i, "(")? {
        let parts = separated_by(i, dot, |i| Ok(Part { axis: name("an axis").parse_next(i)?, pieces: if yes(i, ":")? { Some(size(i)?) } else { None } }))?;
        need(")").parse_next(i)?;
        return Ok(What::Axes(parts));
    }
    let first = name("an axis").parse_next(i)?;
    if yes(i, "(")? {
        let sizes = separated_by(i, dot, size)?;
        need(")").parse_next(i)?;
        return Ok(What::Blocks(first, sizes));
    }
    if peek(opt(alt((literal("."), literal(","))))).parse_next(i)?.is_none() {
        return Ok(What::Axis(first));
    }
    let mut all = vec![];
    let mut next = Some(first);
    while let Some(first) = next {
        let at = i.current_token_start();
        let mut input = vec![first];
        while yes(i, ".")? {
            input.push(name("an axis").parse_next(i)?);
        }
        let axis = input.pop().expect("it has at least one");
        if input.is_empty() {
            return not(at, format!("only the axes of single inputs, such as x.{axis}, can stand in a list"), "write a line for each axis");
        }
        all.push(InputAxis { input, axis });
        next = if yes(i, ",")? { Some(name("an input and its axis, such as x.hidden").parse_next(i)?) } else { None };
    }
    Ok(What::Inputs(all))
}

/// What someone probably wanted who wrote `rest` where it cannot be read.
fn guess(rest: &str) -> &'static str {
    match rest {
        r if r.starts_with('×') || r.starts_with('⋅') => "the sign between the parts is ·, or * if that is easier to type",
        r if r.starts_with('·') || r.starts_with('*') => "several parts stand in parentheses, as in (kv · g)",
        r if r.starts_with(',') => "parts in parentheses have · or * between them",
        _ => "",
    }
}

/// The rest of a line that starts with `word`. A level or axis can have this name too: `use: hidden`.
fn after<'a>(body: &'a str, word: &str) -> Option<&'a str> {
    let rest = body.strip_prefix(word)?;
    let next = rest.trim_start_matches(blank);
    let own = next.starts_with([':', ',', '→']) || next.starts_with("->") || (next.len() == rest.len() && !rest.is_empty());
    (!own).then_some(next)
}

impl Placement {
    /// Reads a file. All lines with mistakes are reported, at most [`MAX_PROBLEMS`]. Whether the axes and levels exist is
    /// checked by [`Placement::bind`].
    pub fn parse(text: &str) -> Result<Placement, Vec<Problem>> {
        let mut problems: Vec<Problem> = vec![];
        let (mut logical, mut topology): (Option<Use>, Option<Use>) = (None, None);
        // the names are missing if the line has a mistake
        let mut head_line: Option<(Comments, Option<(Ident, Ident)>)> = None;
        let (mut lines, mut above) = (vec![], vec![]);
        let mut early = false;
        let mut from = 0;
        for part in text.split_inclusive('\n') {
            let begin = from;
            from += part.len();
            if problems.len() >= MAX_PROBLEMS {
                break;
            }
            let (code, comment) = match part.split_once('#') {
                Some((code, c)) => (code, Some(c.trim_end().to_string())),
                None => (part, None),
            };
            let body = code.trim_matches(blank);
            if body.is_empty() {
                above.extend(comment);
                continue;
            }
            let start = begin + (code.len() - code.trim_start_matches(blank).len());
            let end = start + body.len();
            let pos = Pos::at(start);
            let comments = Comments { above: std::mem::take(&mut above), after: comment };
            if let Some(file) = after(body, "use") {
                let at = Pos::at(end - file.len());
                let (slot, kind) = if file.ends_with(LOGICAL) {
                    (&mut logical, "logical file")
                } else if file.ends_with(TOPOLOGY) {
                    (&mut topology, "topology")
                } else {
                    problems.push(Problem::error(at, format!("use needs a file whose name ends in {LOGICAL} or {TOPOLOGY}")));
                    continue;
                };
                if slot.is_some() {
                    problems.push(Problem::error(at, format!("there are two use lines with a {kind}")));
                } else if head_line.is_some() || !lines.is_empty() {
                    problems.push(Problem::error(pos, "the use lines come before all others"));
                }
                *slot = Some(Use { comments, pos, file: file.to_string() });
            } else if after(body, "place").is_some() {
                if head_line.is_some() {
                    problems.push(Problem::error(pos, "there are two place lines").help("write a file for each placement"));
                    continue;
                }
                let r = read(text, start, end, head, guess).map_err(|p| problems.push(p)).ok();
                head_line = Some((comments, r));
            } else {
                if head_line.is_none() && !early {
                    early = true;
                    problems.push(Problem::error(pos, "before this there has to be a line 'place <function> on <topology>:'"));
                }
                match read(text, start, end, line, guess) {
                    Ok(kind) => lines.push(Line { comments, kind }),
                    Err(p) => problems.push(p),
                }
            }
        }
        if head_line.is_none() && !early && problems.len() < MAX_PROBLEMS {
            problems.push(Problem::error(Pos::NONE, "there is no line 'place <function> on <topology>:'"));
        }
        let (missing, given) = if logical.is_none() { (LOGICAL, &topology) } else { (TOPOLOGY, &logical) };
        if let (Some(u), true) = (given, logical.is_none() || topology.is_none()) {
            problems.push(Problem::error(u.pos, format!("there is no line 'use <name>{missing}'")).help("write both use lines, or none"));
        }
        match (head_line, problems.is_empty()) {
            (Some((comments, Some((function, on)))), true) => {
                let uses = logical.zip(topology).map(|(logical, topology)| Uses { logical, topology });
                Ok(Placement { uses, comments, function, on, lines, end: above })
            }
            _ => {
                problems.sort_by_key(|p| p.pos.byte());
                Err(problems)
            }
        }
    }
}

impl std::str::FromStr for Placement {
    type Err = Vec<Problem>;
    fn from_str(text: &str) -> Result<Placement, Vec<Problem>> {
        Placement::parse(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// `->` and `*` can be typed everywhere, and `→` and `·` are printed.
    #[test_case("ffn -> (chip·node)", "ffn → (chip·node)"; "an order")]
    #[test_case("k,g.v->whole", "k, g.v → whole"; "whole")]
    #[test_case("a -> chip: h", "a → chip: h"; "along another axis")]
    #[test_case("ffn -> (chip*node)", "ffn → (chip·node)"; "an order with a star")]
    #[test_case("chip: (kv * g:2)", "chip: (kv · g:2)"; "parts")]
    #[test_case("node: n (12*10 * 10)", "node: n (12·10·10)"; "blocks")]
    #[test_case("k -> node,chip:whole", "k → node,chip: whole"; "whole over some levels")]
    #[test_case("use -> whole", "use → whole"; "a value with the name of a word")]
    #[test_case("place->chip: h", "place → chip: h"; "a word without a space")]
    fn signs_that_can_be_typed(typed: &str, printed: &str) {
        let text = |line| format!("place f on G:\n  {line}\n");
        assert_eq!(Placement::parse(&text(typed)).unwrap().to_string(), text(printed));
    }
}
