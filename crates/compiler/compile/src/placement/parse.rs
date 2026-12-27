//! Spacing is free, and each line is read by itself, so that one mistake does not hide the next.

use crate::placement::{InTurn, InputAxis, LevelRef, Line, LineKind, Part, Placement, Target, ValueRef, What, AHEAD, TIME};
use moonlet::{code, Name};
use moonlet_logical::reading::{arrow, blank, letters, need, not, read, separated, separated_by, space, t, yes, Fail, In, Res, Why};
use moonlet_logical::syntax::Comments;
use moonlet_logical::{Help, Ident, Pos, Problem, Words, MAX_PROBLEMS};
use moonlet_utils::text::join;
use winnow::combinator::{alt, cut_err, eof, opt, peek, repeat};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::stream::Location;
use winnow::token::literal;

const WHOLE: &str = "whole";
/// Older files have such lines.
const USE: &str = "delete this line. The model and the topology are those of the folder, or those that are given with the placement";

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
    if levels.len() == 1 && levels[0].name.as_str() == TIME && peek(opt((space, letters, space, literal(":")))).parse_next(i)?.is_some() {
        let axis = name("an axis").parse_next(i)?;
        need(":").parse_next(i)?;
        return Ok(LineKind::Time(InTurn { axis, pieces: size(i)?, ahead: ahead(i)? }));
    }
    let what = what(i, &levels)?;
    Ok(LineKind::Divide { levels, what })
}

/// `ahead=2`, if it is there
fn ahead(i: &mut In) -> Res<Option<usize>> {
    if peek(opt(letters.verify(|w: &str| w == AHEAD))).parse_next(i)?.is_none() {
        return Ok(None);
    }
    letters(i)?;
    need("=").parse_next(i)?;
    let at = i.current_token_start();
    match cut_err(letters).context(Why::Want("a number")).parse_next(i)?.parse() {
        Ok(n) => Ok(Some(n)),
        Err(_) => Err(ErrMode::Cut(Fail { at, why: Why::Want("a number") })),
    }
}

/// `k, attention.v → whole`
fn change(i: &mut In) -> Res<LineKind> {
    let values = separated(i, ",", |i| Ok(ValueRef(separated(i, ".", |i| name("a value").parse_next(i))?)))?;
    arrow(i)?;
    let at = i.current_token_start();
    if yes(i, "(")? {
        return not(at, "an order of levels is for one axis, and this names values", Help::from("write ").with(Words::line("→", WHOLE)).with(", or the levels and an axis: ").with(Words::line("→ chip", "hidden")));
    }
    let first = cut_err(letters).context(Why::Want("`whole`, or a level and an axis, or an order of levels in parentheses")).parse_next(i)?;
    if first == WHOLE && peek(opt(alt((literal(":"), literal(","))))).parse_next(i)?.is_none() {
        return Ok(LineKind::Change { values, to: Target::Whole });
    }
    let mut levels = vec![LevelRef { name: Name::new(first).expect("both have the same letters"), pos: Pos::at(at) }];
    if peek(opt(dot)).parse_next(i)?.is_some() {
        return not(at, "an order of levels stands in parentheses", Help::from("as in ").with(Words::line("ffn →", "(chip·node)")));
    }
    while yes(i, ",")? {
        levels.push(level(i)?);
    }
    if !yes(i, ":")? {
        return not(at, format!("after `→` comes `{WHOLE}`, or a level and what is divided over it"), Help::from("as in ").with(Words::line("k →", WHOLE)).with(", ").with(Words::line("k → chip", "hidden")).with(", or ").with(Words::line("k → chip", WHOLE)));
    }
    let axis = Some(name("an axis, or `whole`").parse_next(i)?).filter(|a| a.as_str() != WHOLE);
    Ok(LineKind::Change { values, to: Target::Over { levels, axis } })
}

fn what(i: &mut In, levels: &[LevelRef]) -> Res<What> {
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
            let help = if all.is_empty() { a_list(i, levels, axis.clone())? } else { None };
            return not(at, format!("only the axes of single inputs, such as `x.{axis}`, can stand in a list"), help.unwrap_or("write a line for each axis".into()));
        }
        all.push(InputAxis { input, axis });
        next = if yes(i, ",")? { Some(name("an input and its axis, such as `x.hidden`").parse_next(i)?) } else { None };
    }
    Ok(What::Inputs(all))
}

/// `chip: head, ffn` or `tok: node, chip`: the names are not known here, so the help says when each way is right.
fn a_list(i: &mut In, levels: &[LevelRef], first: Ident) -> Res<Option<Help>> {
    let mut names = vec![first];
    while yes(i, ",")? {
        names.push(name("an axis").parse_next(i)?);
    }
    if opt(eof).parse_next(i)?.is_none() {
        return Ok(None);
    }
    let left = join(levels.iter().map(|l| &l.name), ",");
    let mut help = Help::from(format!("if {} are axes, write ", join(names.iter().map(code), " and ")));
    for (k, axis) in names.iter().enumerate() {
        help = if k > 0 { help.with(" and ") } else { help }.with(Words::line(&left, axis.as_str()));
    }
    Ok(Some(if levels.len() == 1 { help.with(". If they are levels, write ").with(Words::line(join(&names, ","), left)) } else { help }))
}

/// Help for a line of which `rest` could not be read.
fn guess(rest: &str) -> &'static str {
    match rest {
        r if r.starts_with('×') || r.starts_with('⋅') => "the sign between the parts is `·`, or `*` if that is easier to type",
        r if r.starts_with('·') || r.starts_with('*') => "several parts stand in parentheses, as in `(kv · g)`",
        r if r.starts_with(',') => "parts in parentheses have `·` or `*` between them",
        _ => "",
    }
}

/// What comes after `word` at the beginning of a line. `None` also if a level or axis has this name: `use: hidden`.
fn after<'a>(body: &'a str, word: &str) -> Option<&'a str> {
    let rest = body.strip_prefix(word)?;
    let next = rest.trim_start_matches(blank);
    let own = next.starts_with([':', ',', '→']) || next.starts_with("->") || (next.len() == rest.len() && !rest.is_empty());
    (!own).then_some(next)
}

impl Placement {
    /// All lines with mistakes are reported, at most [`MAX_PROBLEMS`]. [`Placement::bind`] checks whether the axes and levels exist.
    pub fn parse(text: &str) -> Result<Placement, Vec<Problem>> {
        let mut problems: Vec<Problem> = vec![];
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
            if after(body, "use").is_some() {
                problems.push(Problem::error(pos, "a placement does not name its files any more").help(USE));
            } else if after(body, "place").is_some() {
                if head_line.is_some() {
                    problems.push(Problem::error(pos, "there are two `place` lines").help("write a file for each placement"));
                    continue;
                }
                let r = read(text, start, end, head, guess).map_err(|p| problems.push(p)).ok();
                head_line = Some((comments, r));
            } else {
                if head_line.is_none() && !early {
                    early = true;
                    problems.push(Problem::error(pos, "before this there has to be a line `place <function> on <topology>:`"));
                }
                match read(text, start, end, line, guess) {
                    Ok(kind) => lines.push(Line { comments, kind }),
                    Err(p) => problems.push(p),
                }
            }
        }
        if head_line.is_none() && !early && problems.len() < MAX_PROBLEMS {
            problems.push(Problem::error(Pos::NONE, "there is no line `place <function> on <topology>:`"));
        }
        match (head_line, problems.is_empty()) {
            (Some((comments, Some((function, on)))), true) => {
                Ok(Placement { comments, function, on, lines, end: above })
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
    #[test_case("time:tok : 8", "time: tok:8"; "pieces of time")]
    #[test_case("time:tok:8   ahead = 2", "time: tok:8 ahead=2"; "pieces that overlap")]
    #[test_case("time:tok:8 ahead=0", "time: tok:8 ahead=0"; "pieces that are not to overlap")]
    #[test_case("time: tok", "time: tok"; "a level with the name time")]
    #[test_case("k -> node,chip:whole", "k → node,chip: whole"; "whole over some levels")]
    #[test_case("use -> whole", "use → whole"; "a value with the name of a word")]
    #[test_case("place->chip: h", "place → chip: h"; "a word without a space")]
    fn signs_that_can_be_typed(typed: &str, printed: &str) {
        let text = |line| format!("place f on G:\n  {line}\n");
        assert_eq!(Placement::parse(&text(typed)).unwrap().to_string(), text(printed));
    }

    #[test_case("chip: h, ffn" => "if `h` and `ffn` are axes, write `chip: h` and `chip: ffn`. If they are levels, write `h,ffn: chip`"; "one level")]
    #[test_case("node,chip: h, ffn" => "if `h` and `ffn` are axes, write `node,chip: h` and `node,chip: ffn`"; "several levels cannot be one axis")]
    #[test_case("chip: h, w.ffn" => "write a line for each axis"; "an input later")]
    #[test_case("chip: w.ffn, h" => "write a line for each axis"; "an input first")]
    fn a_list_of_names(line: &str) -> String {
        Placement::parse(&format!("place f on G:\n  {line}\n")).unwrap_err()[0].help[0].to_string()
    }
}
