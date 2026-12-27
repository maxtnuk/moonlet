//! What to write in place of a line that cannot be read (F1).
//!
//! The parser says where it stopped. Here that place is changed as somebody means it who wrote another arrow or space, or left out what can
//! only be one thing, and the line is read again: `add a[t],b[t] -> y : {t:8} f32` → `add a[t], b[t] → y : {t:8} f32`. A line is recommended
//! only if all of it can be read then. For every other line there is an example of its instruction, because a guess could mean something else.

use super::near::nearest;
use super::parse::{placed, read, Broken};
use crate::ops::{AttrKind, Instructions, OpDef, Syntax, FROM_OUTSIDE};
use crate::types::Name;
use std::sync::Arc;

pub(crate) struct Mender<'a> {
    pub(crate) known: &'a Instructions,
    /// The definitions of the `op` lines of the file.
    pub(crate) ops: &'a [Arc<OpDef>],
    /// The lines of the file, in which the binary of an instruction is looked up.
    pub(crate) lines: &'a [&'a str],
}

impl Mender<'_> {
    /// `line` has no indentation that belongs to it.
    pub(crate) fn instruction(&self, line: &str) -> Option<String> {
        mended(line, |l| read(l, placed(self.known, self.ops)).map(|_| ()), |l, e| self.missing(l, e))
    }

    fn syntax(&self, line: &str) -> Option<Syntax> {
        let word = word_at(line.split_once(": ")?.1.trim_start());
        let of_file = || self.ops.iter().find(|d| d.name() == word).map(|d| d.syntax.clone());
        self.known.find(word).map(|d| d.syntax().clone()).or_else(of_file)
    }

    /// Changes at the place of `e` that are more than spaces and arrows.
    fn missing(&self, line: &str, e: &Broken) -> Vec<String> {
        let (before, rest) = line.split_at(line.len() - e.left);
        let mut all = vec![];
        let Some(want) = e.want else {
            all.extend(self.name(before, rest));
            return all;
        };
        match want {
            "]" | "}" | ")" => all.extend([format!("{before}{want}{rest}"), format!("{before},{rest}")]),
            FROM_OUTSIDE if rest.starts_with(" → ") => all.push(format!("{before}{want}{rest}")),
            "op=" => all.push(format!("{before} op=sum{rest}")),
            ":" => all.extend(self.binary(before, rest)),
            _ => {}
        }
        // `order=[0, 1]`
        if want == "]" && let Some(more) = rest.strip_prefix(',') {
            all.push(format!("{before} {}", more.trim_start()));
        }
        if let Some(s) = self.syntax(line) && want.ends_with('=') {
            all.extend(field(&s, before, rest, want));
        }
        all
    }

    /// `allreduce` → `all_reduce`. A name of few letters is too near to others: `sin` and `min`.
    fn name(&self, before: &str, rest: &str) -> Option<String> {
        let word = word_at(rest);
        let names = || self.known.names().into_iter().chain(self.ops.iter().map(|d| d.name()));
        if !before.ends_with(": ") || word.is_empty() || names().any(|n| n == word) {
            return None;
        }
        let plain = |s: &str| s.to_lowercase().replace('_', "");
        let same = names().find(|n| plain(n) == plain(word));
        let right = same.or_else(|| nearest(word, names().filter(|n| n.len() >= 5), 1))?;
        Some(format!("{before}{right}{}", &rest[word.len()..]))
    }

    /// `after(m1)` → `after(chip:m1)`, if only one line has this name.
    fn binary(&self, before: &str, rest: &str) -> Option<String> {
        let start = before.rfind(['(', ' ']).filter(|_| before.contains("  after("))? + 1;
        // the parser stops within `m1@0`
        let id = before[start..].to_string() + &rest[..rest.find([',', ')'])?];
        let mut of = self.lines.iter().filter_map(|l| l.trim_start().split_once(": ")?.0.split_once(':')).filter(|(_, x)| *x == id).map(|(b, _)| b);
        let (one, more) = (of.next()?, of.next());
        more.is_none().then(|| format!("{}{one}:{}{rest}", &before[..start], &before[start..]))
    }

    /// `chip:e1: silu x[tok, hidden] → …`, with the name that the line has.
    pub(crate) fn example(&self, line: &str) -> String {
        let name = line.split_once(": ").map(|x| x.0).filter(|n| n.split(':').count() == 2 && n.split([':', '.', '@']).all(|w| Name::new(w).is_some()));
        match self.syntax(line) {
            Some(s) => format!("a line of `{}` looks like this: `{}`", s.name(), example_of(&s, name.unwrap_or("chip:e1"))),
            None => format!("an instruction looks like this: `{}`", example_of(&Syntax::values("add", 2), "chip:e1")),
        }
    }
}

/// How many places of a line are mended. More than that are not one mistake.
const PLACES: usize = 40;

/// `line` with the changes after which `reads` reads it.
pub(crate) fn mended(line: &str, reads: impl Fn(&str) -> Result<(), Broken>, missing: impl Fn(&str, &Broken) -> Vec<String>) -> Option<String> {
    // no name and no number has these
    let mut now = line.replace("->", "→").replace("<-", "←").replace("<=", "≤");
    let Err(mut e) = reads(&now) else { return Some(now) };
    for _ in 0..PLACES {
        let mut best: Option<(String, Broken)> = None;
        for next in spaces(&now, &e).into_iter().chain(missing(&now, &e)) {
            match reads(&next) {
                Ok(()) => return Some(next),
                Err(f) if f.left < best.as_ref().map_or(e.left, |b| b.1.left) => best = Some((next, f)),
                Err(_) => {}
            }
        }
        (now, e) = best?;
    }
    None
}

/// Other spaces at the place of `e`.
fn spaces(line: &str, e: &Broken) -> Vec<String> {
    let (before, rest) = line.split_at(line.len() - e.left);
    let mut all = vec![];
    if let Some(want) = e.want && let Some(more) = without(rest, want) {
        let space = if want.len() > 1 && want.ends_with('=') { " " } else { "" };
        all.push(format!("{before}{space}{want}{more}"));
    }
    let bare = rest.trim_start();
    // `x[t h]` is not `x[th]`
    let joins = before.ends_with(Name::allows) && bare.starts_with(Name::allows);
    if bare.len() < rest.len() && !joins {
        all.push(format!("{before}{bare}"));
    }
    if let Some(more) = rest.trim_start().strip_prefix(',') {
        all.push(format!("{before}, {}", more.trim_start()));
    }
    if let Some(more) = bare.strip_prefix("after").and_then(|l| l.trim_start().strip_prefix('(')) {
        all.push(format!("{}  after({more}", before.trim_end()));
    }
    if !rest.is_empty() && bare.len() == rest.len() {
        all.push(format!("{before} {rest}"));
    }
    all
}

/// What follows `want` in `text`, whatever the spaces in and around it are.
fn without<'a>(text: &'a str, want: &str) -> Option<&'a str> {
    let mut rest = text;
    for c in want.chars().filter(|c| *c != ' ') {
        rest = rest.trim_start().strip_prefix(c)?;
    }
    Some(if want.ends_with(' ') || want.ends_with('=') { rest.trim_start() } else { rest })
}

/// The field `want` stands later in the line, or it is there under a name that `s` does not have.
fn field(s: &Syntax, before: &str, rest: &str, want: &str) -> Option<String> {
    let end = rest.find(" → ")?;
    let (fields, result) = rest.split_at(end);
    // a value can have spaces, as in `order=[0 1]`
    let mut parts: Vec<String> = vec![];
    for w in fields.strip_prefix(' ')?.split(' ') {
        match parts.last_mut() {
            Some(p) if !w.contains('=') => *p = format!("{p} {w}"),
            _ => parts.push(w.to_string()),
        }
    }
    match parts.iter().position(|p| p.starts_with(want)) {
        Some(k) => {
            let p = parts.remove(k);
            parts.insert(0, p);
        }
        None => {
            let (key, value) = parts[0].split_once('=')?;
            if s.attrs.iter().any(|a| a.key == key) {
                return None;
            }
            parts[0] = format!("{want}{value}");
        }
    }
    Some(format!("{before} {}{result}", parts.join(" ")))
}

fn word_at(text: &str) -> &str {
    &text[..text.find(|c| !Name::allows(c)).unwrap_or(text.len())]
}

fn example_of(s: &Syntax, name: &str) -> String {
    let value = |k: usize| ["x", "y", "w"].get(k).map_or(format!("x{k}"), |v| v.to_string());
    let operands: Vec<_> = (0..s.operands).map(|k| if s.bare { value(k) } else { format!("{}[tok, hidden]", value(k)) }).collect();
    let fields: String = s.attrs.iter().map(|a| format!("{}{}", if value_of(a.kind).is_empty() { "" } else { a.text }, if a.key == "from" && a.kind == AttrKind::Axis { "tok" } else { value_of(a.kind) })).collect();
    let results: Vec<_> = (0..s.results).map(|k| format!("z{} : {{tok:8, hidden:16}} f32 ^", if k == 0 { String::new() } else { k.to_string() })).collect();
    let after = if s.attrs.iter().any(|a| a.kind == AttrKind::File) { "" } else { "  after(chip:ld1, chip:ld2)" };
    format!("{name}: {}{}{}{fields} → {}{after}", s.name(), s.gap(), operands.join(", "), results.join(", "))
}

/// An example of the value, for a field that is missing.
fn value_of(kind: AttrKind) -> &'static str {
    match kind {
        AttrKind::Axis => "hidden",
        AttrKind::Axes => "hidden",
        AttrKind::NewAxis => "k:4",
        AttrKind::Number => "0",
        AttrKind::Decimal => "1e-5",
        AttrKind::Resize => "16→18",
        AttrKind::Renaming => "tok→t",
        AttrKind::Unflatten => "hidden→head:4,hd:4",
        AttrKind::Flatten => "head,hd→hidden",
        AttrKind::Cut => "hidden→part:4",
        AttrKind::Join => "a,b→hidden",
        AttrKind::Level | AttrKind::LevelOrStage => "chip",
        AttrKind::Order | AttrKind::ReduceOrder => "[0 1]",
        AttrKind::ReduceOp => "sum",
        AttrKind::File => FROM_OUTSIDE,
        // most lines have none
        AttrKind::Coords | AttrKind::Carry => "",
        AttrKind::Hops => " group=node from=0 to=1",
        AttrKind::Program => "prep",
        AttrKind::Rounds => "i:4",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use test_case::test_case;

    const LINES: [&str; 5] = ["  chip:e2@0: silu x[t] → v : {t:8} f32 ^", "  chip:ld1: load x ← ext → x : {t:8} f32 ^", "  chip:m1: silu x[t] → y : {t:8} f32 ^", "  chip:s1@0: silu x[t] → z : {t:8} f32 ^", "  ib:s1@0: silu x[t] → u : {t:8} f32 ^"];

    fn with<T>(run: impl Fn(&Mender) -> T) -> T {
        let own = Arc::new("largest x{*, over} → {*} whole over".parse::<OpDef>().unwrap());
        run(&Mender { known: &ops::known(), ops: &[own], lines: &LINES })
    }

    /// The part of the line that is not the same everywhere.
    #[test_case("chip:e1: allreduce y.p group=chip op=sum order=[0 1] → y : {t:8} f32" => "chip:e1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:8} f32"; "a name without its line")]
    #[test_case("chip:e1: matmull x[t], w[t] contract=t → y : {} f32" => "chip:e1: matmul x[t], w[t] contract=t → y : {} f32"; "one letter too many")]
    #[test_case("chip:e1: larges x[t] over=t → y : {} f32" => "chip:e1: largest x[t] over=t → y : {} f32"; "an instruction of the file")]
    #[test_case("chip:e1: gelu x[t] → y : {t:8} f32" => ""; "another instruction, with a name like silu")]
    #[test_case("chip:e1: cox x[t] → y : {t:8} f32" => ""; "a short name")]
    #[test_case("nvswitch:e1: all_to_all x group=chip to=h dim=t order=[0 1] → y : {t:8, h:2} f32" => ""; "to is not from")]
    #[test_case("chip:e1: softmax x[t] dim=t → y : {t:8} f32" => "chip:e1: softmax x[t] over=t → y : {t:8} f32"; "the only field has another name")]
    #[test_case("chip:e1: rmsnorm x[t] dim=t → y : {t:8} f32" => ""; "a field of two")]
    #[test_case("chip:e1: rmsnorm x[t] eps=1e-5 dim=t → y : {t:8} f32" => ""; "two mistakes in the fields")]
    #[test_case("chip:e1: rmsnorm x[t] eps=1e-5 over=t → y : {t:8} f32" => "chip:e1: rmsnorm x[t] over=t eps=1e-5 → y : {t:8} f32"; "fields in another order")]
    #[test_case("ib:e1: all_gather a order=[0, 1] group=chip axis=t → y : {t:8} f32" => "ib:e1: all_gather a group=chip axis=t order=[0 1] → y : {t:8} f32"; "a field with spaces is moved")]
    #[test_case("ib:e1: all_reduce a group=chip order=[0 1] → y : {t:8} f32" => "ib:e1: all_reduce a group=chip op=sum order=[0 1] → y : {t:8} f32"; "there is only one op")]
    #[test_case("ib:e1: all_reduce a group=chip op=sum → y : {t:8} f32" => ""; "the order is for the writer to say")]
    #[test_case("chip:e1: silu x[t h] → y : {t:8 h:4} f32" => "chip:e1: silu x[t, h] → y : {t:8, h:4} f32"; "without commas")]
    #[test_case("chip:e1: silu x[t 1] → y : {t:8} f32" => "chip:e1: silu x[t, 1] → y : {t:8} f32"; "a number is a name too")]
    #[test_case("chip:e1: silu x[t → y : {t:8 f32" => "chip:e1: silu x[t] → y : {t:8} f32"; "without brackets")]
    #[test_case("chip:e1: silu x[t] → y : {t:8} f32  after(m1)" => "chip:e1: silu x[t] → y : {t:8} f32  after(chip:m1)"; "no binary")]
    #[test_case("chip:e1: silu x[t] → y : {t:8} f32  after(m1, e2@0)" => "chip:e1: silu x[t] → y : {t:8} f32  after(chip:m1, chip:e2@0)"; "no binary, and a layer")]
    #[test_case("chip:e1: silu x[t] → y : {t:8} f32  after(s1@0)" => ""; "two lines have the name")]
    #[test_case("chip:e1: silu x[t] → y : {t:8} f32  after(m9)" => ""; "no line has the name")]
    #[test_case("chip:ld1: load x → x : {t:8} f32" => "chip:ld1: load x ← ext → x : {t:8} f32"; "a load that does not say from where")]
    #[test_case("chip:e1: silu(x) -> y" => ""; "a call")]
    #[test_case("" => ""; "nothing")]
    fn written(line: &str) -> String {
        with(|m| m.instruction(line).unwrap_or_default())
    }

    #[test]
    fn every_example_can_be_read() {
        with(|m| {
            for name in m.known.names().into_iter().chain(["largest"]) {
                let help = m.example(&format!("nvswitch:x1@0: {name} ?"));
                let line = help.strip_prefix(&format!("a line of `{name}` looks like this: `")).unwrap().strip_suffix('`').unwrap();
                assert!(line.starts_with(&format!("nvswitch:x1@0: {name} ")), "{line}");
                assert!(read(line, placed(m.known, m.ops)).is_ok(), "{line}");
            }
        });
    }

    #[test_case("e1: what x"; "an instruction that nobody knows")]
    #[test_case("what is this"; "no colon")]
    #[test_case(""; "nothing at all")]
    fn a_line_of_no_instruction(line: &str) {
        assert_eq!(with(|m| m.example(line)), "an instruction looks like this: `chip:e1: add x[tok, hidden], y[tok, hidden] → z : {tok:8, hidden:16} f32 ^  after(chip:ld1, chip:ld2)`");
    }
}
