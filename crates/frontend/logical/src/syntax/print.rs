//! Writing a file in canonical form. Text in this form reads and prints back unchanged.

use crate::syntax::{
    AxisSize, Bound, Comments, Dim, DimSize, Elem, Expr, ExprKind, File, Input, ItemKind, Layers, Named, NamedValue, Reach, StatementKind, Type,
};
use moonlet_utils::text::join;
use std::fmt::{self, Display, Formatter};

/// Longer function heads have one input per line.
pub(crate) const LINE: usize = 100;

/// `name(a, b) end`, on several lines if it is long.
pub(crate) fn head(name: &str, inputs: &[String], end: &str) -> String {
    let one = format!("{name}({}){end}", inputs.join(", "));
    if one.chars().count() <= LINE {
        return one;
    }
    let next = format!(",\n{}", " ".repeat(name.chars().count() + 1));
    format!("{name}({}){end}", inputs.join(&next))
}

fn comment(f: &mut Formatter, indent: &str, text: &str) -> fmt::Result {
    // a comment with several lines can only come from a program
    text.split('\n').try_for_each(|l| writeln!(f, "{indent}#{}", l.trim_end()))
}

impl Comments {
    /// The lines of `text` with the comments around it.
    fn around(&self, f: &mut Formatter, indent: &str, text: &str) -> fmt::Result {
        self.above.iter().try_for_each(|c| comment(f, indent, c))?;
        write!(f, "{indent}{text}")?;
        match &self.after {
            Some(c) => writeln!(f, "  #{}", c.replace('\n', " ").trim_end()),
            None => writeln!(f),
        }
    }
}

impl Display for File {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let mut last: Option<&ItemKind> = None;
        for i in &self.items {
            let together = matches!((last, &i.kind), (None, _) | (Some(ItemKind::Dims(_)), ItemKind::Dims(_)) | (Some(ItemKind::Op(..)), ItemKind::Op(..)) | (Some(ItemKind::Storage(..)), ItemKind::Storage(..)));
            if !together {
                writeln!(f)?;
            }
            last = Some(&i.kind);
            match &i.kind {
                ItemKind::Dims(d) => i.comments.around(f, "", &format!("dim {}", join(d, ", ")))?,
                ItemKind::Storage(_, text) => i.comments.around(f, "", text)?,
                ItemKind::Op(_, def) => i.comments.around(f, "", &format!("op {}", def.ascii()))?,
                ItemKind::Params(p) => {
                    i.comments.around(f, "", &format!("params {}:", p.name))?;
                    let names: Vec<_> = p.fields.iter().map(|x| join(&x.names, ", ")).collect();
                    let width = names.iter().map(|n| n.chars().count()).max().unwrap_or(0);
                    for (field, names) in p.fields.iter().zip(names) {
                        field.comments.around(f, "  ", &format!("{names:width$} : {}", field.ty))?;
                    }
                }
                ItemKind::Function(g) => {
                    let returns = if g.returns.is_empty() { ":".to_string() } else { format!(" -> {}:", join(&g.returns, ", ")) };
                    let inputs: Vec<_> = g.inputs.iter().map(|x| x.to_string()).collect();
                    i.comments.around(f, "", &head(g.name.as_str(), &inputs, &returns))?;
                    g.body.iter().try_for_each(|s| s.comments.around(f, "  ", &s.kind.to_string()))?;
                }
            }
        }
        if !self.end.is_empty() && last.is_some() {
            writeln!(f)?;
        }
        self.end.iter().try_for_each(|c| comment(f, "", c))
    }
}

impl Display for Dim {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match &self.size {
            DimSize::Known(n) => write!(f, "{}:{n}", self.axis),
            DimSize::UpTo(n) => write!(f, "{}:..{n}", self.axis),
            DimSize::Symbolic(s) => write!(f, "{} : {s}", self.axis),
        }
    }
}

impl Display for Input {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match &self.ty {
            Some(t) => write!(f, "{} : {t}", self.name),
            None => write!(f, "{}", self.name),
        }
    }
}

impl Display for AxisSize {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.axis)?;
        self.size.iter().try_for_each(|n| write!(f, ":{n}"))
    }
}

/// `, stride=2, before=1`: only what is not the usual number.
impl Display for Reach {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        Reach::WORDS.iter().zip(self.numbers()).filter(|((_, usual), n)| n != usual).try_for_each(|((word, _), n)| write!(f, ", {word}={n}"))
    }
}

impl Display for Layers {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.axis)?;
        self.range.iter().try_for_each(|(a, b)| write!(f, "[{a}..{b}]"))
    }
}

impl Display for Elem {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.dtype)?;
        self.along.iter().try_for_each(|a| write!(f, "({a})"))
    }
}

impl Display for Type {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Type::Shape(_, axes, elem) => {
                write!(f, "{{{}}}", join(axes, ", "))?;
                elem.iter().try_for_each(|e| write!(f, " {e}"))
            }
            Type::Params { name, axes, elem, over } => {
                write!(f, "{name}")?;
                if !axes.is_empty() {
                    let each: Vec<_> = axes.iter().map(|(a, b)| format!("{a}={b}")).collect();
                    write!(f, "({})", each.join(", "))?;
                }
                elem.iter().try_for_each(|e| write!(f, " {e}"))?;
                over.iter().try_for_each(|l| write!(f, " over {l}"))
            }
        }
    }
}

impl Display for StatementKind {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            StatementKind::Let { names, ty, value } => {
                write!(f, "{}", join(names, ", "))?;
                ty.iter().try_for_each(|t| write!(f, " : {t}"))?;
                write!(f, " = {value}")
            }
            StatementKind::Return { values, .. } => write!(f, "return {}", join(values, ", ")),
            StatementKind::Stack { name, function, axis, first, args } => {
                write!(f, "{name} = {function}(shift({name}, {axis}, +1, fill={first})")?;
                args.iter().try_for_each(|a| write!(f, ", {a}"))?;
                write!(f, ")")
            }
        }
    }
}

impl Display for Named {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}=", self.name)?;
        match &self.value {
            NamedValue::Axis(axis) => write!(f, "{axis}"),
            NamedValue::NewAxis { axis, size } => write!(f, "{axis}:{size}"),
            NamedValue::Decimal(n) => write!(f, "{n}"),
        }
    }
}

impl Display for Bound {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Bound::Axis(a) => write!(f, "{a}"),
            Bound::Entry { value, axis } => write!(f, "{value}[{axis}]"),
        }
    }
}

impl Expr {
    /// How strongly it holds together: sums, products, everything else.
    fn strength(&self) -> u8 {
        match self.kind {
            ExprKind::Add(..) | ExprKind::Sub(..) => 0,
            ExprKind::Mul(..) | ExprKind::Div(..) | ExprKind::Contract { .. } => 1,
            _ => 2,
        }
    }

    /// As a part of something, in parentheses if it is weaker than `least`.
    fn within(&self, least: u8) -> impl Display {
        fmt::from_fn(move |f| if self.strength() < least { write!(f, "({self})") } else { write!(f, "{self}") })
    }
}

impl Display for Expr {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        // `*` and `*[…]` are not mixed without parentheses
        let left = |same: bool| if same { 1 } else { 2 };
        match &self.kind {
            ExprKind::Path(p) => write!(f, "{}", join(p, ".")),
            ExprKind::Contract { left: a, right: b, over } => {
                write!(f, "{} *[{}] {}", a.within(left(matches!(a.kind, ExprKind::Contract { .. }))), join(over, ", "), b.within(2))
            }
            ExprKind::Mul(a, b) => write!(f, "{} * {}", a.within(left(matches!(a.kind, ExprKind::Mul(..) | ExprKind::Div(..)))), b.within(2)),
            ExprKind::Div(a, b) => write!(f, "{} / {}", a.within(left(matches!(a.kind, ExprKind::Mul(..) | ExprKind::Div(..)))), b.within(2)),
            ExprKind::Sub(a, b) => write!(f, "{a} - {}", b.within(1)),
            ExprKind::Number(n) => write!(f, "{n}"),
            ExprKind::Add(a, b) => write!(f, "{a} + {}", b.within(1)),
            ExprKind::Call { function, args, named } => {
                let all: Vec<_> = args.iter().map(|a| a.to_string()).chain(named.iter().map(|n| n.to_string())).collect();
                write!(f, "{function}({})", all.join(", "))
            }
            ExprKind::Unflatten { value, from, to } => write!(f, "unflatten({value}, {from} -> {})", join(to, ", ")),
            ExprKind::Flatten { value, from, to } => write!(f, "flatten({value}, {} -> {to})", join(from, ", ")),
            ExprKind::Cut { value, from, to } => write!(f, "cut({value}, {from} -> {})", join(to, ", ")),
            ExprKind::Window { value, from, to, by, reach } => write!(f, "window({value}, {from} -> {to}, {by}{reach})"),
            ExprKind::Join { values, from, to } => write!(f, "join({}, {} -> {to})", join(values, ", "), join(from, ", ")),
            ExprKind::Convert { value, to } => write!(f, "convert({value}, to={to})"),
            ExprKind::Rename { value, from, to, only } => {
                let same = only.same.iter().map(|d| format!("same {d}({from}, {to})"));
                let all: Vec<_> = same.chain(only.until.iter().map(|b| format!("{to} <= {b}"))).collect();
                write!(f, "rename({value}, {from} -> {to}")?;
                write!(f, "{}{})", if all.is_empty() { "" } else { " where " }, all.join(" and "))
            }
            ExprKind::Entry { value, axis, index } => write!(f, "{}[{axis}={index}]", value.within(2)),
            ExprKind::Lookup { table, axis, ids } => {
                write!(f, "{}[", table.within(2))?;
                axis.iter().try_for_each(|a| write!(f, "{a}="))?;
                write!(f, "{ids}]")
            }
            ExprKind::Update { table, axis, ids, value } => {
                write!(f, "{}[", table.within(2))?;
                axis.iter().try_for_each(|a| write!(f, "{a}="))?;
                write!(f, "{ids} <- {value}]")
            }
            ExprKind::Repeat { function, layers, carried, rest, named } => {
                let after: Vec<_> = rest.iter().map(|a| a.to_string()).chain(named.iter().map(|n| n.to_string())).collect();
                // the first value alone needs no `;`
                let by = if after.is_empty() { "" } else if carried.len() == 1 { ", " } else { " ; " };
                let end = if after.is_empty() && carried.len() > 1 { " ;" } else { "" };
                write!(f, "repeat {function} over {layers} ({}{by}{}{end})", join(carried, ", "), after.join(", "))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::{Ident, Item, Pos};
    use test_case::test_case;

    #[test]
    fn a_head_that_is_too_long() {
        // f( and ):
        let long = "x".repeat(LINE - 8);
        assert_eq!(head("f", &["é".into(), long.clone()], "):"), format!("f(é, {long})):"));
        assert_eq!(head("fé", &["é".into(), long.clone()], "):"), format!("fé(é,\n   {long})):"));
    }

    fn comments(above: &[&str], after: Option<&str>) -> Comments {
        Comments { above: above.iter().map(|s| s.to_string()).collect(), after: after.map(|s| s.to_string()) }
    }

    fn dims(axis: &str, comments: Comments) -> Item {
        Item { comments, kind: ItemKind::Dims(vec![Dim { axis: Ident::new(axis).unwrap(), size: DimSize::Known(2) }]) }
    }

    /// A program can make comments that no text has.
    #[test]
    fn comments_with_several_lines() {
        let items = vec![dims("a", comments(&[" one \n two"], Some(" three\nfour ")))];
        assert_eq!(File { items, end: vec![] }.to_string(), "# one\n# two\ndim a:2  # three four\n");
    }

    #[test]
    fn empty_lines_between_items() {
        let storage = |s: &str| Item { comments: Comments::default(), kind: ItemKind::Storage(Pos::NONE, s.into()) };
        let items = vec![dims("a", Comments::default()), dims("b", Comments::default()), storage("s"), storage("r"), dims("c", Comments::default())];
        assert_eq!(File { items, end: vec!["end".into()] }.to_string(), "dim a:2\ndim b:2\n\ns\nr\n\ndim c:2\n\n#end\n");
        assert_eq!(File { items: vec![], end: vec!["end".into()] }.to_string(), "#end\n");
    }

    /// Only the parentheses stay without which it would be read in another way, or not at all.
    #[test_case("a + (b + c)" => "a + (b + c)"; "a sum on the right")]
    #[test_case("a *[h] (b *[f] c)" => "a *[h] (b *[f] c)"; "a sum of products on the right")]
    #[test_case("(a * b)[h=1]" => "(a * b)[h=1]"; "an entry of a product")]
    #[test_case("(a + b)[h=c]" => "(a + b)[h=c]"; "a lookup in a sum")]
    fn expressions(text: &str) -> String {
        let printed = File::parse(&format!("f(x):\n  return {text}\n")).unwrap().to_string();
        printed.trim_start_matches("f(x):\n  return ").trim_end().to_string()
    }
}
