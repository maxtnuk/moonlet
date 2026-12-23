//! Writing a file in canonical form. Text in this form reads and prints back unchanged.

use crate::syntax::{
    AxisSize, Bound, Comments, Dim, DimSize, Elem, Expr, ExprKind, File, Input, ItemKind, Layers, Named, NamedValue, StatementKind, Type,
};
use std::fmt::{self, Display, Formatter};

/// Longer function heads have one input per line.
pub(crate) const LINE: usize = 100;

pub(crate) fn join<T: Display>(all: &[T], by: &str) -> String {
    all.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(by)
}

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
            let together = matches!((last, &i.kind), (None, _) | (Some(ItemKind::Dims(_)), ItemKind::Dims(_)) | (Some(ItemKind::Storage(..)), ItemKind::Storage(..)));
            if !together {
                writeln!(f)?;
            }
            last = Some(&i.kind);
            match &i.kind {
                ItemKind::Dims(d) => i.comments.around(f, "", &format!("dim {}", join(d, ", ")))?,
                ItemKind::Storage(_, text) => i.comments.around(f, "", text)?,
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

/// How strongly an expression holds together: sums, products, everything else.
fn strength(e: &Expr) -> u8 {
    match e.kind {
        ExprKind::Add(..) => 0,
        ExprKind::Mul(..) | ExprKind::Contract { .. } => 1,
        _ => 2,
    }
}

/// `e` as a part of something, in parentheses if it is weaker than `least`.
struct Part<'a>(&'a Expr, u8);

impl Display for Part<'_> {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        if strength(self.0) < self.1 { write!(f, "({})", self.0) } else { write!(f, "{}", self.0) }
    }
}

impl Display for Expr {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        // `*` and `*[…]` are not mixed without parentheses
        let left = |e, same: bool| Part(e, if same { 1 } else { 2 });
        match &self.kind {
            ExprKind::Path(p) => write!(f, "{}", join(p, ".")),
            ExprKind::Contract { left: a, right: b, over } => {
                write!(f, "{} *[{}] {}", left(a, matches!(a.kind, ExprKind::Contract { .. })), join(over, ", "), Part(b, 2))
            }
            ExprKind::Mul(a, b) => write!(f, "{} * {}", left(a, matches!(a.kind, ExprKind::Mul(..))), Part(b, 2)),
            ExprKind::Add(a, b) => write!(f, "{a} + {}", Part(b, 1)),
            ExprKind::Call { function, args, named } => {
                let all: Vec<_> = args.iter().map(|a| a.to_string()).chain(named.iter().map(|n| n.to_string())).collect();
                write!(f, "{function}({})", all.join(", "))
            }
            ExprKind::Unflatten { value, from, to } => write!(f, "unflatten({value}, {from} -> {})", join(to, ", ")),
            ExprKind::Flatten { value, from, to } => write!(f, "flatten({value}, {} -> {to})", join(from, ", ")),
            ExprKind::Convert { value, to } => write!(f, "convert({value}, to={to})"),
            ExprKind::Rename { value, from, to, only } => {
                let same = only.same.iter().map(|d| format!("same {d}({from}, {to})"));
                let all: Vec<_> = same.chain(only.until.iter().map(|b| format!("{to} <= {b}"))).collect();
                write!(f, "rename({value}, {from} -> {to}")?;
                write!(f, "{}{})", if all.is_empty() { "" } else { " where " }, all.join(" and "))
            }
            ExprKind::Entry { value, axis, index } => write!(f, "{}[{axis}={index}]", Part(value, 2)),
            ExprKind::Lookup { table, axis, ids } => {
                write!(f, "{}[", Part(table, 2))?;
                axis.iter().try_for_each(|a| write!(f, "{a}="))?;
                write!(f, "{ids}]")
            }
            ExprKind::Update { table, axis, ids, value } => {
                write!(f, "{}[", Part(table, 2))?;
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
