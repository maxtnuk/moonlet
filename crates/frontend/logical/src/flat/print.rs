use super::{Compute, Flat, FlatFunction, Step, Until, Value};
use crate::syntax::head;
use moonlet::Attr;
use std::fmt::{self, Display, Formatter};

/// The text form, in the older symbols (`·[a]`, `⊙`, `→`). [`crate::File::parse`] reads it as well.
impl Display for Flat {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.symbolic.iter().try_for_each(|(a, s)| writeln!(f, "dim {a} : {s}"))?;
        self.bounds.iter().try_for_each(|(a, n)| writeln!(f, "dim {a}:..{n}"))?;
        let named = self.named_only();
        named.iter().try_for_each(|(a, n)| writeln!(f, "dim {a}:{n}"))?;
        let definitions = self.definitions();
        let dims = !self.symbolic.is_empty() || !self.bounds.is_empty() || !named.is_empty();
        if dims && !definitions.is_empty() {
            writeln!(f)?;
        }
        definitions.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
        for (n, g) in self.functions.iter().enumerate() {
            if n > 0 || dims || !definitions.is_empty() {
                writeln!(f)?;
            }
            write!(f, "{g}")?;
        }
        Ok(())
    }
}

impl Display for FlatFunction {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let inputs: Vec<_> = self.inputs.iter().map(|i| i.value.to_string()).collect();
        writeln!(f, "{}", head(&self.name, &inputs, ":"))?;
        self.steps.iter().try_for_each(|s| writeln!(f, "  {s}"))?;
        writeln!(f, "  return {}", self.returns.join(", "))
    }
}

/// `x : {tok:8, hidden:4} bf16`
impl Display for Value {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{} : {{{}}} {}", self.name, sizes(&self.axes), self.elem)
    }
}

/// `head:4, hd`
fn sizes(axes: &[(String, Option<usize>)]) -> String {
    axes.iter().map(|(a, n)| n.map_or(a.clone(), |n| format!("{a}:{n}"))).collect::<Vec<_>>().join(", ")
}

impl Display for Step {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let names: Vec<_> = self.outputs.iter().map(|v| v.name.as_str()).collect();
        write!(f, "{} = ", names.join(", "))?;
        match &self.compute {
            Compute::Contract { left, right, over } => write!(f, "{left} ·[{}] {right}", over.join(", "))?,
            Compute::Mul(a, b) => write!(f, "{a} ⊙ {b}")?,
            Compute::Add(a, b) => write!(f, "{a} + {b}")?,
            Compute::Outer(a, b) => write!(f, "outer({a}, {b})")?,
            Compute::Position { axis } => write!(f, "position({axis})")?,
            // the first ones have a symbol of their own, all others are written as a call
            Compute::Op { def, inputs, attrs } => match (&inputs[..], &attrs[..], def.attributes().next()) {
                ([a, b], [], _) if def.name() == "sub" => write!(f, "{a} - {b}")?,
                ([a, b], [], _) if def.name() == "div" => write!(f, "{a} / {b}")?,
                ([x], [], _) if def.name() == "reciprocal" => write!(f, "1 / {x}")?,
                ([x], [Attr::Decimal(by)], _) if def.name() == "scale" => write!(f, "{x} ⊙ {by}")?,
                ([x], [Attr::Decimal(by)], _) if def.name() == "offset" => write!(f, "{x} + {by}")?,
                ([x], [Attr::Axis(a)], _) if def.name() == "rotate_half" => write!(f, "{x}⟨π {a}⟩")?,
                ([x], [Attr::Axis(a)], Some(("over", _))) => write!(f, "{} over {a} ({x})", def.name())?,
                _ => {
                    write!(f, "{}({}", def.name(), inputs.join(", "))?;
                    def.attributes().zip(attrs).try_for_each(|((k, _), a)| write!(f, ", {k}={a}"))?;
                    write!(f, ")")?;
                }
            },
            Compute::Convert { input, to } => write!(f, "convert({input}, to={to})")?,
            Compute::Rename { input, from, to, until, same } => {
                let until = until.as_ref().map(|u| match u {
                    Until::Axis(a) => a.clone(),
                    Until::Entry { value, axis } => format!("{value}[{axis}]"),
                });
                write!(f, "rename {input} {{{from} → {to}")?;
                match (same, until) {
                    (None, None) => {}
                    (None, Some(u)) => write!(f, ":{from} ≤ {u}")?,
                    (Some(s), None) => write!(f, ":{from} | same {s}({from}, {to})")?,
                    (Some(s), Some(u)) => write!(f, ":{from} | same {s}({from}, {to}) ∧ {to} ≤ {u}")?,
                }
                write!(f, "}}")?;
            }
            Compute::Unflatten { input, from, to } => write!(f, "unflatten {input} {{{from} → {}}}", sizes(to))?,
            Compute::Cut { input, from, to } => write!(f, "cut {input} {{{from} → {}}}", sizes(to))?,
            Compute::Window { input, from, to, by: (by, n), reach } => write!(f, "window {input} {{{from} → {to}, {by}:{n}{reach}}}")?,
            Compute::Join { inputs, from, to } => write!(f, "join {} {{{} → {to}}}", inputs.join(", "), from.join(", "))?,
            Compute::Flatten { input, from, to } => write!(f, "flatten {input} {{{} → {to}}}", from.join(", "))?,
            Compute::Entry { input, axis, index } => write!(f, "{input}[{axis}={index}]")?,
            Compute::Lookup { table, axis, ids } => write!(f, "{table}[{axis} = {ids}]")?,
            Compute::Update { table, axis, ids, value } => write!(f, "{table}[{axis} = {ids} ← {value}]")?,
            Compute::Repeat { function, axis, first, args } => {
                write!(f, "{function}(shift({}, {axis}, +1, fill={first})", names.join(", "))?;
                args.iter().try_for_each(|a| write!(f, ", {a}"))?;
                write!(f, ")")?;
            }
            Compute::Loop { function, axis, first, args } => {
                // without a `;` only the first value goes from layer to layer
                let args = if !args.is_empty() { format!(" ; {}", args.join(", ")) } else if first.len() > 1 { " ;".to_string() } else { String::new() };
                write!(f, "repeat {function} over {axis} ({}{args})", first.join(", "))?;
            }
        }
        let layers: Vec<_> = self.layers.iter().map(|(a, n)| format!("{a}={n}")).collect();
        if layers.is_empty() { Ok(()) } else { write!(f, "  # {}", layers.join(" ")) }
    }
}
