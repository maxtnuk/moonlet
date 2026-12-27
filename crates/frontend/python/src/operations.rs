//! The operations that a program can call, and the words of the language.

use crate::problems::Problem;
use moonlet::ops::{AttrKind, Instruction};
use moonlet::{Attr, Axis, Name, OpDef, Size, Type};
use moonlet_logical::syntax::{ItemKind, MAX_NAME, RESERVED};
use moonlet_logical::{Decimal, File, ops};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::Arc;

type Argument = Option<&'static str>;
/// See `operations`.
type Operation = (&'static str, Argument, Argument, usize, Argument);

#[pyclass(frozen, get_all, module = "moonlet._native")]
pub(crate) struct Definition {
    /// The `op` line, as the text of a program has it.
    line: String,
    operands: Vec<String>,
    /// What a call says by name: `axis`, `new axis`, `number` or `decimal`, in the order of the line, and the operands that
    /// must have the axis.
    arguments: Vec<(String, &'static str, Vec<usize>)>,
}

/// The operations that a program can call by name: the name, the argument for the axis to work along, the one for
/// the axis that replaces it, the number of results, and the argument that is a number.
#[pyfunction]
pub(crate) fn operations() -> Vec<Operation> {
    let line = |l: &str| OpDef::read_ascii(l, &moonlet::ops::known()).expect("a definition");
    let all = ops::standard().values().map(|d| (**d).clone()).chain(ops::LINES.map(line));
    let one = |d: OpDef| {
        let key = |kind| d.attributes().find(|a| a.1 == kind).map(|a| ops::written(d.name(), a.0));
        (d.name(), key(AttrKind::Axis), key(AttrKind::NewAxis), d.results(), key(AttrKind::Decimal))
    };
    all.map(one).collect()
}

/// The `op` line of an operation, or `None` if every program can call it without one.
#[pyfunction]
pub(crate) fn op_line(name: &str) -> Option<String> {
    ops::line(name).map(|l| format!("op {l}"))
}

/// Whether the name is that of a function of other libraries, and no misspelling of an operation.
#[pyfunction]
pub(crate) fn is_another(name: &str) -> bool {
    ops::is_another(name)
}

/// What to write for functions of other libraries, in terms of the operations of a model and `x`: name, formula, and for which function of this
/// name it holds.
#[pyfunction]
pub(crate) fn formulas() -> Vec<(&'static str, &'static str, Option<&'static str>)> {
    ops::FORMULAS.iter().map(|f| (f.name, f.is, f.only)).collect()
}

/// Reads an `op` line. `None` if it cannot be read; and all mistakes.
#[pyfunction]
pub(crate) fn definition(line: &str) -> (Option<Definition>, Vec<Problem>) {
    let file = match File::parse(line) {
        Ok(file) => file,
        Err(errors) => return (None, Problem::all(errors, line)),
    };
    let found = file.items.iter().find_map(|i| if let ItemKind::Op(_, op) = &i.kind { op.definition() } else { None });
    let kind = |k| match k {
        AttrKind::NewAxis => "new axis",
        AttrKind::Number => "number",
        AttrKind::Decimal => "decimal",
        _ => "axis",
    };
    let read = |d: &OpDef| {
        let having = |key: &str| (0..d.operands().count()).filter(|n| d.has_axis(*n, key)).collect();
        Definition {
            line: format!("op {}", d.ascii()),
            operands: d.operands().map(|n| n.to_string()).collect(),
            arguments: d.attributes().map(|(key, k)| (key.to_string(), kind(k), having(key))).collect(),
        }
    };
    (found.map(read), vec![])
}

/// The axes of each result of the operation that this `op` line defines, or what is wrong. It gets the axes of each operand
/// and the axes that the call names, each with its size if that is known.
#[pyfunction]
pub(crate) fn results(line: &str, operands: Vec<Vec<(String, Option<usize>)>>, named: Vec<(String, Option<usize>)>) -> PyResult<(Vec<Vec<String>>, Option<String>)> {
    let wrong = |e: &dyn std::fmt::Display| PyRuntimeError::new_err(format!("this is a mistake in moonlet, not in the model: {e}"));
    let name = |n: &str| Name::new(n).ok_or_else(|| wrong(&n));
    let def = OpDef::read_ascii(line.trim_start_matches("op "), &moonlet::ops::known()).map_err(|e| wrong(&e))?;
    let mut types = vec![];
    for o in operands {
        let axis = |(n, size): (String, Option<usize>)| Ok(Axis { name: name(&n)?, size: size.map_or(Size::Unknown, Size::Exact), split: vec![] });
        let axes = o.into_iter().map(axis).collect::<PyResult<_>>()?;
        // the element types are for the check of the whole text
        types.push(Type { axes, elem: moonlet_logical::usual(), placement: moonlet::Placement::Full(vec![]), owner: vec![], memory: None });
    }
    let mut named = named.into_iter();
    let mut attrs = vec![];
    for (key, kind) in def.attributes() {
        attrs.push(match kind {
            // no rule of a definition asks for a number
            AttrKind::Number => Attr::Number(1),
            AttrKind::Decimal => Attr::Decimal(Decimal::new(1.0).expect("a number above 0")),
            _ => {
                let (n, size) = named.next().ok_or_else(|| wrong(&key))?;
                match (kind, size) {
                    (AttrKind::NewAxis, Some(size)) => Attr::NewAxis { name: name(&n)?, size },
                    (AttrKind::Axes, _) => Attr::Axes(vec![name(&n)?]),
                    _ => Attr::Axis(name(&n)?),
                }
            }
        });
    }
    Ok(match ops::results(&Arc::new(def), &types, attrs) {
        Ok(all) => (all.iter().map(|s| s.axes.iter().map(|a| a.name.to_string()).collect()).collect(), None),
        Err((_, message)) => (vec![], Some(message)),
    })
}

/// `0.00001` → `1e-5`, `3.0` → `3`. `None` for NaN.
#[pyfunction]
pub(crate) fn decimal(n: f64) -> Option<String> {
    Decimal::new(n).map(|d| d.to_string())
}

/// The names of the element types, those of them for whole numbers, and the one of an input that says none.
#[pyfunction]
pub(crate) fn dtypes() -> (Vec<String>, Vec<String>, String) {
    let all = moonlet::dtype::DTypes::standard();
    let names = || all.names().into_iter().map(String::from);
    let whole = |n: &String| all.find(n).is_some_and(|t| t.precision() == moonlet::dtype::Precision::Integer);
    (names().collect(), names().filter(whole).collect(), moonlet_logical::usual().to_string())
}

/// Words that cannot be names, and the length of the longest name.
#[pyfunction]
pub(crate) fn names() -> (Vec<&'static str>, usize) {
    (RESERVED.to_vec(), MAX_NAME)
}