//! `moonlet._native`: what the Python package calls in Rust. It is not for users; what they use is written in Python.
//!
//! Everything goes in and out as values, and nothing is kept between two calls, except by `Running`.

mod running;

use pyo3::prelude::*;

/// Line, column and length in characters. The first two count from 1.
type Place = (usize, usize, usize);

type Argument = Option<&'static str>;
/// See `operations`.
type Operation = (&'static str, Argument, Argument, usize, Argument);

/// One mistake or warning.
#[pyclass(frozen, get_all, module = "moonlet._native")]
struct Problem {
    warning: bool,
    message: String,
    place: Option<Place>,
    help: Vec<String>,
    /// The calls that led here, innermost first: the function called, and where.
    calls: Vec<(String, Option<Place>)>,
    /// If the mistake is in the model: the lines of the placement that divide what is computed there.
    divided: Vec<Place>,
}

/// A value that is gathered in the middle of the program, which the placement does not say.
#[pyclass(frozen, get_all, module = "moonlet._native")]
struct Gathered {
    message: String,
    /// The step that needs it, in the model.
    place: Option<Place>,
    /// As in `Problem`.
    calls: Vec<(String, Option<Place>)>,
    value: String,
    axes: Vec<String>,
    levels: Vec<String>,
    received: u64,
    held: u64,
    at_most: bool,
    repeated: bool,
    line: Option<String>,
}

/// A definition of an operation.
#[pyclass(frozen, get_all, module = "moonlet._native")]
struct Definition {
    /// The `op` line.
    line: String,
    operands: Vec<String>,
    /// What a call says by name: `axis`, `new axis`, `number` or `decimal`, in the order of the line, and the operands that
    /// must have the axis.
    arguments: Vec<(String, &'static str, Vec<usize>)>,
}

#[pymodule]
mod _native {
    use super::{Operation, Place};
    #[pymodule_export]
    use super::{Definition, Gathered, Problem};
    #[pymodule_export]
    use crate::running::{Running, device};
    use moonlet::ops::{AttrKind, Instruction};
    use moonlet::{Attr, Axis, Name, OpDef, ParseError, Size, Topology, Type};
    use moonlet_compile::{Context, Failure, Ir, Mistake, Pipeline, Placement, Within};
    use moonlet_logical::syntax::{ItemKind, MAX_NAME, RESERVED};
    use moonlet_logical::{Decimal, File, Options, Pos, ops};
    use moonlet_same::{Answer, same};
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use std::sync::Arc;
    use std::thread::{Builder, scope};

    fn place(p: Pos, text: &str) -> Option<Place> {
        p.place(text).map(|p| (p.line, p.column, p.length))
    }

    fn value(p: moonlet_logical::Problem, text: &str) -> Problem {
        Problem {
            warning: p.warning,
            message: p.message,
            place: place(p.pos, text),
            help: p.help,
            calls: p.calls.into_iter().map(|(function, at)| (function, place(at, text))).collect(),
            divided: vec![],
        }
    }

    fn values(all: Vec<moonlet_logical::Problem>, text: &str) -> Vec<Problem> {
        all.into_iter().map(|p| value(p, text)).collect()
    }

    /// A mistake that the compiler found in the model.
    fn in_model(m: Mistake, model: &str, placement: &str) -> Problem {
        let divided = m.divided_in(placement).into_iter().filter_map(|p| place(p, placement)).collect();
        Problem { divided, ..value(m.problem, model) }
    }

    fn gathered(g: moonlet_compile::Gathered, model: &str) -> Gathered {
        let names = |all: &[Name]| all.iter().map(|n| n.to_string()).collect();
        Gathered {
            message: g.to_string(),
            place: place(g.site.pos, model),
            calls: g.site.calls.iter().map(|(function, at)| (function.clone(), place(*at, model))).collect(),
            axes: names(&g.axes),
            levels: names(&g.levels),
            value: g.value,
            received: g.received,
            held: g.held,
            at_most: g.at_most,
            repeated: g.repeated,
            line: g.line,
        }
    }

    /// Enough for the deepest expressions that the checker accepts, which needs up to 1 MiB.
    const STACK: usize = 8 << 20;

    /// Runs `f` in a thread of its own, because the stack of the caller can be too small, and running out of it would
    /// end the whole process. Other Python threads run meanwhile. A panic becomes a `RuntimeError`.
    fn work<T: Send>(py: Python, f: impl FnOnce() -> T + Send) -> PyResult<T> {
        let done = py.detach(|| scope(|s| Builder::new().stack_size(STACK).spawn_scoped(s, f).map(|t| t.join())))?;
        done.map_err(|e| {
            let why = e.downcast_ref::<String>().map(|s| s.as_str()).or(e.downcast_ref::<&str>().copied());
            PyRuntimeError::new_err(format!("this is a mistake in moonlet, not in the model: {}", why.unwrap_or("panic")))
        })
    }

    /// Checks a logical program. Gives it with one computation in each line, or `None` if there are mistakes; and all
    /// mistakes or warnings.
    #[pyfunction]
    fn flatten(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
        work(py, || match File::parse(text).and_then(|f| moonlet_logical::flatten(&f, Options::default())) {
            Ok((flat, warnings)) => (Some(flat.to_string()), values(warnings, text)),
            Err(errors) => (None, values(errors, text)),
        })
    }

    /// The same program in canonical form, or `None` if it cannot be read; and all mistakes.
    #[pyfunction]
    fn canonical(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
        work(py, || match File::parse(text) {
            Ok(file) => (Some(file.to_string()), vec![]),
            Err(errors) => (None, values(errors, text)),
        })
    }

    /// A mistake in a topology, with the place that it names: a word, a whole line, or none.
    fn in_topology(e: ParseError, text: &str) -> Problem {
        let line = e.line.checked_sub(1).and_then(|n| text.lines().nth(n)).unwrap_or("");
        let code = line.split('#').next().unwrap_or("").trim_end();
        let word = |from: usize| line.chars().skip(from).take_while(|c| Name::allows(*c)).count().max(1);
        let place = match (e.line, e.column) {
            (0, _) => None,
            (n, 0) => {
                let indent = code.chars().take_while(|c| c.is_whitespace()).count();
                Some((n, indent + 1, (code.chars().count() - indent).max(1)))
            }
            (n, column) => Some((n, column, word(column - 1))),
        };
        Problem { warning: false, message: e.reason.to_string(), place, help: vec![], calls: vec![], divided: vec![] }
    }

    /// Makes the text of a system from the texts of a logical program, a topology and a placement, or `None` if there are
    /// mistakes. Then come the mistakes or warnings in each of the three. Those without a place that are about two of
    /// them stand with the placement; what the model computes and the placement does not fit stands with the model.
    ///
    /// Last comes what is gathered in the middle of the program.
    ///
    /// The system is compared with the model if `compare` is true. It is an error of Python if it computes something else, because
    /// that is a mistake of the compiler, and a warning if that cannot be told.
    ///
    /// The `use` lines of the placement are not followed.
    #[pyfunction]
    #[allow(clippy::type_complexity)]
    fn compile(py: Python, model: &str, topology: &str, placement: &str, compare: bool) -> PyResult<(Option<String>, Vec<Problem>, Vec<Problem>, Vec<Problem>, Vec<Gathered>)> {
        let done = work(py, || {
            let (mut of_model, mut on_devices, mut in_placement, mut gathers) = (vec![], vec![], vec![], vec![]);
            // all three are read before the first mistake stops anything
            let flat = File::parse(model).and_then(|f| moonlet_logical::flatten(&f, Options::default())).map_err(|e| of_model = values(e, model));
            let devices = Topology::parse("", topology).map_err(|e| on_devices.push(in_topology(e, topology)));
            let placed = Placement::parse(placement).map_err(|e| in_placement = values(e, placement));
            let (Ok((flat, warnings)), Ok(devices), Ok(placed)) = (flat, devices, placed) else {
                return Ok((None, of_model, on_devices, in_placement, gathers));
            };
            of_model = values(warnings, model);
            let function = placed.function.to_string();
            let wrong = |shown| format!("the result does not compute what the model says, which is a mistake of the compiler and not of the input\n{shown}");
            let system = match Pipeline::standard().run(&Context::new(placed, devices), flat.clone(), None) {
                Ok(done) => {
                    in_placement = values(done.warnings, placement);
                    gathers = done.gathers.into_iter().map(|g| gathered(g, model)).collect();
                    if let (Ir::System(system), true) = (&done.ir, compare) {
                        match same(&flat, &function, system, &moonlet::ops::known(), &[]) {
                            Ok(Answer::Same(_)) => {}
                            Ok(Answer::Different(d)) => {
                                return Err(wrong(d.problem.show("the model", model)));
                            }
                            Err(why) if why.is_broken() => return Err(wrong(why.to_string())),
                            Err(why) => in_placement.push(Problem {
                                warning: true,
                                message: format!("the result was not compared with the model: {why}"),
                                place: None,
                                help: vec![],
                                calls: vec![],
                                divided: vec![],
                            }),
                        }
                    }
                    Some(done.ir.to_string())
                }
                Err(Failure::Problems { problems, .. }) => {
                    for m in problems {
                        match m.within {
                            Within::Model => of_model.push(in_model(m, model, placement)),
                            Within::Placement => in_placement.push(value(m.problem, placement)),
                        }
                    }
                    None
                }
                Err(other) => return Err(other.to_string()),
            };
            Ok((system, of_model, on_devices, in_placement, gathers))
        })?;
        done.map_err(PyRuntimeError::new_err)
    }

    /// The operations that a program can call by name: the name, the argument for the axis to work along, the one for
    /// the axis that replaces it, the number of results, and the argument that is a number.
    #[pyfunction]
    fn operations() -> Vec<Operation> {
        let line = |l: &str| OpDef::read_ascii(l, &moonlet::ops::known()).expect("a definition");
        let all = ops::standard().values().map(|d| (**d).clone()).chain(ops::LINES.map(line));
        let one = |d: OpDef| {
            let key = |kind| d.attributes().find(|a| a.1 == kind).map(|a| a.0);
            (d.name(), key(AttrKind::Axis), key(AttrKind::NewAxis), d.results(), key(AttrKind::Decimal))
        };
        all.map(one).collect()
    }

    /// The `op` line of an operation, or `None` if every program can call it without one.
    #[pyfunction]
    fn op_line(name: &str) -> Option<String> {
        ops::line(name).map(|l| format!("op {l}"))
    }

    /// Reads an `op` line. `None` if it cannot be read; and all mistakes.
    #[pyfunction]
    fn definition(line: &str) -> (Option<Definition>, Vec<Problem>) {
        let file = match File::parse(line) {
            Ok(file) => file,
            Err(errors) => return (None, values(errors, line)),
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
    fn results(line: &str, operands: Vec<Vec<(String, Option<usize>)>>, named: Vec<(String, Option<usize>)>) -> PyResult<(Vec<Vec<String>>, Option<String>)> {
        let wrong = |e: &dyn std::fmt::Display| PyRuntimeError::new_err(format!("this is a mistake in moonlet, not in the model: {e}"));
        let name = |n: &str| Name::new(n).ok_or_else(|| wrong(&n));
        let def = OpDef::read_ascii(line.trim_start_matches("op "), &moonlet::ops::known()).map_err(|e| wrong(&e))?;
        let mut types = vec![];
        for o in operands {
            let axis = |(n, size): (String, Option<usize>)| Ok(Axis { name: name(&n)?, size: size.map_or(Size::Unknown, Size::Exact), split: vec![] });
            let axes = o.into_iter().map(axis).collect::<PyResult<_>>()?;
            // the element types are for the check of the whole text
            types.push(Type { axes, elem: moonlet_logical::usual(), placement: moonlet::Placement::Full, owner: vec![], memory: None });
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

    /// How a number is written, or `None` if it is not finite.
    #[pyfunction]
    fn decimal(n: f64) -> Option<String> {
        Decimal::new(n).map(|d| d.to_string())
    }

    /// The names of the element types, and the one of an input that says none.
    #[pyfunction]
    fn dtypes() -> (Vec<String>, String) {
        (moonlet::dtype::DTypes::standard().names().into_iter().map(String::from).collect(), moonlet_logical::usual().to_string())
    }

    /// Words that cannot be names, and the length of the longest name.
    #[pyfunction]
    fn names() -> (Vec<&'static str>, usize) {
        (RESERVED.to_vec(), MAX_NAME)
    }
}
