//! Checking names and axes, and writing every computation on a line of its own.
//!
//! Functions are written out where they are called. Only a function that `repeat` applies to every layer stays a
//! function, as long as one value goes from layer to layer.
//!
//! Every value gets a name that depends only on the text around it: the calls that led to it, the name to the left of
//! `=`, and the weight or operation used. So a new line does not rename the others.

mod regroup;

use crate::flat::*;
use crate::ops;
use moonlet::dtype::{self, DTypes, Elem as Stored};
use moonlet::Name;
use crate::problem::{near, shape, some, Problem, MAX_PROBLEMS};
use crate::syntax::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

/// Calls inside calls.
const MAX_CALLS: usize = 48;
/// `params` groups inside groups.
const MAX_GROUPS: usize = 32;
/// Axes of one value.
const MAX_AXES: usize = 64;
/// Expressions inside expressions, also through calls. Walking them uses the stack.
const MAX_DEPTH: usize = 250;
/// Expressions looked at, counted again in every call, and tensors in groups of weights. A short file can call for
/// more work than any computer can do; this ends it.
const MAX_WORK: usize = 500_000;

/// How to flatten.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// Write out all layers one by one. Without this it is done only where a layer cannot stay a function.
    pub unroll: bool,
}

/// Checks a file and flattens it. The result has the functions that nothing in the file calls, those that are
/// repeated, and called ones whose inputs all have a type. The second part of the result are warnings.
///
/// An input or weight without an element type is `f64`. A function that is called and does not say one takes what it is given; if it
/// does not work for `f64`, it is only a part of the functions that call it.
///
/// All mistakes that can be found are reported, at most [`MAX_PROBLEMS`]. The element types are those of
/// [`moonlet::ops::known`].
pub fn flatten(file: &File, options: Options) -> Result<(Flat, Vec<Problem>), Vec<Problem>> {
    flatten_with(file, options, moonlet::ops::known().dtypes())
}

/// The element type of an input or weight that does not say one.
pub fn usual() -> Stored {
    dtype::f32()
}

/// [`flatten`] with these element types.
pub fn flatten_with(file: &File, options: Options, dtypes: &DTypes) -> Result<(Flat, Vec<Problem>), Vec<Problem>> {
    let mut c = Checker::new(file, options, dtypes);
    c.declarations();
    c.all();
    let (warnings, mut errors): (Vec<_>, Vec<_>) = c.problems.into_iter().partition(|p| p.warning);
    if errors.is_empty() {
        c.flat.sizes = c.sizes.into_iter().collect();
        c.flat.bounds = c.bounds.into_iter().collect();
        return Ok((c.flat, warnings));
    }
    errors.sort_by_key(|p| p.pos.byte());
    Err(errors)
}

/// The mistake is already in the list. Whatever depends on it is not looked at.
struct Reported;

type Res<T> = Result<T, Reported>;

#[derive(Debug, Clone)]
struct Tensor {
    /// Index in [`Body::values`].
    id: usize,
    axes: Vec<String>,
    /// `None` in what a type says, if it says none. A value has one.
    elem: Option<Stored>,
    /// If it is a weight: the last part of its name.
    weight: Option<String>,
    /// Axes of which only some entries exist: `Block over layer[2..5]`.
    parts: Vec<(String, (usize, usize))>,
}

impl Tensor {
    fn stored(&self) -> &Stored {
        self.elem.as_ref().expect("a value has an element type")
    }
}

/// The axes and the element type of a value.
type Made = (Vec<String>, Stored);

#[derive(Debug, Clone)]
enum Val {
    Tensor(Tensor),
    Group(Rc<Vec<(String, Val)>>),
    /// What the layers of a `repeat` returned beyond the values they pass on, with the number of the first layer.
    Stacked(usize, Rc<Vec<Val>>),
    /// Came from a mistake that has been reported.
    Unknown,
}

/// Which names get their wish if several values want the same one. The others get `_2`, `_3`, ….
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Claim {
    Input,
    /// Written in the function itself.
    Own,
    /// Written in a function called.
    Called,
    Made,
}

#[derive(Debug, Clone)]
struct Wish {
    name: String,
    claim: Claim,
}

struct Slot {
    wish: Wish,
    pos: Pos,
    axes: Vec<String>,
    elem: Stored,
    used: bool,
    /// Someone gave it a name, so it is worth a warning if nothing reads it.
    named: bool,
}

/// Gives the computation from the names of the outputs and of the values read.
type Make = Box<dyn Fn(&[String], &[String]) -> Compute>;

/// A computation that refers to values by index.
struct Draft {
    outputs: Vec<usize>,
    /// The inputs, in the order of the fields of [`Compute`].
    reads: Vec<usize>,
    make: Make,
    layers: Vec<(String, usize)>,
    site: Site,
}

struct Weight {
    id: usize,
    path: String,
    /// The value index of each entry that is used by itself.
    entries: BTreeMap<usize, usize>,
    /// The axis of `entries`.
    axis: Option<String>,
    /// Also used as a whole.
    whole: bool,
}

impl Weight {
    /// The inputs of the flat function that this becomes: all of it (`None`), or single entries.
    fn parts(&self) -> impl Iterator<Item = Option<(&String, usize)>> {
        let all = self.whole || self.entries.is_empty();
        all.then_some(None).into_iter().chain(self.entries.keys().map(|n| Some((self.axis.as_ref()?, *n))))
    }
}

/// All of an input, or one entry of an axis of it.
type Part = Option<(String, usize)>;

/// A flat function in the making.
#[derive(Default)]
struct Body {
    values: Vec<Slot>,
    inputs: Vec<Weight>,
    /// Value index to index in `inputs`.
    input_of: HashMap<usize, usize>,
    steps: Vec<Draft>,
    prefixes: HashMap<String, usize>,
    /// Is this a function that is repeated?
    repeated: bool,
}

/// Where in the file we are, while functions are written out.
#[derive(Clone)]
struct Scope {
    vars: HashMap<String, Val>,
    /// The calls that led here, as the beginning of a name: `attn_rope_`.
    prefix: String,
    /// The name to the left of `=`, if any.
    line: String,
    /// Axis of the function to axis here.
    axes: Rc<HashMap<String, String>>,
    /// The functions we are in, and where each was called. Outermost first.
    calls: Vec<(String, Pos)>,
    /// The same as a [`Site`] has them.
    led: Arc<[(String, Pos)]>,
    /// In a function that was called, not in the one being flattened.
    called: bool,
    layers: Vec<(String, usize)>,
}

/// Innermost first, and without the outermost function, which is not called from anywhere.
fn led(calls: &[(String, Pos)]) -> impl Iterator<Item = (String, Pos)> {
    calls.iter().skip(1).rev().cloned()
}

impl Scope {
    fn site(&self, pos: Pos) -> Site {
        Site { pos, calls: self.led.clone() }
    }
    fn axis(&self, a: &Ident) -> String {
        self.axes.get(a.as_str()).cloned().unwrap_or_else(|| a.to_string())
    }
}

/// The values of the expressions in an expression, in the order of the text.
type Parts = std::vec::IntoIter<Res<Vec<Val>>>;

struct Checker<'a> {
    file: &'a File,
    dtypes: &'a DTypes,
    /// The function that is looked at does not say all of its element types, and others call it. If the usual one does not fit, that
    /// is no mistake.
    assumed: bool,
    options: Options,
    functions: HashMap<&'a str, &'a Function>,
    groups: HashMap<&'a str, &'a Params>,
    sizes: BTreeMap<String, usize>,
    symbolic: HashSet<String>,
    /// The axes that have only an upper bound.
    bounds: BTreeMap<String, usize>,
    has_dims: bool,
    problems: Vec<Problem>,
    /// Places that have a problem already. One mistake is often met several times.
    places: HashSet<Option<usize>>,
    errors: usize,
    flat: Flat,
    /// Functions and shapes that are in `flat`.
    done: HashSet<String>,
    names: HashSet<String>,
    /// Names used in repeated functions. The same name in two of them would be the same value in some layer.
    repeated_names: HashSet<String>,
    visited: HashSet<&'a str>,
    depth: usize,
    work: usize,
}

fn same_axes(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.contains(x))
}

/// All tensors of a value, with their path.
fn leaves(v: &Val, path: &str, f: &mut dyn FnMut(&str, &Tensor)) {
    match v {
        Val::Tensor(t) => f(path, t),
        Val::Group(g) => g.iter().for_each(|(n, v)| leaves(v, &format!("{path}.{n}"), f)),
        Val::Stacked(_, all) => all.iter().for_each(|v| leaves(v, path, f)),
        Val::Unknown => {}
    }
}

/// The same value with other tensors.
fn map(v: &Val, path: &str, f: &mut dyn FnMut(&str, &Tensor) -> Res<Tensor>) -> Res<Val> {
    Ok(match v {
        Val::Tensor(t) => Val::Tensor(f(path, t)?),
        Val::Group(g) => Val::Group(Rc::new(g.iter().map(|(n, v)| Ok((n.clone(), map(v, &format!("{path}.{n}"), f)?))).collect::<Res<_>>()?)),
        other => other.clone(),
    })
}

/// The expressions in a statement, outermost first.
fn expressions(s: &StatementKind) -> Vec<&Expr> {
    match s {
        StatementKind::Let { value, .. } => vec![value],
        StatementKind::Return { values, .. } => values.iter().collect(),
        StatementKind::Stack { first, args, .. } => std::iter::once(first).chain(args).collect(),
    }
}

/// The expressions directly in an expression.
fn parts(e: &Expr) -> Vec<&Expr> {
    match &e.kind {
        ExprKind::Path(_) => vec![],
        ExprKind::Contract { left: a, right: b, .. } | ExprKind::Mul(a, b) | ExprKind::Add(a, b) | ExprKind::Lookup { table: a, ids: b, .. } => vec![a, b],
        ExprKind::Call { args, .. } => args.iter().collect(),
        ExprKind::Convert { value, .. } | ExprKind::Rename { value, .. } | ExprKind::Unflatten { value, .. } | ExprKind::Flatten { value, .. } | ExprKind::Entry { value, .. } => vec![value],
        ExprKind::Update { table, ids, value, .. } => vec![table, ids, value],
        ExprKind::Repeat { carried, rest, .. } => carried.iter().chain(rest).collect(),
    }
}

/// Shows `f` an expression and all expressions in it.
fn walk<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    let mut todo = vec![e];
    while let Some(e) = todo.pop() {
        f(e);
        todo.extend(parts(e));
    }
}

/// A size that is not a number, for a message.
fn quoted(symbol: &str) -> String {
    format!("'{}'", crate::reading::short(symbol))
}

/// The functions that a function calls.
fn calls(g: &Function) -> Vec<&str> {
    let mut all = vec![];
    for s in &g.body {
        if let StatementKind::Stack { function, .. } = &s.kind {
            all.push(function.as_str());
        }
        for e in expressions(&s.kind) {
            walk(e, &mut |e| {
                if let ExprKind::Call { function, .. } | ExprKind::Repeat { function, .. } = &e.kind {
                    all.push(function.as_str());
                }
            });
        }
    }
    all
}

impl<'a> Checker<'a> {
    fn new(file: &'a File, options: Options, dtypes: &'a DTypes) -> Checker<'a> {
        Checker {
            file,
            dtypes,
            assumed: false,
            options,
            functions: HashMap::new(),
            groups: HashMap::new(),
            sizes: BTreeMap::new(),
            symbolic: HashSet::new(),
            bounds: BTreeMap::new(),
            has_dims: false,
            problems: vec![],
            places: HashSet::new(),
            errors: 0,
            flat: Flat::default(),
            done: HashSet::new(),
            names: HashSet::new(),
            repeated_names: HashSet::new(),
            visited: HashSet::new(),
            depth: 0,
            work: 0,
        }
    }

    // ---------------- problems ----------------

    fn report(&mut self, mut p: Problem, calls: &[(String, Pos)]) -> Reported {
        // without a position, every message counts
        if self.errors < MAX_PROBLEMS && (p.pos.byte().is_none() || self.places.insert(p.pos.byte())) {
            self.errors += 1;
            p.calls = led(calls).collect();
            self.problems.push(p);
        }
        Reported
    }
    fn fail(&mut self, sc: &Scope, pos: Pos, message: impl Into<String>) -> Reported {
        self.report(Problem::error(pos, message), &sc.calls)
    }
    fn warn(&mut self, pos: Pos, message: String) {
        let known = self.problems.iter().any(|p| p.warning && p.pos.byte() == pos.byte() && p.message == message);
        if !known && self.problems.len() - self.errors < MAX_PROBLEMS {
            self.problems.push(Problem { warning: true, ..Problem::error(pos, message) });
        }
    }
    /// A name that does not exist among `all`.
    fn unknown<'b>(&mut self, calls: &[(String, Pos)], pos: Pos, message: String, word: &str, all: impl Iterator<Item = &'b str>) -> Reported {
        let mut p = Problem::error(pos, message);
        if let Some(n) = near(word, all) {
            p = p.help(format!("did you mean {n}?"));
        }
        self.report(p, calls)
    }
    fn no_axis(&mut self, sc: &Scope, a: &Ident, what: &str, axes: &[String]) -> Reported {
        let here = sc.axis(a);
        let also = if here == a.as_str() { String::new() } else { format!(" (here {here})") };
        self.unknown(&sc.calls, a.pos, format!("there is no axis {a}{also} in {what} {}", shape(axes)), &here, axes.iter().map(|x| x.as_str()))
    }
    /// Counts work, and stops when it is too much.
    fn spend(&mut self, n: usize, sc: &Scope, pos: Pos) -> Res<()> {
        self.work = self.work.saturating_add(n);
        if self.work <= MAX_WORK {
            return Ok(());
        }
        if self.work - n <= MAX_WORK {
            let p = Problem::error(pos, format!("this model is too large: more than {MAX_WORK} computations and weights")).help("look for calls that multiply: a function that calls another one twice, and so on");
            return Err(self.report(p, &sc.calls));
        }
        Err(Reported)
    }

    // ---------------- element types ----------------

    /// Element types that do not fit each other.
    fn unfit(&mut self, sc: &Scope, pos: Pos, message: String, help: &str) -> Reported {
        if self.assumed { Reported } else { self.report(Problem::error(pos, message).help(help), &sc.calls) }
    }
    /// Looks one up.
    fn elem(&mut self, e: &Elem, sc: &Scope) -> Res<Stored> {
        let name = e.dtype.as_str();
        let Some(dtype) = self.dtypes.find(name) else {
            let all = self.dtypes.names();
            let message = format!("there is no element type {name}. There are {}", some(all.iter().copied()));
            return Err(self.unknown(&sc.calls, e.dtype.pos, message, name, all.into_iter()));
        };
        match (&e.along, dtype.block()) {
            (Some(a), 1) => return Err(self.fail(sc, a.pos, format!("every cell of {name} is stored by itself, so it is written without ({a})"))),
            (None, n) if n > 1 => return Err(self.fail(sc, e.dtype.pos, format!("{n} cells of {name} share a scale, so it has to say along which axis: {name}(<axis>)"))),
            _ => {}
        }
        let along = e.along.as_ref().map(|a| Name::new(&sc.axis(a)).expect("the names of axes are names in the IR too"));
        Ok(Stored { dtype, along })
    }
    /// Whether a value with these axes can be stored like this.
    fn can_store(&mut self, e: &Stored, axes: &[String], what: &str, pos: Pos, sc: &Scope) -> Res<()> {
        let Some(a) = e.along.as_ref().map(|a| a.as_str()) else { return Ok(()) };
        if !axes.iter().any(|x| x == a) {
            return Err(self.fail(sc, pos, format!("{what} is {}, without the axis {a}, along which cells of {} share a scale", shape(axes), e.dtype.name())));
        }
        let block = e.dtype.block();
        if let Some(max) = self.bounds.get(a) {
            let message = format!("{block} neighbouring cells of {} share a scale, but the size of {a} is known only when the program starts (at most {max}), so the last group can be incomplete", e.dtype.name());
            return Err(self.unfit(sc, pos, message, &format!("use another axis for the groups, or write a number in the dim line of {a}")));
        }
        match self.sizes.get(a) {
            Some(n) if !n.is_multiple_of(block) => Err(self.fail(sc, pos, format!("{block} neighbouring cells of {} share a scale, and the {n} entries of {a} do not make whole groups", e.dtype.name()))),
            _ => Ok(()),
        }
    }
    /// The element type of what is computed from these: that of all whose values can be added.
    fn computed(&mut self, sc: &Scope, pos: Pos, from: &[&Tensor]) -> Res<Stored> {
        let mut adds = from.iter().map(|t| t.stored()).filter(|e| e.dtype.adds());
        match (adds.next(), adds.next()) {
            (Some(a), Some(b)) if a != b => Err(self.unfit(sc, pos, format!("the left side is {a} and the right side is {b}"), &format!("nothing is converted by itself; write convert(…, to={a}) or convert(…, to={b})"))),
            (Some(a), _) => Ok(a.clone()),
            (None, _) => {
                let e = from[0].stored();
                Err(self.unfit(sc, pos, format!("the values of {e} cannot be added, so nothing says which element type the result has"), "convert one operand first, as in convert(…, to=f32)"))
            }
        }
    }
    /// The numbers of entries have to be whole.
    fn positions(&mut self, sc: &Scope, pos: Pos, ids: &Tensor, axis: &str) -> Res<()> {
        let e = ids.stored();
        if e.dtype.precision() == dtype::Precision::Whole {
            return Ok(());
        }
        Err(self.unfit(sc, pos, format!("these are numbers of entries of {axis}, so they have to be whole numbers, but are {e}"), "write the element type where they come in, as in ids : {tok} i32"))
    }
    /// Each layer or reader gets one entry of `axis`.
    fn can_divide(&mut self, sc: &Scope, pos: Pos, t: &Tensor, axis: &str) -> Res<()> {
        match &t.elem {
            Some(e) if e.along.as_ref().is_some_and(|a| a.as_str() == axis) => {
                Err(self.fail(sc, pos, format!("one entry of {axis} cannot be read by itself, because cells of {} share a scale along it", e.dtype.name())))
            }
            _ => Ok(()),
        }
    }

    // ---------------- declarations ----------------

    /// What can be checked without following calls.
    fn declarations(&mut self) {
        let file = self.file;
        let mut types = vec![];
        for i in &file.items {
            match &i.kind {
                ItemKind::Dims(all) => {
                    self.has_dims = true;
                    for d in all {
                        let a = d.axis.as_str();
                        match &d.size {
                            DimSize::Known(n) => drop(self.size(&d.axis, a, *n)),
                            DimSize::UpTo(n) if !self.known(a) => drop(self.bounds.insert(a.to_string(), *n)),
                            DimSize::UpTo(n) if self.bounds.get(a) == Some(n) => {}
                            DimSize::UpTo(n) => {
                                let before = self.said(a);
                                self.two_sizes(d.axis.pos, a, &before, &format!("..{n}"));
                            }
                            DimSize::Symbolic(s) if !self.sizes.contains_key(a) && !self.bounds.contains_key(a) && self.symbolic.insert(a.to_string()) => self.flat.symbolic.push((a.to_string(), s.clone())),
                            DimSize::Symbolic(s) => {
                                let before = self.said(a);
                                self.two_sizes(d.axis.pos, a, &before, &quoted(s));
                            }
                        }
                    }
                }
                ItemKind::Params(p) => {
                    if self.groups.insert(p.name.as_str(), p).is_some() {
                        self.report(Problem::error(p.name.pos, format!("there are two params {}", p.name)), &[]);
                    }
                    self.distinct(p.fields.iter().flat_map(|f| &f.names), "weights");
                    types.extend(p.fields.iter().map(|f| &f.ty));
                }
                ItemKind::Function(g) => {
                    if self.functions.insert(g.name.as_str(), g).is_some() {
                        self.report(Problem::error(g.name.pos, format!("there are two functions {}", g.name)), &[]);
                    }
                    if ops::find(g.name.as_str()).is_some() {
                        self.warn(g.name.pos, format!("{} is also an operation. In this file it means this function", g.name));
                    }
                    self.distinct(g.inputs.iter().map(|x| &x.name), "inputs");
                    types.extend(g.inputs.iter().filter_map(|x| x.ty.as_ref()).chain(&g.returns));
                    self.returns_last(g);
                }
                ItemKind::Storage(pos, _) => self.warn(*pos, "this describes how weights are stored. It has no effect".to_string()),
            }
        }
        for g in file.items.iter().filter_map(|i| if let ItemKind::Function(g) = &i.kind { Some(g) } else { None }) {
            types.extend(g.body.iter().filter_map(|s| if let StatementKind::Let { ty, .. } = &s.kind { ty.as_ref() } else { None }));
        }
        for t in &types {
            if let Type::Shape(_, axes, _) = t {
                axes.iter().filter_map(|a| Some((&a.axis, a.size?))).for_each(|(a, n)| drop(self.size(a, a.as_str(), n)));
            }
        }
        // all sizes are known now, so the types themselves can be checked, also those that nothing uses
        let sc = self.scope("");
        for t in types {
            if self.val(t, &sc, 0).is_err() && self.work > MAX_WORK {
                return;
            }
        }
        self.work = 0;
    }
    fn distinct<'b>(&mut self, names: impl Iterator<Item = &'b Ident>, what: &str) {
        let mut seen = HashSet::new();
        for n in names {
            if !seen.insert(n.as_str()) {
                self.report(Problem::error(n.pos, format!("there are two {what} {n}")), &[]);
            }
        }
    }
    fn returns_last(&mut self, g: &Function) {
        let returns: Vec<usize> = g.body.iter().enumerate().filter(|(_, s)| matches!(s.kind, StatementKind::Return { .. })).map(|(n, _)| n).collect();
        match returns.first() {
            None => drop(self.report(Problem::error(g.name.pos, format!("the function {} returns nothing", g.name)).help("end it with a line 'return …'"), &[])),
            Some(n) if n + 1 < g.body.len() => {
                if let StatementKind::Return { pos, .. } = g.body[*n].kind {
                    self.report(Problem::error(pos, format!("the lines after this one are not reached: return ends the function {}", g.name)), &[]);
                }
            }
            _ => {}
        }
    }
    /// Notes the size of an axis.
    fn size(&mut self, at: &Ident, axis: &str, n: usize) -> Res<()> {
        match self.sizes.get(axis) {
            _ if n == 0 => Err(self.report(Problem::error(at.pos, "a size has to be at least 1"), &[])),
            Some(m) if *m != n => Err(self.two_sizes(at.pos, axis, &m.to_string(), &n.to_string())),
            None if self.known(axis) => Err(self.two_sizes(at.pos, axis, &self.said(axis), &n.to_string())),
            Some(_) => Ok(()),
            None => {
                self.sizes.insert(axis.to_string(), n);
                Ok(())
            }
        }
    }
    /// In the order of the file.
    fn two_sizes(&mut self, pos: Pos, axis: &str, before: &str, now: &str) -> Reported {
        let mut p = Problem::error(pos, format!("the axis {axis} has two sizes: {before} and {now}")).help("write the size once, in a dim line");
        if let Some(s) = [before, now].into_iter().find(|s| s.starts_with('\'')) {
            p = p.help(format!("{s} stands for a size that is not known"));
        }
        self.report(p, &[])
    }
    /// What the dim line of an axis says in place of a number: `'R'`.
    fn symbol(&self, axis: &str) -> String {
        quoted(self.flat.symbolic.iter().find(|(a, _)| a == axis).map_or("", |(_, s)| s))
    }
    /// The size of an axis, as the file says it.
    fn said(&self, axis: &str) -> String {
        match (self.sizes.get(axis), self.bounds.get(axis)) {
            (Some(n), _) => n.to_string(),
            (None, Some(n)) => format!("..{n}"),
            (None, None) => self.symbol(axis),
        }
    }
    fn known(&self, axis: &str) -> bool {
        self.sizes.contains_key(axis) || self.bounds.contains_key(axis) || self.symbolic.contains(axis)
    }

    fn scope(&self, function: &str) -> Scope {
        Scope { vars: HashMap::new(), prefix: String::new(), line: String::new(), axes: Rc::default(), calls: vec![(function.to_string(), Pos::NONE)], led: Arc::default(), called: false, layers: vec![] }
    }

    /// The value that a type describes. Its tensors have no index yet.
    fn val(&mut self, t: &Type, sc: &Scope, depth: usize) -> Res<Val> {
        match t {
            Type::Shape(pos, all, elem) => {
                self.spend(1, sc, *pos)?;
                if all.len() > MAX_AXES {
                    return Err(self.fail(sc, *pos, format!("a value can have at most {MAX_AXES} axes")));
                }
                let mut axes: Vec<String> = vec![];
                for a in all {
                    let here = sc.axis(&a.axis);
                    if axes.contains(&here) {
                        return Err(self.fail(sc, a.axis.pos, format!("the axis {here} is twice in one shape")));
                    }
                    if !self.known(&here) {
                        let message = format!("the size of the axis {here} is not known");
                        if self.has_dims {
                            let all: Vec<String> = self.sizes.keys().chain(self.bounds.keys()).chain(&self.symbolic).cloned().collect();
                            return Err(self.unknown(&sc.calls, a.axis.pos, message + ": it is not in a dim line", &here, all.iter().map(|x| x.as_str())));
                        }
                        self.warn(a.axis.pos, message);
                    }
                    axes.push(here);
                }
                let elem = match elem {
                    Some(e) => {
                        let stored = self.elem(e, sc)?;
                        self.can_store(&stored, &axes, "this", e.dtype.pos, sc)?;
                        Some(stored)
                    }
                    None => None,
                };
                Ok(Val::Tensor(Tensor { id: usize::MAX, axes, elem, weight: None, parts: vec![] }))
            }
            Type::Params { name, axes, elem, over } => {
                self.spend(1, sc, name.pos)?;
                let Some(group) = self.groups.get(name.as_str()).copied() else {
                    let all: Vec<&str> = self.groups.keys().copied().collect();
                    return Err(self.unknown(&sc.calls, name.pos, format!("there are no params {name}"), name.as_str(), all.into_iter()));
                };
                if depth == MAX_GROUPS {
                    return Err(self.fail(sc, name.pos, format!("params are nested more than {MAX_GROUPS} deep. Does {name} contain itself?")));
                }
                let mut inner = sc.clone();
                if !axes.is_empty() {
                    let mut m = (*sc.axes).clone();
                    axes.iter().for_each(|(a, b)| drop(m.insert(a.to_string(), sc.axis(b))));
                    inner.axes = Rc::new(m);
                }
                let over = match over {
                    Some(l) => {
                        let (axis, range) = (sc.axis(&l.axis), self.range(l, sc)?);
                        let all = self.sizes.get(&axis) == Some(&(range.1 - range.0 + 1));
                        Some((axis, range, all, l))
                    }
                    None => None,
                };
                let mut fields = vec![];
                for f in &group.fields {
                    let mut v = self.val(&f.ty, &inner, depth + 1)?;
                    self.weights_have_sizes(&f.ty, &v, name, sc)?;
                    if let Some((axis, range, all, l)) = &over {
                        v = map(&v, "", &mut |_, t| {
                            if t.axes.contains(axis) {
                                return Err(self.fail(sc, l.axis.pos, format!("the weights in {name} have the axis {axis} already")));
                            }
                            let mut t = t.clone();
                            t.axes.insert(0, axis.clone());
                            if !all {
                                t.parts.push((axis.clone(), *range));
                            }
                            Ok(t)
                        })?;
                    }
                    if f.names.len() > 1 {
                        let mut n = 0;
                        leaves(&v, "", &mut |_, _| n += 1);
                        self.spend(n * (f.names.len() - 1), sc, f.names[0].pos)?;
                    }
                    fields.extend(f.names.iter().map(|n| (n.to_string(), v.clone())));
                }
                let group = Val::Group(Rc::new(fields));
                let Some(e) = elem else { return Ok(group) };
                let stored = self.elem(e, sc)?;
                map(&group, name.as_str(), &mut |path, t| {
                    if t.elem.is_none() {
                        self.can_store(&stored, &t.axes, path, e.dtype.pos, sc)?;
                    }
                    Ok(Tensor { elem: t.elem.clone().or(Some(stored.clone())), ..t.clone() })
                })
            }
        }
    }
    /// Weights are the same in every run, so none of their axes can have only an upper bound.
    fn weights_have_sizes(&mut self, ty: &Type, v: &Val, group: &Ident, sc: &Scope) -> Res<()> {
        let (Type::Shape(pos, all, _), Val::Tensor(t)) = (ty, v) else { return Ok(()) };
        let Some((k, max)) = t.axes.iter().enumerate().find_map(|(k, a)| Some((k, *self.bounds.get(a)?))) else { return Ok(()) };
        let a = &t.axes[k];
        let p = Problem::error(all.get(k).map_or(*pos, |x| x.axis.pos), format!("the weights in {group} have the axis {a}, whose size is known only when the program starts: ..{max}"));
        Err(self.report(p.help(format!("weights have one size in all runs: write a number in the dim line of {a}, or give the weights another axis")), &sc.calls))
    }
    /// First and last layer.
    fn range(&mut self, l: &Layers, sc: &Scope) -> Res<(usize, usize)> {
        let axis = sc.axis(&l.axis);
        let Some(&n) = self.sizes.get(&axis) else {
            if let Some(max) = self.bounds.get(&axis) {
                let p = Problem::error(l.axis.pos, format!("the number of layers has to be known when the model is compiled, but the size of {axis} is only bounded: ..{max}"));
                return Err(self.report(p.help(format!("write a number in the dim line of {axis}")), &sc.calls));
            }
            if self.symbolic.contains(&axis) {
                let p = Problem::error(l.axis.pos, format!("the number of layers is not known: the size of {axis} is {}, which is not a number", self.symbol(&axis)));
                return Err(self.report(p.help(format!("write a number in the dim line of {axis}")), &sc.calls));
            }
            let all: Vec<String> = self.sizes.keys().cloned().collect();
            return Err(self.unknown(&sc.calls, l.axis.pos, format!("the number of layers is not known: the axis {axis} has no size"), &axis, all.iter().map(|x| x.as_str())));
        };
        let (a, b) = l.range.unwrap_or((0, n - 1));
        if a > b || b >= n {
            let p = Problem::error(l.axis.pos, format!("{axis}[{a}..{b}] is outside of {axis}, which goes from 0 to {}", n - 1)).help("a range includes its last number");
            return Err(self.report(p, &sc.calls));
        }
        Ok((a, b))
    }

    // ---------------- functions ----------------

    fn all(&mut self) {
        let file = self.file;
        let functions: Vec<&Function> = file.items.iter().filter_map(|i| if let ItemKind::Function(g) = &i.kind { Some(g) } else { None }).collect();
        let mut below: HashMap<&str, Vec<&str>> = functions.iter().map(|g| (g.name.as_str(), calls(g))).collect();
        let is_called: HashSet<&str> = below.iter().flat_map(|(g, all)| all.iter().filter(move |c| *c != g).copied()).collect();
        let typed = |g: &Function| g.inputs.iter().all(|x| x.ty.is_some());
        let (called, start): (Vec<&Function>, Vec<&Function>) = functions.iter().partition(|g| is_called.contains(g.name.as_str()));
        let alone = start.len();
        for (n, g) in start.into_iter().chain(called.into_iter().filter(|g| typed(g))).enumerate() {
            self.visited.insert(g.name.as_str());
            let sc = self.scope(g.name.as_str());
            if let Some(x) = g.inputs.iter().find(|x| x.ty.is_none()) {
                let p = Problem::error(x.name.pos, format!("the input {} of {} needs a type, because nothing in this file calls {}", x.name, g.name, g.name));
                self.report(p.help(format!("write {} : {{…}}, or remove the function", x.name)), &[]);
                continue;
            }
            let args: Res<Vec<Val>> = g.inputs.iter().filter_map(|x| x.ty.as_ref()).map(|t| self.val(t, &sc, 0)).collect();
            let Ok(args) = args else { continue };
            let mut open = false;
            args.iter().for_each(|v| leaves(v, "", &mut |_, t| open |= t.elem.is_none()));
            let args = args.iter().map(|v| map(v, "", &mut |_, t| Ok(Tensor { elem: t.elem.clone().or(Some(usual())), ..t.clone() }))).collect::<Res<_>>();
            let Ok(args) = args else { continue };
            if n < alone || !open {
                let _ = self.function(g, args, sc, false);
                continue;
            }
            let before = (self.flat.functions.len(), self.names.clone(), self.repeated_names.clone(), self.done.clone());
            self.assumed = true;
            if self.function(g, args, sc, false).is_err() {
                self.flat.functions.truncate(before.0);
                (self.names, self.repeated_names, self.done) = (before.1, before.2, before.3);
            }
            self.assumed = false;
        }
        // below a mistake, some calls were not followed. The rest can only be called in a circle
        let mut todo: Vec<&str> = self.visited.iter().copied().collect();
        while let Some(all) = todo.pop().map(|g| below.remove(g).unwrap_or_default()) {
            todo.extend(all);
        }
        for g in functions.iter().filter(|g| below.contains_key(g.name.as_str())) {
            let p = Problem::error(g.name.pos, format!("the function {} is only called by functions that call each other in a circle", g.name));
            self.report(p.help("a function cannot call itself; use repeat for layers"), &[]);
        }
        if functions.is_empty() && self.errors == 0 {
            self.report(Problem::error(Pos::NONE, "this file has no function"), &[]);
        }
    }

    /// Adds `g` to the flat functions, for inputs `args`. Gives its name there, the results, and for each tensor in `args`
    /// the inputs that it became.
    fn function(&mut self, g: &'a Function, args: Vec<Val>, mut sc: Scope, repeated: bool) -> Res<(String, Vec<Tensor>, Vec<Vec<Part>>)> {
        let mut key = format!("{} {:?}", g.name, sc.axes.iter().collect::<BTreeMap<_, _>>());
        args.iter().for_each(|a| leaves(a, "", &mut |n, t| key += &format!("{n}{:?}{:?}", t.axes, t.parts)));
        if !repeated && self.done.contains(&key) {
            return Ok((String::new(), vec![], vec![]));
        }
        let mut b = Body { repeated, ..Body::default() };
        for (x, v) in g.inputs.iter().zip(args) {
            let group = matches!(v, Val::Group(_));
            let mut n = 0;
            leaves(&v, "", &mut |_, _| n += 1);
            self.spend(n, &sc, x.name.pos)?;
            let v = map(&v, x.name.as_str(), &mut |path, t| {
                let id = b.values.len();
                let wish = Wish { name: path.replace('.', "_"), claim: Claim::Input };
                b.values.push(Slot { wish, pos: x.name.pos, axes: t.axes.clone(), elem: t.stored().clone(), used: false, named: true });
                // what goes from layer to layer is an input only in the first layer
                if !repeated || id > 0 {
                    b.input_of.insert(id, b.inputs.len());
                }
                b.inputs.push(Weight { id, path: path.to_string(), entries: BTreeMap::new(), axis: None, whole: false });
                Ok(Tensor { id, weight: group.then(|| path.rsplit('.').next().unwrap_or(path).to_string()), ..t.clone() })
            })?;
            sc.vars.insert(x.name.to_string(), v);
        }
        let results = self.body(g, &mut b, sc.clone(), None)?;
        let mut returned = vec![];
        for v in results {
            match v {
                Val::Tensor(t) => {
                    self.whole(&sc, &mut b, &t, g.name.pos)?;
                    returned.push(t);
                }
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(&sc, g.name.pos, format!("{} returns weights or stacked values. Only tensors can be returned here", g.name))),
            }
        }
        let mut name = g.name.to_string();
        let mut n = 2;
        while !self.names.insert(name.clone()) {
            name = format!("{}_{n}", g.name);
            n += 1;
        }
        self.done.insert(key);
        let end = g.body.iter().find_map(|s| if let StatementKind::Return { pos, .. } = s.kind { Some(pos) } else { None });
        let parts = b.inputs.iter().map(|w| w.parts().map(|p| p.map(|(a, n)| (a.clone(), n))).collect()).collect();
        self.finish(name.clone(), b, &returned, sc.site(end.unwrap_or_default()));
        Ok((name, returned, parts))
    }

    /// Gives out the names and adds the function to the result.
    fn finish(&mut self, name: String, b: Body, returned: &[Tensor], site: Site) {
        let mut order: Vec<usize> = (0..b.values.len()).collect();
        order.sort_by_key(|&i| (b.values[i].wish.claim, i));
        let mut own: HashSet<String> = HashSet::new();
        let mut next: HashMap<&str, usize> = HashMap::new();
        let mut names = vec![String::new(); b.values.len()];
        for i in order {
            let wish = b.values[i].wish.name.as_str();
            let mut n = wish.to_string();
            // also not a word of the grammar, so that the text can be read
            while own.contains(&n) || RESERVED.contains(&n.as_str()) || (b.repeated && self.repeated_names.contains(&n)) {
                let k = next.entry(wish).or_insert(1);
                *k += 1;
                n = format!("{wish}_{k}");
            }
            own.insert(n.clone());
            names[i] = n;
        }
        if b.repeated {
            self.repeated_names.extend(own);
        }
        for (s, n) in b.values.iter().zip(&names) {
            if s.named && !s.used {
                self.warn(s.pos, format!("nothing reads {n}"));
            }
        }
        let value = |i: usize| Value { name: names[i].clone(), axes: b.values[i].axes.iter().map(|a| (a.clone(), self.sizes.get(a).copied())).collect(), elem: b.values[i].elem.clone() };
        let mut inputs = vec![];
        for w in &b.inputs {
            for part in w.parts() {
                let id = part.map_or(w.id, |(_, n)| w.entries[&n]);
                inputs.push(FlatInput { value: value(id), path: w.path.clone(), entry: part.map(|(a, n)| (a.clone(), n)), site: Site { pos: b.values[w.id].pos, ..Site::default() } });
            }
        }
        let pick = |ids: &[usize]| -> Vec<String> { ids.iter().map(|i| names[*i].clone()).collect() };
        let steps = b.steps.iter().map(|d| {
            let (outputs, reads) = (pick(&d.outputs), pick(&d.reads));
            Step { outputs: d.outputs.iter().map(|i| value(*i)).collect(), compute: (d.make)(&outputs, &reads), layers: d.layers.clone(), site: d.site.clone() }
        });
        let f = FlatFunction { name, inputs, steps: steps.collect(), returns: returned.iter().map(|t| names[t.id].clone()).collect(), site };
        self.flat.functions.push(f);
    }

    /// Follows the lines of a function. `wish` is the name for its result.
    fn body(&mut self, g: &'a Function, b: &mut Body, mut sc: Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        self.visited.insert(g.name.as_str());
        let claim = if sc.called { Claim::Called } else { Claim::Own };
        let mut wrong = false;
        for s in &g.body {
            match &s.kind {
                StatementKind::Return { values, .. } => {
                    sc.line.clear();
                    let mut all = vec![];
                    for (k, e) in values.iter().enumerate() {
                        let base = if sc.called { sc.prefix.trim_end_matches('_').to_string() } else { g.name.to_string() };
                        let w = match (&wish, values.len()) {
                            (Some(w), 1) => w.clone(),
                            (_, 1) => Wish { name: base, claim: Claim::Called },
                            _ => Wish { name: format!("{base}_{}", k + 1), claim: Claim::Called },
                        };
                        match self.eval(e, b, &sc, Some(w)) {
                            Ok(v) => all.extend(v),
                            Err(Reported) => wrong = true,
                        }
                    }
                    if wrong {
                        return Err(Reported);
                    }
                    if !g.returns.is_empty() && g.returns.len() != all.len() {
                        return Err(self.fail(&sc, g.name.pos, format!("{} says that it returns {} values, but returns {}", g.name, g.returns.len(), all.len())));
                    }
                    for (n, (t, v)) in g.returns.iter().zip(&all).enumerate() {
                        let w = self.val(t, &sc, 0)?;
                        self.fits(&w, v, values.get(n).or(values.first()).map_or(Pos::NONE, |e| e.pos), &format!("the result of {}", g.name), &sc)?;
                    }
                    return Ok(all);
                }
                StatementKind::Stack { name, function, axis, first, args } => {
                    sc.line = format!("{name}_");
                    let layers = Layers { axis: axis.clone(), range: None };
                    let w = Wish { name: format!("{}{name}", sc.prefix), claim };
                    let mut from = self.parts(std::iter::once(first).chain(args).collect(), b, &sc);
                    let v = self.repeat(name.pos, function, &layers, std::slice::from_ref(first), args, &[], &mut from, b, &sc, Some(w), true);
                    let v = v.ok().and_then(|v| v.into_iter().next()).unwrap_or(Val::Unknown);
                    sc.vars.insert(name.to_string(), v);
                }
                StatementKind::Let { names, ty, value } => {
                    let Some(first) = names.first() else { continue };
                    sc.line = format!("{first}_");
                    let w = Wish { name: format!("{}{first}", sc.prefix), claim };
                    let before = b.values.len();
                    let r = self.eval(value, b, &sc, (names.len() == 1).then_some(w)).and_then(|all| {
                        if all.len() != names.len() {
                            return Err(self.fail(&sc, first.pos, format!("the number of values on the right is {}, but the number of names on the left is {}", all.len(), names.len())));
                        }
                        if let (Some(t), Some(v)) = (ty, all.first()) {
                            let w = self.val(t, &sc, 0)?;
                            self.fits(&w, v, first.pos, first.as_str(), &sc)?;
                        }
                        Ok(all)
                    });
                    let all = r.unwrap_or_else(|_| {
                        wrong = true;
                        vec![Val::Unknown; names.len()]
                    });
                    for (n, v) in names.iter().zip(all) {
                        // a value made in this line, not one that only gets a second name
                        if let Val::Tensor(t) = &v {
                            let s = &mut b.values[t.id];
                            if t.id >= before && s.wish.claim != Claim::Input {
                                (s.wish, s.pos, s.named) = (Wish { name: format!("{}{n}", sc.prefix), claim }, n.pos, true);
                            }
                        }
                        sc.vars.insert(n.to_string(), v);
                    }
                }
            }
        }
        // no return: reported with the declarations
        Err(Reported)
    }

    /// Compares a type written down, as a value, with what is there.
    fn fits(&mut self, want: &Val, v: &Val, pos: Pos, what: &str, sc: &Scope) -> Res<()> {
        match (want, v) {
            (_, Val::Unknown) => Err(Reported),
            (Val::Tensor(a), Val::Tensor(b)) if same_axes(&a.axes, &b.axes) => match (&a.elem, b.stored()) {
                (Some(e), found) if e != found => Err(self.unfit(sc, pos, format!("{what} should be {e}, but is {found}"), &format!("nothing is converted by itself; write convert(…, to={e})"))),
                _ => Ok(()),
            },
            (Val::Tensor(a), Val::Tensor(b)) => Err(self.fail(sc, pos, format!("{what} should be {}, but is {}", shape(&a.axes), shape(&b.axes)))),
            (Val::Group(a), Val::Group(b)) => a.iter().try_for_each(|(n, x)| match b.iter().find(|y| y.0 == *n) {
                Some(y) => self.fits(x, &y.1, pos, &format!("{what}.{n}"), sc),
                None => Err(self.fail(sc, pos, format!("{what} should have a weight {n}, but has {}", some(b.iter().map(|x| x.0.as_str()))))),
            }),
            (Val::Group(_), _) => Err(self.fail(sc, pos, format!("{what} should be a group of weights, but is a tensor"))),
            _ => Err(self.fail(sc, pos, format!("{what} should be a tensor, but is a group of weights"))),
        }
    }

    // ---------------- values ----------------

    /// Makes a value. `label` is what to call it if it has no name of its own.
    #[allow(clippy::too_many_arguments, reason = "a value has this many properties")]
    fn make(&mut self, b: &mut Body, sc: &Scope, wish: Option<Wish>, label: &str, pos: Pos, made: Made, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Val> {
        Ok(self.make_all(b, sc, wish, label, pos, vec![made], reads, make)?.remove(0))
    }
    #[allow(clippy::too_many_arguments, reason = "a value has this many properties")]
    fn make_all(&mut self, b: &mut Body, sc: &Scope, wish: Option<Wish>, label: &str, pos: Pos, outputs: Vec<Made>, reads: Vec<usize>, make: impl Fn(&[String], &[String]) -> Compute + 'static) -> Res<Vec<Val>> {
        if outputs.iter().any(|(a, _)| a.len() > MAX_AXES) {
            return Err(self.fail(sc, pos, format!("a value can have at most {MAX_AXES} axes")));
        }
        let wish = wish.unwrap_or_else(|| Wish { name: format!("{}{}{label}", sc.prefix, sc.line), claim: Claim::Made });
        // long names and shapes take memory
        self.spend(outputs.iter().map(|(a, _)| a.len() / 4 + wish.name.len() / 64).sum(), sc, pos)?;
        let first = b.values.len();
        b.values.extend(outputs.iter().map(|(axes, elem)| Slot { wish: wish.clone(), pos, axes: axes.clone(), elem: elem.clone(), used: false, named: false }));
        b.steps.push(Draft { outputs: (first..b.values.len()).collect(), reads, make: Box::new(make), layers: sc.layers.clone(), site: sc.site(pos) });
        Ok(outputs.into_iter().enumerate().map(|(n, (axes, elem))| Val::Tensor(Tensor { id: first + n, axes, elem: Some(elem), weight: None, parts: vec![] })).collect())
    }
    /// Notes that a value is read as it is.
    fn whole(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, pos: Pos) -> Res<()> {
        if let Some((axis, (from, to))) = t.parts.first() {
            let p = Problem::error(pos, format!("this weight has only {axis} {from} to {to}")).help(format!("use it in repeat … over {axis}[{from}..{to}]"));
            return Err(self.report(p, &sc.calls));
        }
        b.values[t.id].used = true;
        if let Some(i) = b.input_of.get(&t.id) {
            b.inputs[*i].whole = true;
        }
        Ok(())
    }
    /// One entry of an axis of an input, as an input of its own.
    fn entry(&mut self, sc: &Scope, b: &mut Body, t: &Tensor, axis: &str, n: usize, pos: Pos) -> Res<Tensor> {
        self.can_divide(sc, pos, t, axis)?;
        let Some(&i) = b.input_of.get(&t.id) else {
            if let Some(w) = b.inputs.iter().find(|w| w.entries.values().any(|id| *id == t.id)) {
                let message = format!("{} is divided along two different axes, {} and {axis}", w.path, w.axis.as_deref().unwrap_or_default());
                return Err(self.fail(sc, pos, message));
            }
            return Err(self.fail(sc, pos, format!("a computed value with the axis {axis} cannot be divided among the layers yet. Only inputs can")));
        };
        let w = &mut b.inputs[i];
        if let Some(a) = w.axis.as_ref().filter(|a| *a != axis) {
            let message = format!("{} is divided along two different axes, {a} and {axis}", w.path);
            return Err(self.fail(sc, pos, message));
        }
        w.axis = Some(axis.to_string());
        let mut e = t.clone();
        e.axes.retain(|a| a != axis);
        e.parts.retain(|p| p.0 != axis);
        e.id = *w.entries.entry(n).or_insert(b.values.len());
        b.values[t.id].used = true;
        if e.id == b.values.len() {
            let wish = Wish { name: format!("{}_l{n}", b.values[t.id].wish.name), claim: Claim::Input };
            b.values.push(Slot { wish, pos: b.values[t.id].pos, axes: e.axes.clone(), elem: t.stored().clone(), used: false, named: false });
        }
        Ok(e)
    }

    /// The next part, which has to be one value.
    fn next(&mut self, e: &Expr, from: &mut Parts, sc: &Scope) -> Res<Val> {
        let mut all = from.next().unwrap_or(Err(Reported))?;
        if all.len() == 1 { Ok(all.remove(0)) } else { Err(self.fail(sc, e.pos, format!("one value is needed here, but this has {}", all.len()))) }
    }
    /// The next part, which has to be one tensor that is read as it is.
    fn one(&mut self, e: &Expr, from: &mut Parts, b: &mut Body, sc: &Scope) -> Res<Tensor> {
        match self.next(e, from, sc)? {
            Val::Tensor(t) => {
                self.whole(sc, b, &t, e.pos)?;
                Ok(t)
            }
            Val::Group(g) => Err(self.fail(sc, e.pos, format!("a tensor is needed here, but this is a group of weights: {}", some(g.iter().map(|x| x.0.as_str()))))),
            Val::Stacked(..) => Err(self.fail(sc, e.pos, "a tensor is needed here, but this is one value per layer. Select one with [layer=number]")),
            Val::Unknown => Err(Reported),
        }
    }
    fn two(&mut self, a: &Expr, c: &Expr, from: &mut Parts, b: &mut Body, sc: &Scope) -> Res<(Tensor, Tensor)> {
        let (x, y) = (self.one(a, from, b, sc), self.one(c, from, b, sc));
        Ok((x?, y?))
    }
    /// The next parts, as arguments of a call.
    fn arguments(&mut self, args: &[Expr], from: &mut Parts, sc: &Scope) -> Res<Vec<Val>> {
        let all: Vec<Res<Val>> = args.iter().map(|a| self.next(a, from, sc)).collect();
        all.into_iter().collect()
    }

    fn eval(&mut self, e: &'a Expr, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        self.spend(1, sc, e.pos)?;
        if self.depth == MAX_DEPTH {
            let p = Problem::error(e.pos, format!("expressions and calls are nested more than {MAX_DEPTH} deep")).help("give a part a name on a line of its own");
            return Err(self.report(p, &sc.calls));
        }
        self.depth += 1;
        // all of them, so that mistakes in each are found
        let from = self.parts(parts(e), b, sc);
        let r = self.apply(e, from, b, sc, wish);
        self.depth -= 1;
        r
    }
    fn parts(&mut self, all: Vec<&'a Expr>, b: &mut Body, sc: &Scope) -> Parts {
        let all: Vec<Res<Vec<Val>>> = all.into_iter().map(|e| self.eval(e, b, sc, None)).collect();
        all.into_iter()
    }
    /// Evaluates an expression whose parts are evaluated. This is not in `eval`, to need little of the stack for each
    /// expression in an expression.
    fn apply(&mut self, e: &'a Expr, mut from: Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        let from = &mut from;
        let v = match &e.kind {
            ExprKind::Path(p) => self.path(p, sc)?,
            ExprKind::Contract { left, right, over } => self.contract(e, left, right, over, from, b, sc, wish)?,
            ExprKind::Mul(x, y) => self.matching(e, x, y, true, from, b, sc, wish)?,
            ExprKind::Add(x, y) => self.matching(e, x, y, false, from, b, sc, wish)?,
            ExprKind::Unflatten { value, from: old, to } => self.unflatten(e, value, old, to, from, b, sc, wish)?,
            ExprKind::Flatten { value, from: old, to } => self.flatten(e, value, old, to, from, b, sc, wish)?,
            ExprKind::Convert { value, to } => self.convert(e, value, to, from, b, sc, wish)?,
            ExprKind::Rename { value, from: old, to, only } => self.rename(e, value, old, to, only, from, b, sc, wish)?,
            ExprKind::Entry { value, axis, index } => self.select(e, value, axis, *index, from, b, sc, wish)?,
            ExprKind::Lookup { table, axis, ids } => {
                let (t, i) = (self.arguments(std::slice::from_ref(table), from, sc), self.one(ids, from, b, sc));
                let (t, i) = (t?.remove(0), i?);
                self.lookup(e, &t, axis.as_ref(), &i, b, sc, wish)?
            }
            ExprKind::Update { table, axis, ids, value } => self.update(e, table, axis.as_ref(), ids, value, from, b, sc, wish)?,
            ExprKind::Call { function, args, named } => return self.call(function, args, named, from, b, sc, wish),
            ExprKind::Repeat { function, layers, carried, rest, named } => return self.repeat(e.pos, function, layers, carried, rest, named, from, b, sc, wish, false),
        };
        Ok(vec![v])
    }

    fn path(&mut self, p: &[Ident], sc: &Scope) -> Res<Val> {
        let Some(first) = p.first() else { return Err(self.fail(sc, Pos::NONE, "an empty name")) };
        let Some(mut v) = sc.vars.get(first.as_str()) else {
            let mut q = Problem::error(first.pos, format!("there is no value {first}"));
            if self.functions.contains_key(first.as_str()) {
                q = q.help(format!("{first} is a function; call it as {first}(…)"));
            } else if let Some(n) = near(first.as_str(), sc.vars.keys().map(|k| k.as_str()).collect::<std::collections::BTreeSet<_>>().into_iter()) {
                q = q.help(format!("did you mean {n}?"));
            }
            return Err(self.report(q, &sc.calls));
        };
        for (i, k) in p.iter().enumerate().skip(1) {
            let so_far = || crate::print::join(&p[..i], ".");
            let fields = match v {
                Val::Group(g) => g,
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(sc, k.pos, format!("{} is not a group of weights, so it has no {k}", so_far()))),
            };
            let Some(f) = fields.iter().find(|f| f.0 == k.as_str()) else {
                let names = || fields.iter().map(|f| f.0.as_str());
                return Err(self.unknown(&sc.calls, k.pos, format!("{} has no weight {k}. It has {}", so_far(), some(names())), k.as_str(), names()));
            };
            v = &f.1;
        }
        if let Val::Unknown = v { Err(Reported) } else { Ok(v.clone()) }
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn contract(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, over: &[Ident], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (x, y) = self.two(left, right, from, b, sc)?;
        let mut names: Vec<String> = vec![];
        for o in over {
            for (t, side) in [(&x, "the left side"), (&y, "the right side")] {
                if !t.axes.contains(&sc.axis(o)) {
                    return Err(self.no_axis(sc, o, side, &t.axes));
                }
            }
            if names.contains(&sc.axis(o)) {
                return Err(self.fail(sc, o.pos, format!("the axis {o} is summed over twice")));
            }
            names.push(sc.axis(o));
        }
        let mut axes: Vec<String> = x.axes.iter().filter(|a| !names.contains(a)).cloned().collect();
        let more: Vec<String> = y.axes.iter().filter(|a| !names.contains(a) && !axes.contains(a)).cloned().collect();
        axes.extend(more);
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        let label = y.weight.as_deref().or(x.weight.as_deref()).unwrap_or("dot");
        self.make(b, sc, wish, label, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| Compute::Contract { left: r[0].clone(), right: r[1].clone(), over: names.clone() })
    }

    /// `*` and `+`
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn matching(&mut self, e: &Expr, left: &'a Expr, right: &'a Expr, mul: bool, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (x, y) = self.two(left, right, from, b, sc)?;
        let within = |p: &Tensor, q: &Tensor| p.axes.iter().all(|a| q.axes.contains(a));
        let sign = if mul { '*' } else { '+' };
        if !within(&x, &y) && !within(&y, &x) {
            let mut p = Problem::error(e.pos, format!("{sign} needs one side to have all axes of the other. Left is {}, right is {}", shape(&x.axes), shape(&y.axes)));
            let both: Vec<&str> = x.axes.iter().filter(|a| y.axes.contains(a)).map(|a| a.as_str()).collect();
            if mul && !both.is_empty() {
                p = p.help(format!("to multiply matrices, write *[{}]", both.join(", ")));
            }
            return Err(self.report(p, &sc.calls));
        }
        let mut axes = x.axes.clone();
        axes.extend(y.axes.iter().filter(|a| !x.axes.contains(a)).cloned());
        let elem = self.computed(sc, e.pos, &[&x, &y])?;
        self.make(b, sc, wish, if mul { "mul" } else { "add" }, e.pos, (axes, elem), vec![x.id, y.id], move |_, r| {
            if mul { Compute::Mul(r[0].clone(), r[1].clone()) } else { Compute::Add(r[0].clone(), r[1].clone()) }
        })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn convert(&mut self, e: &Expr, value: &Expr, to: &Elem, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = self.one(value, from, b, sc)?;
        let stored = self.elem(to, sc)?;
        self.can_store(&stored, &t.axes, "the value", to.dtype.pos, sc)?;
        let elem = stored.clone();
        self.make(b, sc, wish, to.dtype.as_str(), e.pos, (t.axes.clone(), stored), vec![t.id], move |_, r| Compute::Convert { input: r[0].clone(), to: elem.clone() })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn rename(&mut self, e: &Expr, value: &Expr, axis: &Ident, to: &Ident, only: &Condition, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = self.one(value, from, b, sc)?;
        let (old, new) = (sc.axis(axis), sc.axis(to));
        if !t.axes.contains(&old) {
            return Err(self.no_axis(sc, axis, "the value", &t.axes));
        }
        if t.axes.contains(&new) {
            return Err(self.fail(sc, to.pos, format!("the value has an axis {new} already: {}", shape(&t.axes))));
        }
        match (self.bounds.get(&old).copied(), self.known(&new)) {
            (Some(max), false) => drop(self.bounds.insert(new.clone(), max)),
            (before, _) if before != self.bounds.get(&new).copied() && self.known(&old) && self.known(&new) => {
                let (was, is) = (self.said(&old), self.said(&new));
                let p = Problem::error(to.pos, format!("{old} has the size {was}, so it cannot be renamed to {new}, which has the size {is}"));
                return Err(self.report(p.help("give both the same size or the same upper bound, or use another name"), &sc.calls));
            }
            _ => {}
        }
        match (self.sizes.get(&old).copied(), self.sizes.get(&new).copied()) {
            (Some(n), Some(m)) if n != m => {
                let p = Problem::error(to.pos, format!("{old} has the size {n}, so it cannot be renamed to {new}, which has the size {m}"));
                return Err(self.report(p.help(format!("use another name, or say it in the call: {}(…, {to}=<another axis>)", sc.calls.last().map_or("f", |c| &c.0))), &sc.calls));
            }
            (Some(n), None) if !self.symbolic.contains(&new) => drop(self.sizes.insert(new.clone(), n)),
            _ => {}
        }
        let mut reads = vec![t.id];
        let until = match &only.until {
            None => None,
            Some(Bound::Axis(a)) => {
                let a_here = sc.axis(a);
                if a_here != old && !self.known(&a_here) {
                    return Err(self.unknown(&sc.calls, a.pos, format!("there is no axis {a}"), &a_here, t.axes.iter().map(|x| x.as_str())));
                }
                Some((a_here, false))
            }
            Some(Bound::Entry { value, axis }) => {
                let Val::Tensor(v) = self.path(std::slice::from_ref(value), sc)? else { return Err(self.fail(sc, value.pos, format!("{value} is not a tensor"))) };
                if v.axes != [sc.axis(axis)] {
                    return Err(self.fail(sc, axis.pos, format!("{value}[{axis}] has to be one number, but {value} is {}", shape(&v.axes))));
                }
                self.whole(sc, b, &v, value.pos)?;
                reads.push(v.id);
                Some((sc.axis(axis), true))
            }
        };
        if let Some(s) = only.same.as_ref().filter(|s| self.has_dims && !self.known(&sc.axis(s))) {
            return Err(self.fail(sc, s.pos, format!("there is no axis {s} in a dim line")));
        }
        let same = only.same.as_ref().map(|s| sc.axis(s));
        let axes = t.axes.iter().map(|a| if *a == old { new.clone() } else { a.clone() }).collect();
        let mut elem = t.stored().clone();
        elem.along.iter_mut().filter(|a| a.as_str() == old).for_each(|a| *a = Name::new(&new).expect("the names of axes are names in the IR too"));
        self.make(b, sc, wish, &new.clone(), e.pos, (axes, elem), reads, move |_, r| Compute::Rename {
            input: r[0].clone(),
            from: old.clone(),
            to: new.clone(),
            until: until.clone().map(|(axis, entry)| if entry { Until::Entry { value: r[1].clone(), axis } } else { Until::Axis(axis) }),
            same: same.clone(),
        })
    }

    /// `x[layer=3]`
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn select(&mut self, e: &Expr, value: &'a Expr, axis: &Ident, n: usize, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let a = sc.axis(axis);
        let v = self.arguments(std::slice::from_ref(value), from, sc)?.remove(0);
        if let Some(size) = self.sizes.get(&a).filter(|size| n >= **size) {
            let message = format!("{a} has the entries 0 to {}, so there is no {n}", size - 1);
            return Err(self.fail(sc, axis.pos, message));
        }
        match &v {
            Val::Tensor(t) => {
                if !t.axes.contains(&a) {
                    return Err(self.no_axis(sc, axis, "the value", &t.axes));
                }
                self.not_bounded(sc, axis, &a, "read at one entry")?;
                self.can_divide(sc, axis.pos, t, &a)?;
                self.whole(sc, b, t, e.pos)?;
                let axes = t.axes.iter().filter(|x| **x != a).cloned().collect();
                self.make(b, sc, wish, "at", e.pos, (axes, t.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: n })
            }
            // weights of one layer: each tensor is an input of its own
            Val::Group(_) => map(&v, "", &mut |path, t| {
                if !t.axes.contains(&a) {
                    return Err(self.fail(sc, axis.pos, format!("the weight {} has no axis {a}: {}", path.trim_start_matches('.'), shape(&t.axes))));
                }
                if let Some((_, (from, to))) = t.parts.iter().find(|p| p.0 == a && (n < p.1.0 || n > p.1.1)) {
                    return Err(self.fail(sc, axis.pos, format!("these weights have only {a} {from} to {to}")));
                }
                self.entry(sc, b, t, &a, n, axis.pos)
            }),
            Val::Stacked(first, all) => match n.checked_sub(*first).and_then(|k| all.get(k)) {
                Some(Val::Unknown) => Err(Reported),
                Some(v) => Ok(v.clone()),
                None => Err(self.fail(sc, axis.pos, format!("there are only the layers {first} to {}", first + all.len() - 1))),
            },
            Val::Unknown => Err(Reported),
        }
    }

    /// Of a group, in each of its tensors.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn lookup(&mut self, e: &Expr, v: &Val, axis: Option<&Ident>, ids: &Tensor, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let t = match v {
            Val::Tensor(t) => t,
            Val::Group(g) => {
                let all = g.iter().map(|(n, v)| Ok((n.clone(), self.lookup(e, v, axis, ids, b, sc, None)?))).collect::<Res<_>>()?;
                return Ok(Val::Group(Rc::new(all)));
            }
            Val::Stacked(..) => return Err(self.fail(sc, e.pos, "this is one value per layer. Select one with [layer=number]")),
            Val::Unknown => return Err(Reported),
        };
        self.whole(sc, b, t, e.pos)?;
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to look up is missing. It is taken to be {first}: write [{first}=…]"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes cannot be looked up")),
        };
        let rest: Vec<String> = t.axes.iter().filter(|x| **x != a).cloned().collect();
        if let Some(x) = rest.iter().find(|x| ids.axes.contains(x)) {
            return Err(self.fail(sc, e.pos, format!("the table {} and the numbers {} both have the axis {x}", shape(&t.axes), shape(&ids.axes))));
        }
        if b.input_of.contains_key(&t.id) {
            // readers of the flat text may take the first axis of a table to be the one that is looked up
            b.values[t.id].axes.sort_by_key(|x| *x != a);
        }
        self.positions(sc, e.pos, ids, &a)?;
        let elem = self.computed(sc, e.pos, &[t])?;
        let axes = ids.axes.iter().cloned().chain(rest).collect();
        let v = self.make(b, sc, wish, t.weight.as_deref().unwrap_or("lookup"), e.pos, (axes, elem), vec![t.id, ids.id], move |_, r| Compute::Lookup { table: r[0].clone(), axis: a.clone(), ids: r[1].clone() })?;
        // weights that were looked up are still called by their name
        Ok(if let Val::Tensor(x) = v { Val::Tensor(Tensor { weight: t.weight.clone(), ..x }) } else { v })
    }

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn update(&mut self, e: &Expr, table: &'a Expr, axis: Option<&Ident>, ids: &'a Expr, value: &'a Expr, from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Val> {
        let (t, i, v) = (self.one(table, from, b, sc), self.one(ids, from, b, sc), self.one(value, from, b, sc));
        let (t, i, v) = (t?, i?, v?);
        let a = match (axis, t.axes.first()) {
            (Some(a), _) if t.axes.contains(&sc.axis(a)) => sc.axis(a),
            (Some(a), _) => return Err(self.no_axis(sc, a, "the table", &t.axes)),
            (None, Some(first)) => {
                self.warn(e.pos, format!("the axis to write along is missing. It is taken to be {first}: write [{first}=… <- …]"));
                first.clone()
            }
            (None, None) => return Err(self.fail(sc, e.pos, "a value without axes has no entries to replace")),
        };
        let want: Vec<String> = i.axes.iter().chain(t.axes.iter().filter(|x| **x != a)).cloned().collect();
        if !same_axes(&want, &v.axes) {
            return Err(self.fail(sc, value.pos, format!("the entries to write should be {}, but are {}", shape(&want), shape(&v.axes))));
        }
        self.positions(sc, ids.pos, &i, &a)?;
        let elem = self.computed(sc, e.pos, &[&t, &v])?;
        if elem != *t.stored() {
            return Err(self.unfit(sc, e.pos, format!("the table is {} and the entries to write are {elem}", t.stored()), &format!("write convert(…, to={elem}) for the table")));
        }
        self.make(b, sc, wish, "update", e.pos, (t.axes.clone(), elem), vec![t.id, i.id, v.id], move |_, r| Compute::Update { table: r[0].clone(), axis: a.clone(), ids: r[1].clone(), value: r[2].clone() })
    }

    // ---------------- calls ----------------

    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn call(&mut self, name: &'a Ident, args: &'a [Expr], named: &[Named], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        if let Some(g) = self.functions.get(name.as_str()).copied() {
            self.can_call(g, name.pos, args.len(), sc)?;
            let args = self.arguments(args, from, sc)?;
            let axes = self.bind(g, name.pos, named, sc)?;
            let base = format!("{}{name}", sc.prefix);
            let n = b.prefixes.entry(base.clone()).and_modify(|n| *n += 1).or_insert(1);
            let base = if *n == 1 { base } else { format!("{base}_{n}") };
            let wish = wish.or(Some(Wish { name: base.clone(), claim: Claim::Called }));
            let inner = self.inside(g, name.pos, args, axes, base + "_", sc)?;
            return self.body(g, b, inner, wish);
        }
        let Some(op) = ops::find(name.as_str()) else {
            let all: Vec<&str> = self.functions.keys().copied().chain(ops::all().iter().map(|o| o.name)).collect();
            let message = format!("there is no function or operation {name}");
            if near(name.as_str(), all.iter().copied()).is_none() {
                let p = Problem::error(name.pos, message).help(format!("the operations are {}", some(ops::all().iter().map(|o| o.name))));
                return Err(self.report(p, &sc.calls));
            }
            return Err(self.unknown(&sc.calls, name.pos, message, name.as_str(), all.into_iter()));
        };
        let [arg] = args else {
            return Err(self.fail(sc, name.pos, format!("{name} takes one value, but gets {}. It is called as {}", args.len(), op.usage())));
        };
        let t = self.one(arg, from, b, sc)?;
        let (mut axis, mut new_axis, mut decimal) = (None, None, None);
        for n in named {
            let (is_axis, is_new) = (Some(n.name.as_str()) == op.axis, Some(n.name.as_str()) == op.new_axis);
            let is_decimal = op.decimal.is_some_and(|(k, _)| k == n.name.as_str());
            match &n.value {
                NamedValue::Axis(a) if is_axis && axis.is_none() => {
                    if !t.axes.contains(&sc.axis(a)) {
                        return Err(self.no_axis(sc, a, "the value", &t.axes));
                    }
                    axis = Some(sc.axis(a));
                }
                NamedValue::NewAxis { axis: new, size } if is_new && new_axis.is_none() => {
                    let a = sc.axis(new);
                    self.size(new, &a, *size)?;
                    new_axis = Some((a, *size, new.pos));
                }
                NamedValue::Decimal(d) if is_decimal && decimal.is_none() => decimal = Some(*d),
                NamedValue::Axis(a) if is_decimal => {
                    return Err(self.fail(sc, a.pos, format!("{} has to be a number that is at least 0, such as 1e-5, not {a}", n.name)));
                }
                _ => return Err(self.fail(sc, n.name.pos, format!("{name} does not take {n}. It is called as {}", op.usage()))),
            }
        }
        if axis.is_some() != op.axis.is_some() || new_axis.is_some() != op.new_axis.is_some() {
            let p = Problem::error(name.pos, format!("{name} needs more: {}. The value is {}", op.usage(), shape(&t.axes)));
            return Err(self.report(p, &sc.calls));
        }
        let mut axes = t.axes.clone();
        if let (Some(a), Some((new, _, pos))) = (&axis, &new_axis) {
            if t.axes.contains(new) {
                return Err(self.fail(sc, *pos, format!("the value has an axis {new} already: {}", shape(&t.axes))));
            }
            axes.iter_mut().filter(|x| *x == a).for_each(|x| x.clone_from(new));
        }
        let new_axis = new_axis.map(|(a, n, _)| (a, n));
        let decimal = op.decimal.map(|(k, usual)| (k.to_string(), decimal.unwrap_or(usual)));
        let elem = self.computed(sc, name.pos, &[&t])?;
        let mut made = vec![(axes, elem); op.results];
        made.last_mut().into_iter().filter(|_| op.positions).for_each(|m| m.1 = dtype::i32());
        let name_ = name.to_string();
        self.make_all(b, sc, wish, name.as_str(), name.pos, made, vec![t.id], move |_, r| Compute::Op { name: name_.clone(), input: r[0].clone(), axis: axis.clone(), new_axis: new_axis.clone(), decimal: decimal.clone() })
    }

    /// Checks a call before its arguments are looked at.
    fn can_call(&mut self, g: &Function, pos: Pos, given: usize, sc: &Scope) -> Res<()> {
        if sc.calls.iter().any(|c| c.0 == g.name.as_str()) {
            let path: Vec<&str> = sc.calls.iter().map(|c| c.0.as_str()).chain([g.name.as_str()]).collect();
            let p = Problem::error(pos, format!("a function calls itself: {}", path.join(" -> "))).help("use repeat for layers");
            return Err(self.report(p, &sc.calls));
        }
        if sc.calls.len() > MAX_CALLS {
            return Err(self.fail(sc, pos, format!("calls are nested more than {MAX_CALLS} deep")));
        }
        if g.inputs.len() != given {
            return Err(self.fail(sc, pos, format!("{} takes {} ({}), but gets {given}", g.name, g.inputs.len(), some(g.inputs.iter().map(|x| x.name.as_str())))));
        }
        Ok(())
    }

    /// The scope inside of a call.
    fn inside(&mut self, g: &Function, pos: Pos, args: Vec<Val>, axes: Rc<HashMap<String, String>>, prefix: String, sc: &Scope) -> Res<Scope> {
        let mut calls = sc.calls.clone();
        calls.push((g.name.to_string(), pos));
        let led = led(&calls).collect();
        let mut inner = Scope { vars: HashMap::new(), prefix, line: String::new(), axes, calls, led, called: true, layers: sc.layers.clone() };
        for (x, v) in g.inputs.iter().zip(args) {
            if let Some(t) = &x.ty {
                let want = self.val(t, &inner, 0)?;
                self.fits(&want, &v, pos, &format!("the input {} of {}", x.name, g.name), sc)?;
            }
            inner.vars.insert(x.name.to_string(), v);
        }
        Ok(inner)
    }

    /// `ffn=wide` in a call: how the axes of the function are called here.
    fn bind(&mut self, g: &Function, pos: Pos, named: &[Named], sc: &Scope) -> Res<Rc<HashMap<String, String>>> {
        if named.is_empty() {
            return Ok(sc.axes.clone());
        }
        let mut used = std::collections::BTreeSet::new();
        let mut todo = vec![g];
        let mut seen = HashSet::new();
        while let Some(g) = todo.pop() {
            if seen.insert(g.name.as_str()) {
                self.axes_of(g, &mut used);
                todo.extend(calls(g).into_iter().filter_map(|c| self.functions.get(c).copied()));
            }
        }
        self.spend(seen.len(), sc, pos)?;
        let mut m = (*sc.axes).clone();
        for n in named {
            let inner = n.name.as_str();
            let NamedValue::Axis(axis) = &n.value else {
                return Err(self.fail(sc, n.name.pos, format!("{n} does not make sense for the function {}. Write {inner}=<axis>", g.name)));
            };
            let outer = axis.as_str();
            if !used.contains(inner) {
                return Err(self.unknown(&sc.calls, n.name.pos, format!("{} uses no axis {inner}. It uses {}", g.name, some(used.iter().map(|x| x.as_str()))), inner, used.iter().map(|x| x.as_str())));
            }
            if inner != outer && used.contains(outer) && !named.iter().any(|x| x.name.as_str() == outer) {
                let p = Problem::error(n.name.pos, format!("{n} would mix two axes, because {} already uses {outer} for another one", g.name));
                return Err(self.report(p.help(format!("give that one another name too: {outer}=<another axis>")), &sc.calls));
            }
            m.insert(inner.to_string(), sc.axis(axis));
        }
        Ok(Rc::new(m))
    }
    /// The axes that a function itself mentions, also through the types of its inputs.
    fn axes_of(&self, g: &Function, used: &mut std::collections::BTreeSet<String>) {
        let mut add = |a: &Ident| {
            used.insert(a.to_string());
        };
        let mut types: Vec<&Type> = g.inputs.iter().filter_map(|x| x.ty.as_ref()).chain(&g.returns).collect();
        for s in &g.body {
            match &s.kind {
                StatementKind::Let { ty, .. } => types.extend(ty),
                StatementKind::Stack { axis, .. } => add(axis),
                StatementKind::Return { .. } => {}
            }
            for e in expressions(&s.kind) {
                walk(e, &mut |e| match &e.kind {
                    ExprKind::Contract { over, .. } => over.iter().for_each(&mut add),
                    ExprKind::Unflatten { from, to, .. } => to.iter().map(|a| &a.axis).chain([from]).for_each(&mut add),
                    ExprKind::Flatten { from, to, .. } => from.iter().chain([to]).for_each(&mut add),
                    ExprKind::Convert { to: Elem { along: Some(a), .. }, .. } => add(a),
                    ExprKind::Rename { from, to, .. } => [from, to].into_iter().for_each(&mut add),
                    ExprKind::Entry { axis, .. } | ExprKind::Lookup { axis: Some(axis), .. } | ExprKind::Update { axis: Some(axis), .. } => add(axis),
                    ExprKind::Call { named, .. } => named.iter().filter_map(|n| n.axis()).for_each(&mut add),
                    ExprKind::Repeat { layers, named, .. } => named.iter().filter_map(|n| n.axis()).chain([&layers.axis]).for_each(&mut add),
                    _ => {}
                });
            }
        }
        let mut seen = HashSet::new();
        while let Some(t) = types.pop() {
            match t {
                Type::Shape(_, axes, elem) => axes.iter().map(|a| &a.axis).chain(elem.iter().filter_map(|e| e.along.as_ref())).for_each(&mut add),
                Type::Params { name, axes, elem, over } => {
                    axes.iter().map(|(_, b)| b).chain(elem.iter().filter_map(|e| e.along.as_ref())).chain(over.iter().map(|l| &l.axis)).for_each(&mut add);
                    if let Some(p) = self.groups.get(name.as_str()).filter(|_| seen.insert(name.as_str())) {
                        types.extend(p.fields.iter().map(|f| &f.ty));
                    }
                }
            }
        }
    }

    /// Calls a function for every layer. `stacked`: the result has all layers, as `shift` in older files says.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn repeat(&mut self, pos: Pos, function: &Ident, layers: &Layers, carried: &'a [Expr], rest: &'a [Expr], named: &[Named], from: &mut Parts, b: &mut Body, sc: &Scope, wish: Option<Wish>, stacked: bool) -> Res<Vec<Val>> {
        let Some(g) = self.functions.get(function.as_str()).copied() else {
            let all: Vec<&str> = self.functions.keys().copied().collect();
            return Err(self.unknown(&sc.calls, function.pos, format!("there is no function {function} to repeat"), function.as_str(), all.into_iter()));
        };
        self.can_call(g, function.pos, carried.len() + rest.len(), sc)?;
        let axis = sc.axis(&layers.axis);
        let (first_layer, to) = self.range(layers, sc)?;
        let axes = self.bind(g, function.pos, named, sc)?;
        let (cur, others) = (self.arguments(carried, from, sc), self.arguments(rest, from, sc));
        let (mut cur, others) = (cur?, others?);
        for (v, e) in cur.iter().zip(carried) {
            match v {
                Val::Tensor(t) if t.axes.contains(&axis) => return Err(self.fail(sc, e.pos, format!("a value that goes from layer to layer cannot have the axis {axis}: {}", shape(&t.axes)))),
                Val::Tensor(_) => {}
                Val::Unknown => return Err(Reported),
                _ => {
                    let p = Problem::error(e.pos, "only tensors go from layer to layer").help("write a ; before the first value that is the same for all layers");
                    return Err(self.report(p, &sc.calls));
                }
            }
        }
        let from = first_layer;
        for (v, e) in others.iter().zip(rest) {
            let mut all = vec![];
            leaves(v, "", &mut |_, t| all.push(t.clone()));
            all.iter().try_for_each(|t| self.can_divide(sc, e.pos, t, &axis))?;
        }
        // each layer needs its own entry of everything with this axis
        let mut plain = true;
        for (v, e) in others.iter().zip(rest) {
            let mut missing = None;
            leaves(v, "", &mut |_, t| {
                let part = t.parts.iter().find(|p| p.0 == axis).map(|p| p.1);
                missing = missing.or(part.filter(|p| from < p.0 || to > p.1));
                plain &= t.parts.is_empty() && (!t.axes.contains(&axis) || b.input_of.contains_key(&t.id));
            });
            if let Some((a, z)) = missing {
                return Err(self.fail(sc, e.pos, format!("this has only {axis} {a} to {z}, but the layers are {from} to {to}")));
            }
            if let Val::Stacked(first, all) = v {
                plain = false;
                if from < *first || to >= first + all.len() {
                    return Err(self.fail(sc, e.pos, format!("this has only the layers {first} to {}, but the layers are {from} to {to}", first + all.len() - 1)));
                }
            }
        }
        let returns = g.body.iter().find_map(|s| if let StatementKind::Return { values, .. } = &s.kind { Some(values.len()) } else { None });
        let full = self.sizes.get(&axis) == Some(&(to - from + 1));
        let keep = !self.options.unroll && !b.repeated && full && plain && cur.len() == 1 && returns == Some(1);
        let base = wish.unwrap_or_else(|| Wish { name: format!("{}{function}", sc.prefix), claim: Claim::Called });
        if keep {
            return self.keep(pos, g, function.pos, &axis, to, &cur[0], &others, axes, b, sc, base, stacked);
        }
        let mut weights = 1;
        others.iter().for_each(|v| leaves(v, "", &mut |_, _| weights += 1));
        let (mut results, mut extra): (Vec<Val>, Vec<Vec<Val>>) = (vec![], vec![]);
        for l in from..=to {
            self.spend(weights, sc, pos)?;
            let mut args = cur.clone();
            for v in &others {
                args.push(match v {
                    Val::Stacked(first, all) => all[l - first].clone(),
                    v => map(v, "", &mut |_, t| if t.axes.contains(&axis) { self.entry(sc, b, t, &axis, l, pos) } else { Ok(t.clone()) })?,
                });
            }
            let prefix = format!("{}{function}_l{l}", sc.prefix);
            let n = b.prefixes.entry(prefix.clone()).and_modify(|n| *n += 1).or_insert(1);
            let prefix = if *n == 1 { prefix } else { format!("{prefix}_{n}") };
            let wish = Wish { name: prefix.clone(), claim: Claim::Called };
            let mut inner = self.inside(g, function.pos, args, axes.clone(), prefix + "_", sc)?;
            inner.layers.push((axis.clone(), l));
            let mut r = self.body(g, b, inner, Some(wish))?;
            if r.len() < cur.len() {
                return Err(self.fail(sc, pos, format!("{function} returns {}, but {} go from layer to layer", r.len(), cur.len())));
            }
            let more = r.split_off(cur.len());
            for (want, v) in cur.iter().zip(&r) {
                self.fits(want, v, pos, &format!("what {function} returns for the next layer"), sc)?;
            }
            extra.push(more);
            results.extend(r.first().cloned());
            cur = r;
        }
        if stacked {
            return Ok(vec![Val::Stacked(from, Rc::new(results))]);
        }
        for k in 0..extra[0].len() {
            cur.push(Val::Stacked(from, Rc::new(extra.iter().map(|v| v[k].clone()).collect())));
        }
        Ok(cur)
    }

    /// A repeated function that stays a function.
    #[allow(clippy::too_many_arguments, reason = "the parts of the expression")]
    fn keep(&mut self, pos: Pos, g: &'a Function, called: Pos, axis: &str, last: usize, first: &Val, others: &[Val], axes: Rc<HashMap<String, String>>, b: &mut Body, sc: &Scope, wish: Wish, stacked: bool) -> Res<Vec<Val>> {
        let Val::Tensor(first) = first else { return Err(Reported) };
        self.whole(sc, b, first, pos)?;
        let mut given = vec![];
        others.iter().for_each(|v| leaves(v, "", &mut |_, t| given.push(t.clone())));
        let one_layer = |v: &Val| map(v, "", &mut |_, t| Ok(Tensor { axes: t.axes.iter().filter(|a| *a != axis).cloned().collect(), ..t.clone() }));
        let mut args = vec![Val::Tensor(first.clone())];
        for v in others {
            args.push(one_layer(v)?);
        }
        // checks the types of the inputs
        let mut inner = self.inside(g, called, args.clone(), axes, String::new(), sc)?;
        (inner.called, inner.vars) = (false, HashMap::new());
        let (name, results, parts) = self.function(g, args, inner, true)?;
        // a repeat in `g` gives its layers single entries. These are inputs of their own, so they are given one by one
        let mut reads = vec![first.id];
        for (t, parts) in given.iter().zip(&parts[1..]) {
            for part in parts {
                reads.push(match part {
                    None => {
                        self.whole(sc, b, t, pos)?;
                        t.id
                    }
                    Some((axis, n)) => self.entry(sc, b, t, axis, *n, pos)?.id,
                });
            }
        }
        let result = Val::Tensor(results.into_iter().next().ok_or(Reported)?);
        self.fits(&Val::Tensor(first.clone()), &result, pos, &format!("what {} returns for the next layer", g.name), sc)?;
        let all_axes: Vec<String> = std::iter::once(axis.to_string()).chain(first.axes.iter().cloned()).collect();
        let all_wish = if stacked { wish.clone() } else { Wish { name: format!("{}_layers", wish.name), claim: Claim::Made } };
        let a = axis.to_string();
        let all = self.make(b, sc, Some(all_wish), "", pos, (all_axes, first.stored().clone()), reads, move |_, r| Compute::Repeat { function: name.clone(), axis: a.clone(), first: r[0].clone(), args: r[1..].to_vec() })?;
        let (Val::Tensor(t), false) = (&all, stacked) else { return Ok(vec![all]) };
        self.whole(sc, b, t, pos)?;
        let a = axis.to_string();
        Ok(vec![self.make(b, sc, Some(wish), "", pos, (first.axes.clone(), first.stored().clone()), vec![t.id], move |_, r| Compute::Entry { input: r[0].clone(), axis: a.clone(), index: last })?])
    }
}
