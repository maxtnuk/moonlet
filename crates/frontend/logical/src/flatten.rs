//! Checking names and axes, and writing every computation on a line of its own.
//!
//! Functions are written out where they are called. Only a function that `repeat` applies to every layer stays a
//! function, as long as one value goes from layer to layer.
//!
//! Every value gets a name that depends only on the text around it: the calls that led to it, the name to the left of
//! `=`, and the weight or operation used. So a new line does not rename the others.

mod axes;
mod calls;
mod declarations;
mod functions;
mod numbers;
mod operations;
mod parts;
mod regroup;
mod values;

use crate::flat::{Compute, Flat, LineName, Site};
use crate::ops::standard;
use crate::syntax::{Elem, Expr, ExprKind, File, Function, Ident, Layers, Named, Params, Pos, StatementKind};
use moonlet::dtype::{self, DTypes, Elem as Stored};
use moonlet::near;
use moonlet::{Name, OpDef};
use crate::problem::{shape, some, Problem, MAX_PROBLEMS};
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
/// An input or weight without an element type is `f32`. A function that is called and does not say one takes what it is given; if it
/// does not work for `f32`, it is only a part of the functions that call it.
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
    /// See [`Written`].
    written: Vec<LineName>,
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

/// An expression that is being written out.
struct Work<'w> {
    /// The parts that have not been used yet.
    parts: Parts,
    /// The function that its computations go to.
    body: &'w mut Body,
    scope: &'w Scope,
    /// The name for its value. The next value that is made takes it.
    wish: Option<Wish>,
}

/// A function that is called.
struct Callee<'a> {
    function: &'a Function,
    /// Where it is called.
    pos: Pos,
    /// Axis of the function to axis here.
    axes: Rc<HashMap<String, String>>,
}

/// A `repeat` as it is written.
struct Repeat<'r> {
    pos: Pos,
    function: &'r Ident,
    layers: &'r Layers,
    carried: &'r [Expr],
    rest: &'r [Expr],
    named: &'r [Named],
    /// The result has all layers, as `shift` in older files says.
    stacked: bool,
}

struct Checker<'a> {
    file: &'a File,
    dtypes: &'a DTypes,
    /// The function that is looked at does not say all of its element types, and others call it. If the usual one does not fit, that
    /// is no mistake.
    assumed: bool,
    options: Options,
    functions: HashMap<&'a str, &'a Function>,
    /// What can be called besides them.
    operations: BTreeMap<&'a str, Arc<OpDef>>,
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
        ExprKind::Path(_) | ExprKind::Number(_) => vec![],
        ExprKind::Contract { left: a, right: b, .. } | ExprKind::Mul(a, b) | ExprKind::Div(a, b) | ExprKind::Add(a, b) | ExprKind::Sub(a, b) | ExprKind::Lookup { table: a, ids: b, .. } => vec![a, b],
        ExprKind::Call { args, .. } | ExprKind::Join { values: args, .. } => args.iter().collect(),
        ExprKind::Convert { value, .. } | ExprKind::Rename { value, .. } | ExprKind::Unflatten { value, .. } | ExprKind::Flatten { value, .. } | ExprKind::Cut { value, .. } | ExprKind::Entry { value, .. } => vec![value],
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
            operations: standard().clone(),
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
}

/// The tests of the files below use these too.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::ItemKind;
    use std::sync::LazyLock;

    pub(super) static DTYPES: LazyLock<DTypes> = LazyLock::new(DTypes::standard);

    /// Sixteen cells share a scale.
    pub(super) struct Grouped;

    impl moonlet::DType for Grouped {
        fn name(&self) -> &str {
            "grouped4"
        }
        fn bytes(&self, cells: u64) -> u64 {
            cells / 16 * 9
        }
        fn block(&self) -> usize {
            16
        }
        fn adds(&self) -> bool {
            false
        }
        fn precision(&self) -> dtype::Precision {
            dtype::Precision::Digits(2)
        }
    }

    pub(super) fn read(text: &str) -> File {
        File::parse(text).unwrap_or_else(|p| panic!("{p:?}"))
    }
    /// Knows what the file declares, and has not looked at its functions.
    pub(super) fn checker(file: &File) -> Checker<'_> {
        let mut c = Checker::new(file, Options::default(), &DTYPES);
        c.declarations();
        c
    }
    pub(super) fn messages(c: &Checker) -> Vec<String> {
        c.problems.iter().map(|p| p.message.clone()).collect()
    }
    pub(super) fn expression(text: &str) -> Expr {
        let file = read(&format!("f(x):\n  return {text}\n"));
        let ItemKind::Function(f) = &file.items[0].kind else { panic!("{text}") };
        let StatementKind::Return { values, .. } = &f.body[0].kind else { panic!("{text}") };
        values[0].clone()
    }
    pub(super) fn strings(all: &[&str]) -> Vec<String> {
        all.iter().map(|a| a.to_string()).collect()
    }
    pub(super) fn wish(name: &str, claim: Claim) -> Wish {
        Wish { name: name.into(), claim }
    }
    /// A value that something before has computed.
    pub(super) fn computed(b: &mut Body, name: &str, axes: &[&str], elem: Stored) -> Tensor {
        let (id, axes) = (b.values.len(), strings(axes));
        b.values.push(Slot { wish: wish(name, Claim::Own), pos: Pos::NONE, axes: axes.clone(), elem: elem.clone(), used: false, named: false, written: vec![] });
        Tensor { id, axes, elem: Some(elem), weight: None, parts: vec![] }
    }
    pub(super) fn input(b: &mut Body, name: &str, axes: &[&str]) -> Tensor {
        let t = computed(b, name, axes, usual());
        b.values[t.id].wish.claim = Claim::Input;
        b.input_of.insert(t.id, b.inputs.len());
        b.inputs.push(Weight { id: t.id, path: name.into(), entries: BTreeMap::new(), axis: None, whole: false });
        t
    }
    pub(super) fn ok<T>(r: Res<T>) -> T {
        r.unwrap_or_else(|Reported| panic!("there is a mistake"))
    }
    /// The names wished for, and how strongly, from the value `from` on.
    pub(super) fn wishes(b: &Body, from: usize) -> Vec<(&str, Claim)> {
        b.values[from..].iter().map(|v| (v.wish.name.as_str(), v.wish.claim)).collect()
    }

    /// Mistakes and warnings are counted apart.
    #[test]
    fn very_many_problems() {
        let file = File::default();
        let mut c = checker(&file);
        for n in 0..MAX_PROBLEMS + 1 {
            c.report(Problem::error(Pos::at(n), "mistake"), &[]);
        }
        assert_eq!(c.problems.len(), MAX_PROBLEMS);
        for n in 0..MAX_PROBLEMS + 1 {
            c.warn(Pos::at(n), "warning".into());
        }
        assert_eq!(c.problems.len(), 2 * MAX_PROBLEMS);
    }

    #[test]
    fn work_has_an_end() {
        let file = File::default();
        let mut c = checker(&file);
        let sc = c.scope("f");
        assert!(c.spend(MAX_WORK, &sc, Pos::at(1)).is_ok());
        assert!(c.spend(0, &sc, Pos::at(1)).is_ok());
        assert!(c.spend(1, &sc, Pos::at(1)).is_err());
        // it is said once
        assert!(c.spend(1, &sc, Pos::at(2)).is_err());
        assert_eq!(c.problems.len(), 1);
        assert!(c.spend(usize::MAX, &sc, Pos::at(3)).is_err());
    }
}
