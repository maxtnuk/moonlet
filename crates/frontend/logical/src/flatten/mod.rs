//! Checking names and axes, and writing every computation on a line of its own.
//!
//! Functions are written out where they are called. Only a function that `repeat` applies to every layer stays a
//! function, as long as one value goes from layer to layer.
//!
//! Every value gets a name that depends only on the text around it: the calls that led to it, the name to the left of
//! `=`, and the weight or operation used. So a new line does not rename the others.

mod axes;
mod body;
mod calls;
mod declarations;
mod elements;
mod functions;
mod numbers;
mod operations;
mod order;
mod parts;
mod regroup;
mod report;
mod stack;
mod value;
mod values;
mod window;

use crate::error::Problem;
use crate::flat::Flat;
use crate::ops::standard;
use crate::syntax::{File, Function, Params};
use moonlet::dtype::{self, DTypes, Elem as Stored};
use moonlet::OpDef;
use std::collections::{BTreeMap, HashMap, HashSet};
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
    /// Keep a layer a function also if it gives several values, or reads entries of a value that is computed. A compiler can only write
    /// such layers as one loop ([`Compute::Loop`](crate::flat::Compute::Loop)). Without this they are written out.
    pub loops: bool,
}

/// Checks a file and flattens it. The result has the functions that nothing in the file calls, those that are
/// repeated, and called ones whose inputs all have a type. The second part of the result are warnings.
///
/// An input or weight without an element type is `f32`. A function that is called and does not say one takes what it is given; if it
/// does not work for `f32`, it is only a part of the functions that call it.
///
/// All mistakes that can be found are reported, at most [`MAX_PROBLEMS`](crate::MAX_PROBLEMS). The element types are those of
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
}

/// The tests of the files below use these too.
#[cfg(test)]
mod tests {
    use super::*;
    use super::body::{Body, Claim, Slot, Weight, Wish};
    use crate::error::MAX_PROBLEMS;
    use super::value::Tensor;
    use crate::syntax::{Expr, ItemKind, Pos, StatementKind};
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
        b.inputs.push(Weight { id: t.id, path: name.into(), entries: BTreeMap::new(), order: vec![], whole: false });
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
