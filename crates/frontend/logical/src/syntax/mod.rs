//! A logical file as types. The parser makes them, and so can any other front end; [`std::fmt::Display`] writes the
//! text in canonical form.

pub mod ops;
mod parse;
mod print;
pub mod reading;
mod walk;

pub(crate) use print::head;

use moonlet::{Decimal, Name, OpDef};
use std::fmt;
use std::sync::Arc;

/// Where something stands in the text, in bytes, for error messages. A front end that builds the types itself uses
/// [`Pos::NONE`]. Two positions are always equal, so that files can be compared by content.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pos(pub(crate) Option<usize>);

impl Pos {
    pub const NONE: Pos = Pos(None);
    pub fn at(byte: usize) -> Pos {
        Pos(Some(byte))
    }
    pub fn byte(self) -> Option<usize> {
        self.0
    }
}

impl PartialEq for Pos {
    fn eq(&self, _: &Pos) -> bool {
        true
    }
}

impl Eq for Pos {}

/// Words with a meaning in the grammar. They cannot be names.
pub const RESERVED: [&str; 15] = ["and", "convert", "cut", "dim", "flatten", "join", "over", "params", "rename", "repeat", "return", "same", "shift", "unflatten", "where"];

/// The longest name, in characters.
pub const MAX_NAME: usize = 128;

/// The name of an axis, value, function, group of weights or operation: a [`Name`] of the IR, but not starting with a
/// digit, at most [`MAX_NAME`] characters, and not one of the [`RESERVED`] words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ident {
    name: String,
    pub pos: Pos,
}

impl Ident {
    /// `None` if `name` is not a valid name.
    pub fn new(name: &str) -> Option<Ident> {
        let ok = name.chars().all(Name::allows)
            && name.chars().next().is_some_and(|c| !c.is_ascii_digit())
            && name.chars().count() <= MAX_NAME
            && !RESERVED.contains(&name);
        ok.then(|| Ident { name: name.to_string(), pos: Pos::NONE })
    }
    /// For names that the grammar has already checked.
    pub(crate) fn read(name: &str, at: usize) -> Ident {
        Ident { name: name.to_string(), pos: Pos::at(at) }
    }
    pub fn as_str(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for Ident {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// Comments, without the `#`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Comments {
    /// The lines above.
    pub above: Vec<String>,
    /// At the end of the line.
    pub after: Option<String>,
}

/// A whole model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct File {
    pub items: Vec<Item>,
    /// Comments after the last item.
    pub end: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub comments: Comments,
    pub kind: ItemKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemKind {
    /// `dim tok:8, hidden:4`
    Dims(Vec<Dim>),
    /// `op sort x{*, over} -> {*, over} whole over`: an operation that the functions can call, as the IR defines it.
    Op(Pos, Arc<OpDef>),
    Params(Params),
    Function(Function),
    /// A line of older files that describes how weights are stored. It is kept as it is and has no effect.
    Storage(Pos, String),
}

/// The size of an axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dim {
    pub axis: Ident,
    pub size: DimSize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimSize {
    Known(usize),
    /// `..4096`: known when the program starts, and at most 4096.
    UpTo(usize),
    /// Not a number: a text that says where the size comes from, such as `R`.
    Symbolic(String),
}

/// A named group of weights: `params Mlp:` and the lines below it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    pub name: Ident,
    pub fields: Vec<Field>,
}

/// `gate, up : {hidden, ffn}`: names that have the same type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub comments: Comments,
    pub names: Vec<Ident>,
    pub ty: Type,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    /// `{tok, hidden:4} bf16`: a tensor. The order of the axes has no meaning.
    Shape(Pos, Vec<AxisSize>, Option<Elem>),
    /// `Mlp(ffn=wide) bf16 over layer[0..3]`: weights.
    Params {
        name: Ident,
        /// `ffn=wide`: the axis `ffn` of the group is `wide` here.
        axes: Vec<(Ident, Ident)>,
        /// Of the weights in the group that do not say their own.
        elem: Option<Elem>,
        /// One such group for each entry of an axis.
        over: Option<Layers>,
    },
}

/// An element type: `bf16`, or `nvfp4(hidden)` if cells along an axis share a scale. Which ones there are is not a part of the
/// grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Elem {
    pub dtype: Ident,
    pub along: Option<Ident>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisSize {
    pub axis: Ident,
    pub size: Option<usize>,
}

/// `layer` or `layer[0..3]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layers {
    pub axis: Ident,
    /// First and last entry. Both are included. `None` means all.
    pub range: Option<(usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub name: Ident,
    pub inputs: Vec<Input>,
    /// The types of the results, if they are written down.
    pub returns: Vec<Type>,
    pub body: Vec<Statement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub name: Ident,
    /// Needed only in functions that nothing in the file calls.
    pub ty: Option<Type>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    pub comments: Comments,
    pub kind: StatementKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatementKind {
    /// `x, y = …`. A type is possible if there is only one name.
    Let { names: Vec<Ident>, ty: Option<Type>, value: Expr },
    /// `return x, y`
    Return { pos: Pos, values: Vec<Expr> },
    /// `X = block(shift(X, layer, +1, fill=x), w, …)`: the older way to write `repeat`, and the one that flat text
    /// uses. `X` has the results of all layers.
    Stack { name: Ident, function: Ident, axis: Ident, first: Expr, args: Vec<Expr> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expr {
    /// Of the operator, if there is one, otherwise of the beginning.
    pub pos: Pos,
    pub kind: ExprKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprKind {
    /// `x` or `p.attn.q`. Never empty.
    Path(Vec<Ident>),
    /// `a *[hidden] b`: multiply where the axes agree, and sum over `hidden`.
    Contract { left: Box<Expr>, right: Box<Expr>, over: Vec<Ident> },
    /// `a * b`
    Mul(Box<Expr>, Box<Expr>),
    /// `a + b`
    Add(Box<Expr>, Box<Expr>),
    /// `a - b`
    Sub(Box<Expr>, Box<Expr>),
    /// `a / b`
    Div(Box<Expr>, Box<Expr>),
    /// `0.5` or `-inf`: only next to one of the four signs above, in `sqrt(…)`, and with a value in `maximum` and `minimum`. `size(hd)` is a number too, and written as a call, and so is `inf`, which is written as a name.
    Number(Decimal),
    /// `mlp(x, p, ffn=wide)` or `softmax(x, over=t)`: a function of the file, or an operation ([`crate::ops`]).
    Call { function: Ident, args: Vec<Expr>, named: Vec<Named> },
    /// `unflatten(x, hidden -> head:4, hd)`: one axis becomes several, the first of which counts most.
    Unflatten { value: Box<Expr>, from: Ident, to: Vec<AxisSize> },
    /// `flatten(h, head, hd -> hidden)`: the other way round.
    Flatten { value: Box<Expr>, from: Vec<Ident>, to: Ident },
    /// `window(x, tok -> tok, k:4, before=3)`: for each entry of the new axis, `k` neighbouring entries of the old one.
    Window { value: Box<Expr>, from: Ident, to: Ident, by: AxisSize, reach: Reach },
    /// `cut(m, mix -> pre:4, post:4, rest)`: neighbouring parts of an axis, each a value of its own. Together they are all of it.
    Cut { value: Box<Expr>, from: Ident, to: Vec<AxisSize> },
    /// `join(near, far, win, pick -> at)`: one after the other along an axis. There is one name in `from` for every value.
    Join { values: Vec<Expr>, from: Vec<Ident>, to: Ident },
    /// `convert(x, to=bf16)`: the same values, stored with another element type.
    Convert { value: Box<Expr>, to: Elem },
    /// `rename(k, tok -> t where t <= tok)`
    Rename { value: Box<Expr>, from: Ident, to: Ident, only: Condition },
    /// `x[layer=3]`: one entry of an axis, counted from 0. `x[layer=-1]` is the last one, `-2` the one before it.
    Entry { value: Box<Expr>, axis: Ident, index: i64 },
    /// `table[vocab=ids]`. Without an axis, which older files allow, it is the first one of the table.
    Lookup { table: Box<Expr>, axis: Option<Ident>, ids: Box<Expr> },
    /// `cache[ctx=slot <- k]`: the table with some entries replaced.
    Update { table: Box<Expr>, axis: Option<Ident>, ids: Box<Expr>, value: Box<Expr> },
    /// `repeat block over layer (x ; p.layers, cos)`
    Repeat {
        function: Ident,
        layers: Layers,
        /// What a layer gets from the one before it. Never empty.
        carried: Vec<Expr>,
        /// What every layer gets; of a value with the axis of the layers, its own entry.
        rest: Vec<Expr>,
        named: Vec<Named>,
    },
}

/// Which entries of an axis the windows of `window` have: entry `k` of window `n` is entry `n * stride + k * dilation - before`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Reach {
    /// How far one window is from the next one.
    pub stride: usize,
    /// How far one entry of a window is from the next one.
    pub dilation: usize,
    /// How many entries that do not exist the windows can have before the first one, and after the last one.
    pub before: usize,
    pub after: usize,
}

impl Default for Reach {
    fn default() -> Reach {
        Reach { stride: 1, dilation: 1, before: 0, after: 0 }
    }
}

impl Reach {
    /// The words of the text, and the number that each has if it is not there.
    pub(crate) const WORDS: [(&str, usize); 4] = [("stride", 1), ("dilation", 1), ("before", 0), ("after", 0)];

    /// In the order of the words.
    pub(crate) fn numbers(&self) -> [usize; 4] {
        [self.stride, self.dilation, self.before, self.after]
    }

    pub(crate) fn number(&mut self, word: usize) -> &mut usize {
        [&mut self.stride, &mut self.dilation, &mut self.before, &mut self.after].into_iter().nth(word).expect("one of the words")
    }

    /// How many entries of the axis lie between the first and the last one of a window, with both.
    pub(crate) fn span(&self, by: usize) -> Option<usize> {
        by.checked_sub(1)?.checked_mul(self.dilation)?.checked_add(1)
    }

    /// How many windows of `by` entries fit on an axis with `size` entries. `None` if there is not even one, or a number is too large.
    pub(crate) fn windows(&self, size: usize, by: usize) -> Option<usize> {
        let all = size.checked_add(self.before)?.checked_add(self.after)?;
        // the positions are i32
        i32::try_from(all).ok()?;
        Some(all.checked_sub(self.span(by)?)? / self.stride + 1)
    }
}

/// `name=…` in a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    pub name: Ident,
    pub value: NamedValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NamedValue {
    /// `over=hidden`
    Axis(Ident),
    /// `k=best:2`
    NewAxis { axis: Ident, size: usize },
    /// `eps=1e-6`
    Decimal(Decimal),
}

impl Named {
    /// `None` if `key` is not a valid name. In contrast to an [`Ident`], it can be a word of the language: `over=t`.
    pub fn new(key: &str, value: NamedValue) -> Option<Named> {
        let name = if RESERVED.contains(&key) { Ident { name: key.to_string(), pos: Pos::NONE } } else { Ident::new(key)? };
        Some(Named { name, value })
    }
    /// The axis in the value, if there is one.
    pub fn axis(&self) -> Option<&Ident> {
        match &self.value {
            NamedValue::Axis(axis) | NamedValue::NewAxis { axis, .. } => Some(axis),
            NamedValue::Decimal(_) => None,
        }
    }
}

/// Which entries of a renamed axis can be read. By default all.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Condition {
    /// `t <= tok` or `t <= slot[tok]`
    pub until: Option<Bound>,
    /// `same req(tok, t)`: both belong to the same `req`.
    pub same: Option<Ident>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    Axis(Ident),
    /// `slot[tok]`
    Entry { value: Ident, axis: Ident },
}

impl Expr {
    pub fn new(kind: ExprKind) -> Expr {
        Expr { pos: Pos::NONE, kind }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_identifier_is_stricter_than_a_name() {
        let long = |n: usize| "é".repeat(n);
        for good in ["up_proj", "_0", &long(MAX_NAME)] {
            assert!(Ident::new(good).is_some() && Name::new(good).is_some(), "{good}");
        }
        for bad in ["0a", "repeat", &long(MAX_NAME + 1)] {
            assert!(Ident::new(bad).is_none() && Name::new(bad).is_some(), "{bad}");
        }
        assert!(Ident::new("").is_none() && Ident::new("a.b").is_none());
    }

    /// 9 entries, 3 in a window.
    #[test_case::test_case(1, 1, 0, 0 => Some(7); "without anything")]
    #[test_case::test_case(2, 1, 0, 0 => Some(4); "every second one")]
    #[test_case::test_case(3, 1, 0, 0 => Some(3); "with entries that are in no window")]
    #[test_case::test_case(1, 4, 0, 0 => Some(1); "one that is as long as the axis")]
    #[test_case::test_case(1, 5, 0, 0 => None; "too long")]
    #[test_case::test_case(1, 5, 1, 1 => Some(1); "with entries around the axis")]
    #[test_case::test_case(1, 1, i32::MAX as usize, 0 => None; "more than positions can count")]
    #[test_case::test_case(1, usize::MAX, 0, 0 => None; "a number that is too large")]
    fn how_many_windows(stride: usize, dilation: usize, before: usize, after: usize) -> Option<usize> {
        Reach { stride, dilation, before, after }.windows(9, 3)
    }

    #[test]
    fn a_key_can_be_a_word_of_the_language() {
        let key = |key| Named::new(key, NamedValue::Axis(Ident::new("t").unwrap()));
        assert_eq!(key("over").unwrap().name.as_str(), "over");
        assert!(key("axis").is_some() && key("0a").is_none());
    }
}
