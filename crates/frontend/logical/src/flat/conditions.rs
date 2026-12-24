//! Conditions of renames as computations, so that a compiler needs no rule for them.
//!
//! After `k = rename(x, tok -> t where t <= tok)`, the cells of `k` that a `tok` does not see do not exist for it. Nothing has to happen
//! until a computation puts cells together along `t`. Just before that, they get the number that changes nothing: −∞ before a `softmax`
//! or an `amax`, 0 before a sum. So it does not matter what was computed for each cell in between, such as `x + 1`, which makes a 1 out of a 0.
//!
//! ```
//! let text = "\
//! attention(q : {tok:4, hd:8}, k : {tok, hd}, v : {tok, hd}):
//!   s = q *[hd] rename(k, tok -> t where t <= tok)
//!   p = softmax(s, over=t)
//!   return p *[t] rename(v, tok -> t where t <= tok)
//! ";
//! let (flat, _) = moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap();
//! assert_eq!(flat.without_conditions().unwrap().to_string(), "\
//! attention(q : {tok:4, hd:8} f32, k : {tok:4, hd:8} f32, v : {tok:4, hd:8} f32):
//!   s_t = rename k {tok → t}
//!   s = q ·[hd] s_t
//!   tok_position = position(tok)
//!   t_position = position(t)
//!   s_causal = causal_inf(s, tok_position, t_position)
//!   p = softmax over t (s_causal)
//!   t = rename v {tok → t}
//!   attention = p ·[t] t
//!   return attention
//! ");
//! ```
//!
//! The sum over `t` needs nothing here, because `softmax` has made 0 of the cells already.

use crate::flat::windows::Edge;
use crate::flat::{Compute, Flat, FlatFunction, Step, Until, Value, Written};
use crate::ops::causal;
use crate::error::Problem;
use moonlet::ops::AxisRule;
use moonlet::{dtype, Attr};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Which cells along `axis` exist, for a value with this axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Limit {
    pub(super) axis: String,
    pub(super) limit: Only,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Only {
    /// `axis <= limit`
    Until(Until),
    /// Those of the windows along `of` that are on the axis which the windows are made of.
    Window { of: String, edge: Edge },
}

impl Limit {
    /// The axis whose entries see different cells.
    pub(super) fn seer(&self) -> &str {
        match &self.limit {
            Only::Until(Until::Axis(a) | Until::Entry { axis: a, .. }) | Only::Window { of: a, .. } => a,
        }
    }

    pub(super) fn text(&self) -> String {
        match &self.limit {
            Only::Until(Until::Axis(a)) => format!("{} <= {a}", self.axis),
            Only::Until(Until::Entry { value, axis }) => format!("{} <= {value}[{axis}]", self.axis),
            Only::Window { of, edge } => format!("{edge} of window({of}, {})", self.axis),
        }
    }
}

/// The number for cells that do not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fill {
    Zero,
    Inf,
}

/// What a computation does with the cells of its operands.
enum Along<'a> {
    /// It adds them up along these axes.
    Sum(Vec<&'a str>),
    Softmax(Vec<&'a str>),
    /// It takes the largest along these axes.
    Amax(Vec<&'a str>),
    /// Along these axes it does something that no number leaves unchanged.
    Other(Vec<&'a str>),
    /// Along all axes.
    Unknown,
}

impl Flat {
    /// The same program without conditions of renames: see [`Compute::Rename`]. An error if there is no number that could stand for the
    /// cells that a condition leaves out.
    pub fn without_conditions(&self) -> Result<Flat, Vec<Problem>> {
        let (mut functions, mut problems, mut axes) = (vec![], vec![], BTreeMap::new());
        for f in &self.functions {
            let made = Rewriter::new(self, f).run(f);
            match made {
                Ok((f, new)) => {
                    functions.push(f);
                    axes.extend(new);
                }
                Err(p) => problems.push(*p),
            }
        }
        if !problems.is_empty() {
            return Err(problems);
        }
        let with = |all: &[(String, usize)]| {
            let new = axes.iter().filter_map(|(a, of)| Some((a.clone(), all.iter().find(|(x, _)| x == of)?.1)));
            all.iter().cloned().chain(new).collect::<BTreeMap<_, _>>().into_iter().collect()
        };
        Ok(Flat { functions, sizes: with(&self.sizes), bounds: with(&self.bounds), ..self.clone() })
    }
}

pub(super) struct Rewriter<'a> {
    pub(super) flat: &'a Flat,
    names: HashSet<String>,
    values: HashMap<String, Value>,
    /// Those of each value that has some, and whether the cells outside of each are 0 already.
    conditions: HashMap<String, Vec<(Limit, bool)>>,
    /// The numbers that were made, by what computes them and layer: another layer can be on another device.
    numbers: HashMap<(String, Vec<(String, usize)>), String>,
    /// Axes that `flat` does not have: what they are another name for.
    pub(super) axes: BTreeMap<String, String>,
    steps: Vec<Step>,
}

impl<'a> Rewriter<'a> {
    fn new(flat: &'a Flat, f: &FlatFunction) -> Rewriter<'a> {
        let values: HashMap<String, Value> = f.inputs.iter().map(|i| &i.value).chain(f.steps.iter().flat_map(|s| &s.outputs)).map(|v| (v.name.clone(), v.clone())).collect();
        Rewriter { flat, names: values.keys().cloned().collect(), values, conditions: HashMap::new(), numbers: HashMap::new(), axes: BTreeMap::new(), steps: vec![] }
    }

    fn run(mut self, f: &FlatFunction) -> Result<(FlatFunction, BTreeMap<String, String>), Box<Problem>> {
        for s in &f.steps {
            self.step(s)?;
        }
        for v in &f.returns {
            if let Some((c, _)) = self.of(v).iter().find(|(_, zero)| !zero) {
                let message = format!("not supported yet: the result of {} still has the cells that {} leaves out, and nothing says what is in them", f.name, c.text());
                return Err(Box::new(Problem { calls: f.site.calls.to_vec(), ..Problem::error(f.site.pos, message) }.help(format!("a softmax, a sum or amax over {} needs only the cells that are there", c.axis))));
            }
        }
        Ok((FlatFunction { steps: self.steps, ..f.clone() }, self.axes))
    }

    pub(super) fn value(&self, name: &str) -> Value {
        self.values[name].clone()
    }

    pub(super) fn of(&self, value: &str) -> &[(Limit, bool)] {
        self.conditions.get(value).map_or(&[], |c| c)
    }

    fn step(&mut self, s: &Step) -> Result<(), Box<Problem>> {
        if matches!(s.compute, Compute::Window { .. }) {
            return self.window(s);
        }
        let mut s = s.clone();
        if let Compute::Rename { input, from, to, until, same } = &mut s.compute {
            if same.is_some() {
                return Err(self.stop(&s, "not supported yet: a rename with same", ""));
            }
            let mut all = self.of(input).to_vec();
            for (c, _) in &mut all {
                if matches!(&c.limit, Only::Until(Until::Entry { axis, .. }) if axis == from) {
                    let why = format!("not supported yet: {from} gets another name, but {} is about it", c.text());
                    return Err(self.stop(&s, &why, ""));
                }
                if c.axis == *from {
                    c.axis.clone_from(to);
                }
                if let Only::Until(Until::Axis(a)) | Only::Window { of: a, .. } = &mut c.limit
                    && a == from
                {
                    a.clone_from(to);
                }
            }
            if let Some((c, _)) = all.iter().find(|(c, _)| c.axis == c.seer()) {
                let why = format!("not supported yet: with this name for {from}, the condition {} compares an axis with itself", c.text());
                return Err(self.stop(&s, &why, "use another name"));
            }
            if let Some(limit) = until.take() {
                all.push((Limit { axis: to.clone(), limit: Only::Until(limit) }, false));
            }
            self.keep(s, all);
            return Ok(());
        }
        let all = self.meet(&mut s)?;
        self.keep(s, all);
        Ok(())
    }

    pub(super) fn keep(&mut self, s: Step, all: Vec<(Limit, bool)>) {
        if !all.is_empty() {
            s.outputs.iter().for_each(|o| drop(self.conditions.insert(o.name.clone(), all.clone())));
        }
        self.steps.push(s);
    }

    /// Fills the cells that `s` must not see, and gives the conditions of its results.
    fn meet(&mut self, s: &mut Step) -> Result<Vec<(Limit, bool)>, Box<Problem>> {
        // those of all operands, each once
        let mut all: Vec<(Limit, bool)> = vec![];
        let reads: Vec<String> = s.compute.reads().into_iter().map(|r| r.to_string()).collect();
        for (c, zero) in reads.iter().flat_map(|r| self.of(r)) {
            match all.iter_mut().find(|(d, _)| d == c) {
                Some((_, z)) => *z |= zero,
                None => all.push((c.clone(), *zero)),
            }
        }
        let mut left = vec![];
        for (c, zero) in all {
            let on = |axis: &str| axis == c.axis || axis == c.seer();
            let fill = match s.compute.along() {
                Along::Sum(over) if over.iter().any(|a| on(a)) => Fill::Zero,
                Along::Softmax(over) | Along::Amax(over) if over.iter().any(|a| on(a)) => Fill::Inf,
                Along::Other(axes) if !axes.iter().any(|a| on(a)) => {
                    left.push((c, zero && s.compute.keeps_zero()));
                    continue;
                }
                Along::Sum(_) | Along::Amax(_) => {
                    left.push((c, zero));
                    continue;
                }
                Along::Softmax(_) => {
                    left.push((c, false));
                    continue;
                }
                Along::Other(_) | Along::Unknown => {
                    let why = format!("not supported yet: {} leaves out cells here, and no number can stand for them", c.text());
                    return Err(self.stop(s, &why, "only a softmax, a sum and amax are possible over an axis with a condition"));
                }
            };
            if fill == Fill::Inf || !zero {
                let has = |v: &String| [c.axis.as_str(), c.seer()].iter().all(|a| self.values[v].axes.iter().any(|(x, _)| x == a));
                let Some(value) = s.compute.reads().into_iter().map(|r| r.to_string()).find(has) else {
                    let why = format!("not supported yet: {} leaves out cells here, but no operand has both {} and {}", c.text(), c.axis, c.seer());
                    return Err(self.stop(s, &why, &format!("compute a value with both axes first, such as the scores of an attention, and then what is done over {}", c.axis)));
                };
                let filled = self.fill(s, &c, fill, &value);
                s.compute.replace(&value, &filled);
            }
            // what adds up or takes the largest leaves no axis for the condition to be about
            if matches!(s.compute.along(), Along::Softmax(_)) {
                left.push((c, true));
            }
        }
        Ok(left)
    }

    /// Adds the lines before `s` that fill the cells of `value` outside of the condition.
    fn fill(&mut self, s: &Step, c: &Limit, fill: Fill, value: &str) -> String {
        let (limit, axis) = match &c.limit {
            Only::Until(Until::Axis(a)) => (self.position(s, a), self.position(s, &c.axis)),
            Only::Until(Until::Entry { value, .. }) => (value.clone(), self.position(s, &c.axis)),
            Only::Window { of, edge } => self.edge(s, of, &c.axis, edge),
        };
        let def = causal()[if fill == Fill::Inf { "causal_inf" } else { "causal_zero" }].clone();
        let made = Value { name: self.fresh(&format!("{value}_causal")), ..self.values[value].clone() };
        self.add(s, made, Compute::Op { def, inputs: vec![value.to_string(), limit, axis], attrs: vec![] })
    }

    pub(super) fn position(&mut self, s: &Step, axis: &str) -> String {
        let size = self.flat.sizes.iter().find(|(a, _)| a == axis).map(|(_, n)| *n);
        self.numbers(s, &format!("{axis}_position"), vec![(axis.to_string(), size)], Compute::Position { axis: axis.to_string() })
    }

    /// Whole numbers about positions. Those that were made already are used again.
    pub(super) fn numbers(&mut self, s: &Step, wish: &str, axes: Vec<(String, Option<usize>)>, compute: Compute) -> String {
        let shown = Step { outputs: vec![], compute: compute.clone(), layers: vec![], site: Default::default(), written: vec![] };
        let key = (shown.to_string(), s.layers.clone());
        if let Some(v) = self.numbers.get(&key) {
            return v.clone();
        }
        let made = Value { name: self.fresh(wish), axes, elem: dtype::i32() };
        let name = self.add(s, made, compute);
        self.numbers.insert(key, name.clone());
        name
    }

    pub(super) fn add(&mut self, s: &Step, made: Value, compute: Compute) -> String {
        let name = made.name.clone();
        self.values.insert(name.clone(), made.clone());
        self.steps.push(Step { outputs: vec![made], compute, layers: s.layers.clone(), site: s.site.clone(), written: vec![Written::default()] });
        name
    }

    pub(super) fn fresh(&mut self, wish: &str) -> String {
        let mut name = wish.to_string();
        let mut n = 2;
        while !self.names.insert(name.clone()) {
            name = format!("{wish}_{n}");
            n += 1;
        }
        name
    }

    pub(super) fn stop(&self, s: &Step, why: &str, help: &str) -> Box<Problem> {
        let p = Problem { calls: s.site.calls.to_vec(), ..Problem::error(s.site.pos, format!("{why}, in '{s}'")) };
        Box::new(if help.is_empty() { p } else { p.help(help) })
    }
}

impl Compute {
    /// What it does with the cells of its operands.
    fn along(&self) -> Along<'_> {
        match self {
            Compute::Contract { over, .. } => Along::Sum(over.iter().map(|a| a.as_str()).collect()),
            Compute::Mul(..) | Compute::Add(..) | Compute::Outer(..) | Compute::Convert { .. } | Compute::Position { .. } => Along::Other(vec![]),
            Compute::Op { def, attrs, .. } => {
                let axes = attrs.iter().flat_map(|a| match a {
                    Attr::Axis(a) => vec![a.as_str()],
                    Attr::Axes(all) => all.iter().map(|a| a.as_str()).collect(),
                    _ => vec![],
                });
                let is = |name: &str| crate::ops::standard().get(name).is_some_and(|d| d == def);
                match def.rule_of_rest() {
                    _ if is("softmax") => Along::Softmax(axes.collect()),
                    _ if is("amax") => Along::Amax(axes.collect()),
                    _ if is("sum") => Along::Sum(axes.collect()),
                    AxisRule::Keep => Along::Other(axes.collect()),
                    _ => Along::Unknown,
                }
            }
            Compute::Unflatten { from, .. } | Compute::Cut { from, .. } => Along::Other(vec![from]),
            Compute::Flatten { from, .. } => Along::Other(from.iter().map(|a| a.as_str()).collect()),
            Compute::Entry { axis, .. } | Compute::Lookup { axis, .. } => Along::Other(vec![axis]),
            // a rename and a window are looked at before. The values of a join can leave out other cells
            Compute::Join { .. } | Compute::Rename { .. } | Compute::Window { .. } | Compute::Update { .. } | Compute::Repeat { .. } | Compute::Loop { .. } => Along::Unknown,
        }
    }

    /// For a sum and an operation, which are all that needs cells filled.
    fn replace(&mut self, old: &str, new: &str) {
        let reads = match self {
            Compute::Contract { left, right, .. } => vec![left, right],
            Compute::Op { inputs, .. } => inputs.iter_mut().collect(),
            _ => vec![],
        };
        reads.into_iter().filter(|r| *r == old).for_each(|r| *r = new.to_string());
    }

    /// Whether the result is 0 where one of the operands is.
    fn keeps_zero(&self) -> bool {
        match self {
            Compute::Add(..) | Compute::Lookup { .. } => false,
            Compute::Op { def, .. } => def.name() == "scale",
            _ => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{flatten, File, Options};
    use test_case::test_case;

    const HEAD: &str = "dim tok:4, hd:2, h:3\nop sort x{*, over} -> {*, over} whole over\n\nf(q : {tok, hd}, x : {tok, hd}, slot : {tok} i32, a : {tok, h}):\n  k = rename(x, tok -> t where t <= tok)\n  s = q *[hd] k\n";

    fn made(body: &str) -> Result<String, String> {
        let (flat, _) = flatten(&File::parse(&format!("{HEAD}{body}")).unwrap(), Options::default()).unwrap_or_else(|e| panic!("{e:?}"));
        flat.without_conditions().map(|f| f.to_string()).map_err(|e| e[0].message.clone())
    }

    /// The lines that fill cells.
    #[test_case("  return softmax(s, over=t)\n", &["causal_inf(s, tok_position, t_position)"]; "before a softmax")]
    #[test_case("  return (exp(s) + 1) *[t] k\n", &["causal_zero(add, tok_position, t_position)"]; "before a sum, after all that is done to the cells")]
    #[test_case("  return sum(s, over=t)\n", &["causal_zero(s, tok_position, t_position)"]; "before a sum of one value")]
    #[test_case("  return sum(maximum(s, 1), over=t)\n", &["causal_zero(maximum, tok_position, t_position)"]; "after a 1 was made of the cells")]
    #[test_case("  return sum(softmax(s, over=t), over=t)\n", &["causal_inf(s, tok_position, t_position)"]; "a softmax gives 0 to a sum of one value")]
    #[test_case("  return softmax(s, over=t) *[t] k\n", &["causal_inf(s, tok_position, t_position)"]; "a softmax gives 0 to a sum")]
    #[test_case("  return (softmax(s, over=t) * 2) *[t] k\n", &["causal_inf(s, tok_position, t_position)"]; "also through a product")]
    #[test_case("  p = softmax(s, over=t)\n  return exp(p) *[t] k\n", &["causal_inf(s, tok_position, t_position)", "causal_zero(exp, tok_position, t_position)"]; "but not through what makes 1 of it")]
    #[test_case("  return (softmax(s, over=t) + q *[hd] rename(x, tok -> t)) *[t] k\n", &["causal_inf(s, tok_position, t_position)", "causal_zero(add, tok_position, t_position)"]; "nor through a sum with other cells")]
    #[test_case("  v = rename(x, tok -> t where t <= slot[tok])\n  return softmax(s, over=t) *[t] v\n", &["causal_inf(s, tok_position, t_position)", "causal_zero(softmax, slot, t_position)"]; "two conditions on one axis")]
    #[test_case("  return rename(s, tok -> u) *[t] rename(a, tok -> t)\n", &["causal_zero(u, u_position, t_position)"]; "another name for the axis that sees")]
    #[test_case("  return s *[tok] a\n", &["causal_zero(s, tok_position, t_position)"]; "a sum over the axis that sees")]
    #[test_case("  return sum(s, over=tok)\n", &["causal_zero(s, tok_position, t_position)"]; "a sum of one value over the axis that sees")]
    #[test_case("  return amax(s, over=t)\n", &["causal_inf(s, tok_position, t_position)"]; "before the largest")]
    #[test_case("  return amax(s, over=tok)\n", &["causal_inf(s, tok_position, t_position)"]; "the largest over the axis that sees")]
    #[test_case("  return sum(window(a, tok -> tok, k:2, before=1), over=k)\n", &["causal_zero(window, tok_position, k_scale_offset)"]; "windows with entries before the first one")]
    #[test_case("  return amax(window(a, tok -> tok, k:3, before=1, after=1) + 1, over=k)\n", &["causal_inf(add, tok_position, k_scale_offset)", "causal_inf(add_causal, tok_scale_offset, k_position)"]; "windows with entries at both ends")]
    #[test_case("  return window(a, tok -> w, k:3)\n", &[]; "windows of entries that are all there")]
    #[test_case("  return sum(window(q, hd -> hd, k:2, before=1), over=k)\n", &["causal_zero(window, hd_position, k_scale_offset)"]; "windows on an axis behind another one")]
    #[test_case("  return softmax(amax(s, over=t), over=tok)\n", &["causal_inf(s, tok_position, t_position)"]; "after the largest nothing is left out")]
    #[test_case("  return amax(softmax(s, over=t), over=t)\n", &["causal_inf(s, tok_position, t_position)", "causal_inf(softmax, tok_position, t_position)"]; "a 0 is not left out of the largest")]
    #[test_case("  p = softmax(outer(s, convert(position(h), to=f32)), over=t)\n  return sum(amax(p, over=h), over=t)\n", &["causal_inf(p_outer, tok_position, t_position)"]; "the largest of several 0 is a 0 for a sum")]
    fn filled(body: &str, want: &[&str]) {
        let text = made(body).unwrap();
        let found: Vec<&str> = text.lines().filter_map(|l| l.split_once(" = causal")).map(|(_, c)| c).collect();
        assert_eq!(found, want.iter().map(|w| w.strip_prefix("causal").unwrap()).collect::<Vec<_>>(), "{text}");
        assert!(!text.contains('≤'), "{text}");
    }

    #[test_case("  return s\n", "the result of f still has the cells that t <= tok leaves out"; "the result")]
    #[test_case("  return sort(s, over=t)\n", "t <= tok leaves out cells here, and no number can stand for them"; "another operation")]
    #[test_case("  v, i = topk(s, over=t, k=best:2)\n  return v\n", "t <= tok leaves out cells here, and no number can stand for them"; "the numbers of the largest would be those of cells that are not there")]
    #[test_case("  return s[t=1]\n", "no number can stand for them"; "an entry")]
    #[test_case("  return join(s, x *[hd] rename(q, tok -> u), t, u -> all)\n", "no number can stand for them"; "joined with cells that are all there")]
    #[test_case("  return x * rename(k, t -> tok)\n", "compares an axis with itself"; "the name of the axis that sees")]
    #[test_case("  return softmax(k, over=t)\n", "no operand has both t and tok"; "before the axes meet")]
    #[test_case("  return sum(k, over=t)\n", "no operand has both t and tok"; "a sum of one value before the axes meet")]
    #[test_case("  return k *[t] rename(a, tok -> t)\n", "no operand has both t and tok"; "a sum before the axes meet")]
    #[test_case("  return window(a, tok -> w, k:3, after=1)\n", "the entries after the last one of window(w, k) leaves out"; "windows as the result")]
    #[test_case("  return window(a, tok -> w, k:3, before=1)[k=0]\n", "no number can stand for them"; "an entry of a window")]
    #[test_case("  return amax(window(s, tok -> w, z:2), over=z)\n", "windows along tok, but t <= tok is about it"; "windows of the axis of a condition")]
    #[test_case("  r = rename(x, tok -> t where same h(tok, t))\n  return r *[t] r\n", "a rename with same"; "documents")]
    #[test_case("  r = q *[hd] rename(x, tok -> t where t <= slot[tok])\n  return softmax(rename(r, tok -> u), over=t)\n", "t <= slot[tok] is about it"; "another name for the axis of a limit")]
    fn stops(body: &str, why: &str) {
        let said = made(body).unwrap_err();
        assert!(said.starts_with("not supported yet: ") && said.contains(why), "{said}");
    }

    /// Each layer can be on another device, so it has its own.
    #[test]
    fn positions_of_layers() {
        let text = "g(x, w):\n  s = x *[h] rename(w, tok -> t where t <= tok)\n  return softmax(s, over=t) *[t] rename(x, tok -> t where t <= tok)\n\nf(x : {tok:4, h:2}, w : {l:2, tok, h}):\n  return repeat g over l (x ; w)\n";
        for unroll in [false, true] {
            let mut flat = flatten(&File::parse(text).unwrap(), Options::default()).unwrap().0;
            if unroll {
                let two = text.replace("return repeat g over l (x ; w)", "return g(g(x, w[l=0]), w[l=1])");
                flat = flatten(&File::parse(&two).unwrap(), Options::default()).unwrap().0;
            }
            let text = flat.without_conditions().unwrap().to_string();
            assert_eq!(text.matches("position(tok)").count(), 1, "{text}");
        }
    }

    #[test]
    fn a_program_without_conditions_stays() {
        let flat = flatten(&File::parse("f(x : {t:4, h:2}):\n  return softmax(rename(x, h -> k), over=k)\n").unwrap(), Options::default()).unwrap().0;
        assert_eq!(flat.without_conditions().unwrap(), flat);
    }
}
