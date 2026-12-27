use super::body::{Body, Claim, Part, Repeat, Scope, Slot, Weight, Wish, Work};
use super::value::{same_axes, Tensor, Val};
use super::{usual, Checker, Reported, Res};
use crate::error::{some, Problem};
use crate::flat::{Compute, FlatFunction, FlatInput, LineName, Site, Step, Value, Written};
use crate::syntax::{Expr, Function, Ident, ItemKind, Layers, Pos, StatementKind, RESERVED};
use moonlet::shapes::{self, Row};
use moonlet::{code, counted};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The name in the flat program, the results, and for each tensor that it gets the inputs that it became.
pub(super) type Layer = (String, Vec<Tensor>, Vec<Vec<Part>>);

/// Where a result is compared with the type that is written for it.
const RESULT: [&str; 2] = ["declared", "result"];

/// What there was before a function was tried, to take it out again.
pub(super) struct Before {
    functions: usize,
    names: HashSet<String>,
    repeated_names: HashSet<String>,
    done: HashSet<String>,
}

impl<'a> Checker<'a> {
    pub(super) fn all(&mut self) {
        let file = self.file;
        let functions: Vec<&Function> = file.items.iter().filter_map(|i| if let ItemKind::Function(g) = &i.kind { Some(g) } else { None }).collect();
        let below: HashMap<&str, Vec<&str>> = functions.iter().map(|g| (g.name.as_str(), g.calls())).collect();
        let is_called: HashSet<&str> = below.iter().flat_map(|(g, all)| all.iter().filter(move |c| *c != g).copied()).collect();
        let typed = |g: &Function| g.inputs.iter().all(|x| x.ty.is_some());
        let (called, start): (Vec<&Function>, Vec<&Function>) = functions.iter().partition(|g| is_called.contains(g.name.as_str()));
        let alone = start.len();
        for (n, g) in start.into_iter().chain(called.into_iter().filter(|g| typed(g))).enumerate() {
            self.visited.insert(g.name.as_str());
            let sc = self.scope(g.name.as_str());
            if let Some(x) = g.inputs.iter().find(|x| x.ty.is_none()) {
                let p = Problem::error(x.name.pos, format!("the input `{}` of `{}` needs a type, because nothing in this file calls `{}`", x.name, g.name, g.name));
                self.report(p.help(format!("write `{} : {{…}}`, or remove the function", x.name)), &[]);
                continue;
            }
            let args: Res<Vec<Val>> = g.inputs.iter().filter_map(|x| x.ty.as_ref()).map(|t| self.val(t, &sc, 0)).collect();
            let Ok(args) = args else { continue };
            let mut open = false;
            args.iter().for_each(|v| v.leaves("", &mut |_, t| open |= t.elem.is_none()));
            let said = |path: &str, t: &Tensor| match t.elem {
                Some(_) => t.clone(),
                None => Tensor { elem: Some(usual()), unsaid: Some(format!("`{path}` of `{}`", g.name).into()), ..t.clone() },
            };
            let args = g.inputs.iter().zip(&args).map(|(x, v)| v.map(x.name.as_str(), &mut |path, t| Ok(said(path, t)))).collect::<Res<_>>();
            let Ok(args) = args else { continue };
            if n < alone || !open {
                let _ = self.function(g, args, sc, 0);
                continue;
            }
            let before = self.before();
            self.assumed = true;
            if self.function(g, args, sc, 0).is_err() {
                self.back_to(before);
            }
            self.assumed = false;
        }
        self.only_in_circles(&functions, below);
        if functions.is_empty() && self.errors == 0 {
            self.report(Problem::error(Pos::NONE, "this file has no function"), &[]);
        }
    }

    fn only_in_circles(&mut self, functions: &[&Function], mut below: HashMap<&str, Vec<&str>>) {
        // below a mistake, some calls were not followed. The rest can only be called in a circle
        let mut todo: Vec<&str> = self.visited.iter().copied().collect();
        while let Some(all) = todo.pop().map(|g| below.remove(g).unwrap_or_default()) {
            todo.extend(all);
        }
        for g in functions.iter().filter(|g| below.contains_key(g.name.as_str())) {
            let p = Problem::error(g.name.pos, format!("the function `{}` is only called by functions that call each other in a circle", g.name));
            self.report(p.help("a function cannot call itself; use `repeat` for layers"), &[]);
        }
    }

    pub(super) fn before(&self) -> Before {
        Before { functions: self.flat.functions.len(), names: self.names.clone(), repeated_names: self.repeated_names.clone(), done: self.done.clone() }
    }

    pub(super) fn back_to(&mut self, b: Before) {
        self.flat.functions.truncate(b.functions);
        (self.names, self.repeated_names, self.done) = (b.names, b.repeated_names, b.done);
    }

    /// The first `carried` of `args` go from layer to layer; 0 if `g` is not repeated.
    pub(super) fn function(&mut self, g: &'a Function, args: Vec<Val>, mut sc: Scope, carried: usize) -> Res<Layer> {
        let repeated = carried > 0;
        let mut key = format!("{} {:?}", g.name, sc.axes.iter().collect::<BTreeMap<_, _>>());
        args.iter().for_each(|a| a.leaves("", &mut |n, t| key += &format!("{n}{:?}{:?}", t.axes, t.parts)));
        if !repeated && self.done.contains(&key) {
            return Ok((String::new(), vec![], vec![]));
        }
        let mut b = Body { repeated, ..Body::default() };
        self.add_inputs(g, args, &mut b, &mut sc, carried)?;
        let results = self.body(g, &mut b, sc.clone(), None)?;
        let mut returned = vec![];
        for v in results {
            match self.solid(v, &mut b, &sc, g.name.pos)? {
                Val::Tensor(t) => {
                    self.whole(&sc, &mut b, &t, g.name.pos)?;
                    returned.push(t);
                }
                Val::Unknown => return Err(Reported),
                _ => return Err(self.fail(&sc, g.name.pos, format!("`{}` returns weights. Only tensors can be returned here", g.name))),
            }
        }
        if !repeated {
            returned = self.in_order(g, &mut b, &sc, returned)?;
        }
        let mut name = g.name.to_string();
        let mut n = 2;
        while !self.names.insert(name.clone()) {
            name = format!("{}_{n}", g.name);
            n += 1;
        }
        self.done.insert(key);
        let end = g.body.iter().find_map(|s| if let StatementKind::Return { pos, .. } = s.kind { Some(pos) } else { None });
        let parts = b.inputs.iter().map(|w| w.parts().map(|(p, _)| p.to_vec()).collect()).collect();
        self.finish(name.clone(), b, &returned, sc.site(end.unwrap_or_default()));
        Ok((name, returned, parts))
    }

    /// Each tensor of `args` becomes an input of `b`.
    fn add_inputs(&mut self, g: &Function, args: Vec<Val>, b: &mut Body, sc: &mut Scope, carried: usize) -> Res<()> {
        for (x, v) in g.inputs.iter().zip(args) {
            let group = matches!(v, Val::Group(_));
            let mut n = 0;
            v.leaves("", &mut |_, _| n += 1);
            self.spend(n, sc, x.name.pos)?;
            let v = v.map(x.name.as_str(), &mut |path, t| {
                let id = b.values.len();
                let wish = Wish { name: path.replace('.', "_"), claim: Claim::Input };
                b.values.push(Slot { wish, pos: x.name.pos, axes: t.axes.clone(), elem: t.stored().clone(), used: false, named: true, written: vec![] });
                // what goes from layer to layer is an input only in the first layer
                if id >= carried {
                    b.input_of.insert(id, b.inputs.len());
                }
                b.inputs.push(Weight { id, path: path.to_string(), entries: BTreeMap::new(), order: vec![], whole: false });
                Ok(Tensor { id, weight: group.then(|| path.rsplit('.').next().unwrap_or(path).to_string()), ..t.clone() })
            })?;
            sc.vars.insert(x.name.to_string(), v);
        }
        Ok(())
    }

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
        let value = |i: usize| Value { name: names[i].clone(), axes: b.values[i].axes.iter().map(|a| (a.clone(), self.sizes.get(a).copied())).collect(), elem: b.values[i].elem.clone() };
        let mut inputs = vec![];
        for w in &b.inputs {
            for (part, id) in w.parts() {
                inputs.push(FlatInput { value: value(id), path: w.path.clone(), entries: part.to_vec(), whole: (!part.is_empty()).then(|| value(w.id)), site: Site { pos: b.values[w.id].pos, ..Site::default() } });
            }
        }
        let pick = |ids: &[usize]| -> Vec<String> { ids.iter().map(|i| names[*i].clone()).collect() };
        let steps = b.steps.iter().map(|d| {
            let (outputs, reads) = (pick(&d.outputs), pick(&d.reads));
            Step { outputs: d.outputs.iter().map(|i| value(*i)).collect(), compute: (d.make)(&outputs, &reads), layers: d.layers.clone(), site: d.site.clone(), written: d.outputs.iter().map(|i| Written(b.values[*i].written.clone())).collect() }
        });
        let f = FlatFunction { name, inputs, steps: steps.collect(), returns: returned.iter().map(|t| names[t.id].clone()).collect(), site };
        // a cut has to name all parts, and a loop all results, also if only some are needed
        let read = |ids: &[usize]| ids.iter().any(|i| b.values[*i].used);
        let cut: HashSet<usize> = b.steps.iter().zip(&f.steps).filter(|(d, s)| matches!(s.compute, Compute::Cut { .. } | Compute::Loop { .. }) && read(&d.outputs)).flat_map(|(d, _)| d.outputs.clone()).collect();
        for (i, (s, n)) in b.values.iter().zip(&names).enumerate() {
            if s.named && !s.used && !cut.contains(&i) {
                self.warn(s.pos, format!("nothing reads `{n}`"));
            }
        }
        self.flat.functions.push(f);
    }

    pub(super) fn body(&mut self, g: &'a Function, b: &mut Body, mut sc: Scope, wish: Option<Wish>) -> Res<Vec<Val>> {
        self.visited.insert(g.name.as_str());
        let claim = if sc.called { Claim::Called } else { Claim::Own };
        let mut wrong = false;
        for s in &g.body {
            match &s.kind {
                StatementKind::Return { values, .. } => {
                    sc.line.clear();
                    let all = self.returned(g, b, &sc, values, wish.as_ref());
                    if wrong {
                        return Err(Reported);
                    }
                    return self.as_the_head_says(g, b, &sc, values, all?);
                }
                StatementKind::Stack { name, function, axis, first, args } => {
                    sc.line = format!("{name}_");
                    let layers = Layers { axis: axis.clone(), range: None };
                    let wish = Some(Wish { name: format!("{}{name}", sc.prefix), claim });
                    let parts = self.parts(std::iter::once(first).chain(args).collect(), b, &sc);
                    let all = Repeat { pos: name.pos, function, layers: &layers, carried: std::slice::from_ref(first), rest: args, named: &[], stacked: true };
                    let v = self.repeat(&all, &mut Work { parts, body: b, scope: &sc, wish });
                    let v = v.ok().and_then(|v| v.into_iter().next()).unwrap_or(Val::Unknown);
                    sc.vars.insert(name.to_string(), v);
                }
                StatementKind::Let { names, ty, value } => {
                    let Some(first) = names.first() else { continue };
                    sc.line = format!("{first}_");
                    let w = Wish { name: format!("{}{first}", sc.prefix), claim };
                    let before = b.values.len();
                    let r = self.eval(value, b, &sc, (names.len() == 1).then_some(w)).and_then(|mut all| {
                        if all.len() != names.len() {
                            return Err(self.fail(&sc, first.pos, format!("the number of values on the right is {}, but the number of names on the left is {}", all.len(), names.len())));
                        }
                        if let (Some(t), Some(v)) = (ty, all.first_mut()) {
                            let w = self.val(t, &sc, 0)?;
                            *v = self.solid(v.clone(), b, &sc, first.pos)?;
                            self.fits(&w, v, first.pos, (&code(first), RESULT), &sc)?;
                        }
                        Ok(all)
                    });
                    let all = r.unwrap_or_else(|_| {
                        wrong = true;
                        vec![Val::Unknown; names.len()]
                    });
                    for (n, v) in names.iter().zip(all) {
                        let v = named(g, b, &sc, n, v, claim, before);
                        sc.vars.insert(n.to_string(), v);
                    }
                }
            }
        }
        // no return: reported with the declarations
        Err(Reported)
    }

    /// The values of a `return`. All of them are looked at, so that mistakes in each are found.
    fn returned(&mut self, g: &Function, b: &mut Body, sc: &Scope, values: &'a [Expr], wish: Option<&Wish>) -> Res<Vec<Val>> {
        let (mut all, mut wrong) = (vec![], false);
        for (k, e) in values.iter().enumerate() {
            let base = if sc.called { sc.prefix.trim_end_matches('_').to_string() } else { g.name.to_string() };
            let w = match (wish, values.len()) {
                (Some(w), 1) => w.clone(),
                (_, 1) => Wish { name: base, claim: Claim::Called },
                _ => Wish { name: format!("{base}_{}", k + 1), claim: Claim::Called },
            };
            match self.eval(e, b, sc, Some(w)) {
                Ok(v) => all.extend(v),
                Err(Reported) => wrong = true,
            }
        }
        if wrong { Err(Reported) } else { Ok(all) }
    }

    /// The results `all`, if they have the types that the head of the function says.
    fn as_the_head_says(&mut self, g: &Function, b: &mut Body, sc: &Scope, values: &[Expr], mut all: Vec<Val>) -> Res<Vec<Val>> {
        if !g.returns.is_empty() && g.returns.len() != all.len() {
            return Err(self.fail(sc, g.name.pos, format!("`{}` says that it returns {}, but returns {}", g.name, counted(g.returns.len(), "value"), all.len())));
        }
        for (n, (t, v)) in g.returns.iter().zip(&mut all).enumerate() {
            let w = self.val(t, sc, 0)?;
            let pos = values.get(n).or(values.first()).map_or(Pos::NONE, |e| e.pos);
            *v = self.solid(v.clone(), b, sc, pos)?;
            self.fits(&w, v, pos, (&format!("the result of `{}`", g.name), RESULT), sc)?;
        }
        Ok(all)
    }

    /// `want` is the type written down, as a value. `rows` names both where their shapes are compared.
    pub(super) fn fits(&mut self, want: &Val, v: &Val, pos: Pos, (what, rows): (&str, [&str; 2]), sc: &Scope) -> Res<()> {
        match (want, v) {
            (_, Val::Unknown) => Err(Reported),
            (Val::Tensor(a), Val::Tensor(b)) if same_axes(&a.axes, &b.axes) => match (&a.elem, b.stored()) {
                (Some(e), found) if e != found => Err(self.unlike(sc, pos, format!("{what} should be `{e}`, but is `{found}`"), &format!("nothing is converted by itself; write `convert(…, to={e})`"), &[b])),
                _ => Ok(()),
            },
            (Val::Tensor(a), Val::Tensor(b)) => {
                let p = Problem::shapes(pos, shapes::mismatch(what, Row::new(rows[0], &a.axes), Row::new(rows[1], &b.axes)));
                Err(self.report(p, &sc.calls))
            }
            (Val::Group(a), Val::Group(b)) => a.iter().try_for_each(|(n, x)| match b.iter().find(|y| y.0 == *n) {
                Some(y) => self.fits(x, &y.1, pos, (&format!("`{n}` of {what}"), rows), sc),
                None => Err(self.fail(sc, pos, format!("{what} should have a weight `{n}`, but has {}", some(b.iter().map(|x| x.0.as_str()))))),
            }),
            (Val::Group(_), _) => Err(self.fail(sc, pos, format!("{what} should be a group of weights, but is a tensor"))),
            _ => Err(self.fail(sc, pos, format!("{what} should be a tensor, but is a group of weights"))),
        }
    }
}

/// `v` with the name `n` of a line. `before`: how many values there were before the line.
fn named(g: &Function, b: &mut Body, sc: &Scope, n: &Ident, mut v: Val, claim: Claim, before: usize) -> Val {
    let line = || LineName { function: g.name.to_string(), name: n.to_string(), pos: n.pos };
    if let Val::Stacked(s) = &mut v && s.named.is_none() {
        s.named = Some((Wish { name: format!("{}{n}", sc.prefix), claim }, line()));
    }
    // a value made in this line, not one that only gets a second name
    if let Val::Tensor(t) = &v {
        let s = &mut b.values[t.id];
        s.written.push(line());
        if t.id >= before && s.wish.claim != Claim::Input {
            (s.wish, s.pos, s.named) = (Wish { name: format!("{}{n}", sc.prefix), claim }, n.pos, true);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::Compute;
    use crate::flatten::tests::{checker, computed, ok, read, strings, wish};
    use crate::flatten::body::Draft;
    use crate::syntax::File;
    use test_case::test_case;

    /// One step that makes values with these wishes, and the names that they get.
    fn given(c: &mut Checker, all: &[(&str, Claim)], repeated: bool) -> Vec<String> {
        let mut b = Body { repeated, ..Body::default() };
        for (name, claim) in all {
            let t = computed(&mut b, name, &[], usual());
            b.values[t.id].wish = wish(name, *claim);
        }
        let make = |_: &[String], _: &[String]| Compute::Mul(String::new(), String::new());
        b.steps.push(Draft { outputs: (0..all.len()).collect(), reads: vec![], make: Box::new(make), layers: vec![], site: Site::default() });
        c.finish("f".into(), b, &[], Site::default());
        c.flat.functions.last().unwrap().steps[0].outputs.iter().map(|v| v.name.clone()).collect()
    }

    #[test_case(&[("x", Claim::Made), ("x", Claim::Called), ("x", Claim::Own), ("x", Claim::Input)] => strings(&["x_4", "x_3", "x_2", "x"]); "the strongest claim first")]
    #[test_case(&[("x", Claim::Made), ("x_2", Claim::Own), ("x", Claim::Own)] => strings(&["x_3", "x_2", "x"]); "a number that is taken")]
    #[test_case(&[("flatten", Claim::Made)] => strings(&["flatten_2"]); "a word of the grammar")]
    fn values_that_want_one_name(all: &[(&str, Claim)]) -> Vec<String> {
        given(&mut checker(&File::default()), all, false)
    }

    /// What has been written out is not written out again, but for another shape it is.
    #[test]
    fn a_function_for_two_shapes() {
        let file = read(r#"dim t:4, h:2
f(x):
  return silu(x)
g(x : {t} f32, y : {h} f32):
  return x
"#);
        let mut c = checker(&file);
        for k in [0, 1, 0] {
            let sc = c.scope("f");
            let v = ok(c.val(c.functions["g"].inputs[k].ty.as_ref().unwrap(), &sc, 0));
            ok(c.function(c.functions["f"], vec![v], sc, 0));
        }
        assert_eq!(c.flat.functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["f", "f_2"]);
    }

    /// What a type asks for, and what is there.
    #[test_case("{t, h}", "{h, t} f16" => true; "no element type, and the axes in another order")]
    #[test_case("Two", "Other" => false; "a weight with another shape")]
    fn what_fits(want: &str, given: &str) -> bool {
        let groups = r#"params One:
  a : {t} f32
params Two:
  b : {h} f32
  a : {t} f32
params Other:
  a, b : {t} f32
"#;
        let file = read(&format!("dim t:4, h:2\n{groups}f(x : {want}, y : {given}):\n  return x\n"));
        let mut c = checker(&file);
        let sc = c.scope("f");
        let inputs = &c.functions["f"].inputs;
        let (a, b) = (ok(c.val(inputs[0].ty.as_ref().unwrap(), &sc, 0)), ok(c.val(inputs[1].ty.as_ref().unwrap(), &sc, 0)));
        c.fits(&a, &b, Pos::NONE, ("it", RESULT), &sc).is_ok()
    }

    /// `g` is only tried with the usual type, which does not fit. The function that it repeats is gone too, also its name.
    #[test]
    fn what_a_try_leaves_behind() {
        let file = read(r#"dim t:4, n:3
f(x : {t} f16):
  return g(x)
g(x : {t}):
  return repeat k over n (x) + convert(x, to=f16)
k(x):
  return silu(x)
"#);
        let mut c = checker(&file);
        c.all();
        let names: Vec<_> = c.flat.functions.iter().map(|f| f.name.as_str()).collect();
        assert_eq!((c.errors, names, c.assumed), (0, vec!["k", "f"], false));
        assert_eq!(c.names, HashSet::from(["k".to_string(), "f".into()]));
    }
}
