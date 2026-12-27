use crate::text::code::codes;
use super::{AttrKind, AxisRule, Elems, Op, OpDef, REST};
use crate::rule::Rule;
use crate::types::{Axis, Digit, Name, Operand, Size, Type, ValueName};
use crate::verify::{Expected, InferredResult, State, Stored};

impl Elems {
    pub(super) fn stored(self, op: &Op, made: &[&Type], t: &mut InferredResult) -> Stored {
        let numbers = match self {
            Elems::Written => return Stored::Any,
            Elems::Kept => return Stored::As(made[0].elem.clone()),
            Elems::Regrouped => return op.elem_of_regroup(made[0], t),
            Elems::Cut => return op.elem_of_cut(made[0], t),
            Elems::Joined => return op.elem_of_join(made, t),
            Elems::Computed => &[][..],
            Elems::AllBut(numbers) => numbers,
        };
        let computes = op.operands().iter().zip(made).enumerate().filter(|(k, _)| !numbers.contains(k)).map(|(_, x)| x);
        let mut adds = computes.filter(|(_, m)| m.elem.dtype.supports_addition());
        let Some((x, first)) = adds.next() else { return Stored::AnyAddable };
        if let Some((y, other)) = adds.find(|(_, m)| m.elem != first.elem) {
            t.bad_with(Rule::DT5, format!("the operands must have one element type, but `{}` is `{}` and `{}` is `{}`", x.value, first.elem, y.value, other.elem), "convert one of them, and read what that makes".to_string());
            return Stored::Any;
        }
        Stored::As(first.elem.clone())
    }
}

impl OpDef {
    pub(super) fn infer(&self, c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Expected> {
        let mut all = self.by_rules(c, made, t)?.into_iter();
        let first = all.next()?;
        t.more = all.collect();
        Some(Expected::Exact(first))
    }

    fn by_rules(&self, c: &Op, made: &[&Type], t: &mut InferredResult) -> Option<Vec<State>> {
        let rule = self.broken.0;
        let linear: Vec<Vec<usize>> = self.linear().collect();
        let read = |t: &mut InferredResult, (x, m): (&Operand, &&Type)| if linear.is_empty() { t.whole(x, m) } else { t.read(x, m) };
        // all operands are looked at, also if the first one is wrong
        let inputs: Vec<Option<State>> = c.operands.iter().zip(made).map(|x| read(t, x)).collect();
        let inputs: Vec<State> = inputs.into_iter().collect::<Option<_>>()?;
        for (i, a) in inputs.iter().enumerate() {
            inputs[i + 1..].iter().for_each(|b| t.match_axes(a, b, rule));
        }
        let partial = still_partial(&linear, &inputs);
        if partial.is_none() {
            let (sums, or) = to_reduce(&linear, &inputs);
            let mut said: Vec<&ValueName> = vec![];
            for k in sums {
                let x = &c.operands[k];
                match or.map(|o| &c.operands[o].value).filter(|o| **o != x.value) {
                    Some(other) => t.one_unsummed(other, x, &inputs[k]),
                    None if said.contains(&&x.value) => {}
                    None => t.unsummed(x, &inputs[k]),
                }
                said.push(&x.value);
            }
        }
        let mut summed = self.named_axes(c, &inputs, t)?;
        summed.extend(self.other_axes(c, &inputs, t));

        let mut rest = inputs.iter();
        let mut whole = rest.next()?.clone();
        for s in rest {
            whole.owner = t.owners(&whole, s);
            whole.axes = append(whole.axes, s.axes.clone());
        }
        whole.partial = partial?;
        for axis in summed {
            let new: Vec<Digit> = axis.split.iter().filter(|d| !whole.partial.contains(d)).cloned().collect();
            whole.partial.extend(new);
        }
        self.replaced_fit(c, &whole, &inputs, t)?;
        let results = self.results.iter().map(|r| {
            let axis = |a: &Axis| {
                let key = c.key_of(&a.name);
                if r.has(key) {
                    return Some(a.clone());
                }
                let (name, size) = self.replaced(key).filter(|k| r.has(k)).map(|k| new_axis(c, k))?;
                Some(Axis { name: name.clone(), size: Size::Exact(size), split: vec![] })
            };
            State { axes: whole.axes.iter().filter_map(axis).collect(), elem: Stored::Any, partial: whole.partial.clone(), owner: whole.owner.clone() }
        });
        Some(results.collect())
    }

    /// Checks the axes that attributes name. Gives the ones that are summed away; `None` if the result cannot be told.
    fn named_axes<'s>(&self, c: &Op, inputs: &'s [State], t: &mut InferredResult) -> Option<Vec<&'s Axis>> {
        let rule = self.broken.0;
        let mut summed = vec![];
        for (at, (d, _)) in self.syntax.attrs.iter().zip(&c.attrs).enumerate().filter(|(_, (d, _))| matches!(d.kind, AttrKind::Axis | AttrKind::Axes)) {
            let having: Vec<bool> = self.operands.iter().map(|o| o.pattern.has(d.key)).collect();
            let names = c.axes(d.key).expect("the kind is that of axes");
            for (k, n) in names.iter().enumerate() {
                if names[..k].contains(n) {
                    t.bad(rule, format!("`{}` names `{n}` twice: `{c}`", d.key));
                    return None;
                }
                if self.syntax.attrs[..at].iter().any(|e| c.axes(e.key).is_ok_and(|ns| ns.contains(n))) {
                    t.bad(rule, format!("two attributes name the axis `{n}`: `{c}`"));
                    return None;
                }
                if let Some((_, s)) = having.iter().zip(inputs).find(|(h, s)| !**h && s.axis(n).is_some()) {
                    t.bad(rule, format!("`{}` axis `{n}` must not be in an operand that the definition gives no `{}`: `{s}`", d.key, d.key));
                    return None;
                }
                let of: Vec<_> = having.iter().zip(inputs).filter(|(h, _)| **h).map(|(_, s)| s).collect();
                let whole = self.rule_of(d.key) == AxisRule::Whole;
                if of.iter().any(|s| s.axis(n).is_none()) {
                    // with several names, a help `key=name` would leave out the others
                    let meant = (if names.len() == 1 { d.key } else { "" }, n);
                    let free: Vec<&Name> = of[0].axes.iter().map(|a| &a.name).filter(|a| of.iter().all(|s| s.axis(a).is_some())).collect();
                    match (&of[..], whole) {
                        ([s], true) => t.no_axis(rule, format!("axis `{n}` must exist and be neither split nor padded: `{s}`"), meant, free.iter().copied()),
                        ([s], false) => t.no_axis(rule, format!("`{}` axis `{n}` must be in the input: `{s}`", d.key), meant, free.iter().copied()),
                        (all, _) => t.no_axis(rule, format!("`{}` axis `{n}` must be in {} inputs: {}", d.key, if all.len() == 2 { "both" } else { "all" }, codes(inputs)), meant, free.iter().copied()),
                    }
                    if whole && self.replaced(d.key).is_none() {
                        continue;
                    }
                    return None;
                }
                // inputs that split it differently are reported above, so the first one says how it is split
                for (k, (s, a)) in of.iter().filter_map(|s| Some((s, s.axis(n)?))).enumerate() {
                    match self.rule_of(d.key) {
                        AxisRule::Whole if !a.is_whole() => t.bad(rule, format!("axis `{n}` must exist and be neither split nor padded: `{s}`")),
                        AxisRule::Sum if k == 0 => summed.push(a),
                        _ => {}
                    }
                }
            }
        }
        Some(summed)
    }

    /// Checks the axes that `*` stands for. Gives the ones that are summed away.
    fn other_axes<'s>(&self, c: &Op, inputs: &'s [State], t: &mut InferredResult) -> Vec<&'s Axis> {
        let rule = self.broken.0;
        let mut summed = vec![];
        for (o, s) in self.operands.iter().zip(inputs) {
            for a in s.axes.iter().filter(|a| c.key_of(&a.name) == REST) {
                match self.rule_of(REST) {
                    _ if !o.pattern.rest => t.bad(rule, format!("the definition of `{}` allows no axis `{}` in `{}`: `{s}`", self.syntax.name, a.name, o.name)),
                    AxisRule::Whole if !a.is_whole() => t.bad(rule, format!("`{}` works only if no axis is split or padded: `{s}`", self.syntax.name)),
                    AxisRule::Sum => summed.push(a),
                    _ => {}
                }
            }
        }
        summed
    }

    /// `k ≤ over`: the new axis fits into the place of the old one, which is one of `whole`.
    fn replaced_fit(&self, c: &Op, whole: &State, inputs: &[State], t: &mut InferredResult) -> Option<()> {
        let rule = self.broken.0;
        for a in &whole.axes {
            let Some((name, size)) = self.replaced(c.key_of(&a.name)).map(|k| new_axis(c, k)) else { continue };
            if whole.axis(name).is_some() {
                t.bad(rule, format!("the new axis must have another name than the axes of the input, found `{name}`: {}", codes(inputs)));
                return None;
            }
            if matches!(a.size, Size::Exact(n) if size > n) {
                t.bad(rule, format!("the new axis `{name}:{size}` must not be longer than `{a}`"));
            }
            if a.size.bound().is_some() {
                t.bad(rule, format!("the new axis `{name}:{size}` could be longer than `{a}`, whose size is known only when the program starts"));
            }
        }
        Some(())
    }
}

fn new_axis<'o>(c: &'o Op, key: &str) -> (&'o Name, usize) {
    c.new_axis(key).expect("the kind is that of a new axis")
}

/// `linear` lists the operands that can be partial sums together. `None` if the sum of what the devices compute would not be the result: for a
/// digit, exactly the operands of one list must be partial sums, and it must not split any other.
fn still_partial(linear: &[Vec<usize>], inputs: &[State]) -> Option<Vec<Digit>> {
    let mut all: Vec<Digit> = vec![];
    for d in inputs.iter().flat_map(|s| &s.partial) {
        let summed: Vec<usize> = (0..inputs.len()).filter(|k| inputs[*k].partial.contains(d)).collect();
        let same = |s: &State| s.split().chain(&s.partial).all(|e| !d.overlaps(e));
        if !linear.contains(&summed) || inputs.iter().enumerate().any(|(k, s)| !summed.contains(&k) && !same(s)) {
            return None;
        }
        if !all.contains(d) {
            all.push(d.clone());
        }
    }
    Some(all)
}

/// If [`still_partial`] is `None`: the fewest operands that must be reduced, and one that could be reduced in place of them.
///
/// For `add a, b` with a partial `b`, it is `b`. For `mul a, b` with two partial sums, it is `b`, or `a` in place of it.
fn to_reduce(linear: &[Vec<usize>], inputs: &[State]) -> (Vec<usize>, Option<usize>) {
    let partial: Vec<usize> = (0..inputs.len()).filter(|k| !inputs[*k].partial.is_empty()).collect();
    let mut ways: Vec<Vec<usize>> = vec![];
    for kept in linear {
        let sums: Vec<usize> = partial.iter().copied().filter(|k| !kept.contains(k)).collect();
        let mut then = inputs.to_vec();
        sums.iter().for_each(|k| then[*k].partial.clear());
        if !ways.contains(&sums) && still_partial(linear, &then).is_some() {
            ways.push(sums);
        }
    }
    ways.sort_by_key(|sums| sums.len());
    let or = match &ways[..] {
        [a, b, ..] if a.len() == 1 && b.len() == 1 => Some(b[0]),
        _ => None,
    };
    (ways.into_iter().next().unwrap_or(partial), or)
}

/// The axes of `a`, then those only in `b`.
pub(super) fn append(mut a: Vec<Axis>, b: Vec<Axis>) -> Vec<Axis> {
    for x in b {
        if a.iter().all(|y| y.name != x.name) {
            a.push(x);
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Of three operands, a and c together and b alone can be partial sums, as in a · b + c.
    #[test_case(["{t:4} f64 +chip", "{t:4} f64", "{t:4} f64 +chip"] => Some("chip".to_string()); "those that belong together")]
    #[test_case(["{t:4} f64 +chip +node", "{t:4} f64", "{t:4} f64 +node +chip"] => Some("chip node".to_string()); "over two digits")]
    #[test_case(["{t:4} f64 +chip", "{t:4} f64 +node", "{t:4} f64 +chip"] => Some("chip node".to_string()); "each over a digit of its own")]
    #[test_case(["{t:4} f64", "{t:4} f64", "{t:4} f64"] => Some(String::new()); "none")]
    #[test_case(["{t:4} f64 +chip", "{t:4} f64", "{t:4} f64"] => None; "one without the other")]
    #[test_case(["{t:4} f64 +chip", "{t:4} f64 +chip", "{t:4} f64 +chip"] => None; "one too many")]
    #[test_case(["{t:4} f64", "{t:4} f64 +chip", "{h:4/chip} f64"] => None; "the digit splits another")]
    #[test_case(["{t:4} f64", "{t:4} f64 +chip", "{h:4/chip.b} f64"] => None; "a part of the digit splits another")]
    #[test_case(["{t:4} f64", "{t:4} f64 +chip", "{h:4/node} f64"] => Some("chip".to_string()); "another digit splits another")]
    fn partial_operands(types: [&str; 3]) -> Option<String> {
        let inputs = types.map(|t| State::of(&t.parse().unwrap()));
        still_partial(&[vec![0, 2], vec![1]], &inputs).map(|all| all.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "))
    }

    #[test_case(&[&[0, 1]], &["{t:4} f64 +chip", "{t:4} f64"] => (vec![0], None); "a sum and a whole value")]
    #[test_case(&[&[0, 1]], &["{t:4} f64 +chip", "{t:4} f64 +node"] => (vec![0, 1], None); "sums over other levels")]
    #[test_case(&[&[0], &[1]], &["{t:4} f64 +chip", "{t:4} f64 +chip"] => (vec![1], Some(0)); "a product of two sums")]
    #[test_case(&[&[0], &[1]], &["{t:4} f64 +chip", "{h:4/chip} f64"] => (vec![0], None); "a sum times a piece")]
    #[test_case(&[&[0]], &["{t:4} f64 +chip", "{t:4} f64 +chip"] => (vec![1], None); "only the first can be a sum")]
    #[test_case(&[&[0], &[1, 2]], &["{t:4} f64 +chip", "{t:4} f64 +chip", "{t:4} f64 +chip"] => (vec![0], None); "one and not two")]
    fn what_must_be_reduced(linear: &[&[usize]], types: &[&str]) -> (Vec<usize>, Option<usize>) {
        let linear: Vec<Vec<usize>> = linear.iter().map(|l| l.to_vec()).collect();
        to_reduce(&linear, &types.iter().map(|t| State::of(&t.parse().unwrap())).collect::<Vec<_>>())
    }

    /// Whatever the rule of the axes is. One name in two attributes is another mistake.
    #[test_case("matmul a[t, h, u], b[t, h, u] contract=h" => ""; "once")]
    #[test_case("matmul a[t, h, u], b[t, h, u] contract=h,h" => "OP1 `contract` names `h` twice: `matmul a[t, h, u], b[t, h, u] contract=h,h`"; "summed")]
    #[test_case("best x[t, h, u] over=h,u,h" => "OP1 `over` names `h` twice: `best x[t, h, u] over=h,u,h`"; "not next to each other")]
    #[test_case("order x[t, h, u] by=h,h then=t" => "OP1 `by` names `h` twice: `order x[t, h, u] by=h,h then=t`"; "kept")]
    #[test_case("order x[t, h, u] by=h then=t,h" => "OP1 two attributes name the axis `h`: `order x[t, h, u] by=h then=t,h`"; "in two attributes")]
    fn an_axis_twice(line: &str) -> String {
        for def in ["best x{*, over...} → {*} whole over", "order x{*, by..., then...} → {*, by..., then...} keep by, keep then"] {
            crate::ops::register(def.parse::<OpDef>().unwrap()).unwrap();
        }
        let op: Op = line.parse().unwrap();
        let types = ["{t:4, h:6, u:2} f64"; 2].map(|t| t.parse::<Type>().unwrap());
        let made: Vec<&Type> = types.iter().take(op.operands().len()).collect();
        op.infer_result(&made).broken.iter().map(|b| format!("{} {}", b.rule, b.detail)).collect::<Vec<_>>().join(", ")
    }

    #[test_case("mul a[t], b[t]" => ["`a` and `b` are partial sums, and one of them must be reduced before it is read: `{t:4} f64 +chip`"]; "either")]
    #[test_case("mul a[t], a[t]" => ["`a` is a partial sum and must be reduced before it is read: `{t:4} f64 +chip`"]; "one value twice")]
    #[test_case("add_mul a[t], a[t], a[t]" => ["`a` is a partial sum and must be reduced before it is read: `{t:4} f64 +chip`"]; "one value in every place")]
    #[test_case("scaled a[t], a[t], a[t]" => ["`a` is a partial sum and must be reduced before it is read: `{t:4} f64 +chip`"]; "one value in two places that cannot be sums")]
    #[test_case("div a[t], b[t]" => ["`b` is a partial sum and must be reduced before it is read: `{t:4} f64 +chip`"]; "only the divisor")]
    fn the_sum_is_named(line: &str) -> Vec<String> {
        for def in ["add_mul x{*}, y{*}, z{*} → {*} linear (x, z), linear (y, z)", "scaled x{*}, y{*}, z{*} → {*} linear x"] {
            crate::ops::register(def.parse::<OpDef>().unwrap()).unwrap();
        }
        let op: Op = line.parse().unwrap();
        let sum: Type = "{t:4} f64 +chip".parse().unwrap();
        op.infer_result(&vec![&sum; op.operands().len()]).broken.into_iter().map(|b| b.detail).collect()
    }

    /// Each mistake is told, also after one that leaves no result.
    #[test]
    fn a_partial_sum_does_not_hide_the_owners() {
        let op: Op = "add a[t], b[t]".parse().unwrap();
        let types = ["{t:4} f64 +chip @node:0", "{t:4} f64 @node:1"].map(|t| t.parse::<Type>().unwrap());
        let rules: Vec<_> = op.infer_result(&types.iter().collect::<Vec<_>>()).broken.iter().map(|b| b.rule).collect();
        assert_eq!(rules, [Rule::O3, Rule::O4]);
    }
}
