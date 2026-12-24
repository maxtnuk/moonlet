//! The pass `locate`, divided IR → divided IR: from what a device has of each value to which devices have it, and what they send.
//!
//! # Example
//!
//! `node: layer` gives every node its own layers of the program `stack` (see [`crate::passes`]). Before:
//!
//! ```text
//! # stack after divide
//!   x : {tok:8} f32 ^
//!       input: the placement divides none of its axes
//! …
//!   stack : {tok:8} f32 ^
//!       block, 3 times over layer, from x; every layer gives what it gets
//!       layers 0 to 1: on node:0
//!       layer 2: on node:1
//! ```
//!
//! After:
//!
//! ```text
//! # stack after locate
//!   x : {tok:8} f32 ^ @node:0
//!       input: the placement divides none of its axes
//!       on node:0: only these read it
//! …
//!   stack : {tok:8} f32 ^ @node:1
//!       block, 3 times over layer, from x; every layer gives what it gets
//!       layers 0 to 1: on node:0
//!       layer 2: on node:1
//!       layer 2 reads the result of layer 1: send from node:0 to node:1
//!       on node:1: where layer 2 is
//! ```
//!
//! If no layers are divided, it changes nothing.
//!
//! # What is decided here
//!
//! The placement speaks only of layers. The rest follows from who reads what:
//!
//! - what belongs to a layer is where the layer is;
//! - what is computed from such values is where they are;
//! - what comes before them is where it is read, or on all devices if several groups read it, and what is gathered of it is there too;
//! - what a group reads and does not have is sent to it, once.
//!
//! # What is not decided here
//!
//! - Which layers a group has: the placement says it, and [`crate::Placement::bind`] makes the blocks.
//! - What a device has of the axes of a value: `divide`.
//! - The `send` instructions, with their links: `lower`.

use crate::divided::{Argument, Body, Divided, Place, Repeat, Send, Step, Why, TOP};
use crate::error::Mistake;
use crate::pass::{Context, Outcome};
use crate::plan::Plan;
use crate::plan::table::{LevelId, ValueId};
use moonlet_logical::MAX_PROBLEMS;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// See [`Place`] and [`Send`].
pub(crate) fn run(_: &Context, mut ir: Divided) -> Outcome<Divided> {
    let Some(layers) = &ir.plan.layers else { return Ok((ir, vec![])) };
    let mut l = Locator::new(&ir);
    l.forwards();
    l.backwards();
    let sends = l.sends();
    let Locator { places, mut problems, .. } = l;
    if !problems.is_empty() {
        // all that can be wrong here comes from dividing the layers
        let divided = ir.plan.lines(&[layers.extent()]);
        problems.iter_mut().for_each(|m| m.divided = divided.clone());
        problems.truncate(MAX_PROBLEMS);
        return Err(problems);
    }
    let body = &mut ir.bodies[TOP];
    places.into_iter().for_each(|(v, p)| body.values[v].place = p);
    body.sends = sends;
    Ok((ir, vec![]))
}

impl Place {
    /// Where layer `l` is.
    fn of_layer(plan: &Plan, l: usize) -> Place {
        Place { group: plan.group(l), why: Why::Layer(l) }
    }
}

/// Finds the places of the values of the function that is placed.
struct Locator<'a> {
    ir: &'a Divided,
    /// Those that are known.
    places: BTreeMap<ValueId, Place>,
    problems: Vec<Mistake>,
}

impl<'a> Locator<'a> {
    /// Knows the inputs that belong to one layer, because the layers were written out one by one.
    fn new(ir: &'a Divided) -> Locator<'a> {
        let inputs = &ir.plan.functions[TOP].values;
        let layer = |v: ValueId| inputs[v].entries.iter().find(|(a, _)| ir.plan.divides_layers(*a)).map(|(_, l)| *l);
        let places = inputs.ids().filter_map(|v| Some((v, Place::of_layer(&ir.plan, layer(v)?)))).collect();
        Locator { ir, places, problems: vec![] }
    }

    /// What is computed in a layer, or from what only some devices have.
    fn forwards(&mut self) {
        let (ir, plan) = (self.ir, &self.ir.plan);
        for (k, s) in ir.bodies[TOP].steps.iter().enumerate() {
            let layer = match s {
                Step::Repeat(r) if plan.divides_layers(r.axis) => r.layers.checked_sub(1),
                _ => ir.layer(TOP, k),
            };
            let place = if let Some(l) = layer {
                Place::of_layer(plan, l)
            } else {
                let found = self.groups_read(s);
                if found.len() > 1 {
                    self.problems.push(self.several(k, &found));
                }
                let Some((g, v)) = found.last_key_value() else { continue };
                Place { group: Some(*g), why: Why::Reads(*v) }
            };
            self.places.extend(s.makes().into_iter().map(|v| (v, place)));
        }
    }

    /// The groups that have what a step reads, and the first such value of each.
    fn groups_read(&self, step: &Step) -> BTreeMap<usize, ValueId> {
        let mut found = BTreeMap::new();
        for r in self.ir.plan.reads(step, None) {
            if let Some(g) = self.places.get(&r.value).and_then(|p| p.group) {
                found.entry(g).or_insert(r.value);
            }
        }
        found
    }

    /// Step number `step` needs values of several groups.
    fn several(&self, step: usize, found: &BTreeMap<usize, ValueId>) -> Mistake {
        let ir = self.ir;
        let all: Vec<String> = found.iter().map(|(g, v)| format!("{} is on {}", ir.bodies[TOP].values[*v].name, ir.plan.group_name(*g))).collect();
        let (name, s) = (&ir.plan.functions[TOP].name, ir.origin(TOP, step));
        let message = format!("{name}: the placement does not say which devices compute '{s}': {}, because these come from different layers", all.join(", "));
        Mistake::at(&s.site, message).help("do it inside of a layer, or do not divide the layers")
    }

    /// The others are where they are read.
    fn backwards(&mut self) {
        let (body, plan) = (&self.ir.bodies[TOP], &self.ir.plan);
        // the groups that read a value. `None`: all devices
        let mut readers: BTreeMap<ValueId, BTreeSet<Option<usize>>> = BTreeMap::new();
        for s in body.steps.iter().rev() {
            let all = s.makes();
            if let Step::Gather { from, makes, .. } = s && !self.places.contains_key(makes) {
                // all that have the pieces gather them together, so it is where they are, and both are where any of the two is read
                let mut by = readers.get(makes).cloned().unwrap_or_default();
                if body.returned.iter().any(|r| r.value == *makes) {
                    by.insert(None);
                }
                readers.entry(*from).or_default().append(&mut by);
                continue;
            }
            // the results of one step are at one place
            let place = self.places.get(&all[0]).copied().unwrap_or_else(|| body.needed(&readers, &all));
            self.places.extend(all.into_iter().map(|v| (v, place)));
            for r in plan.reads(s, place.group).into_iter().filter(|r| r.layer.is_none()) {
                readers.entry(r.value).or_default().insert(r.by);
            }
        }
        for v in plan.functions[TOP].values.ids() {
            self.places.entry(v).or_insert_with(|| body.needed(&readers, &[v]));
        }
        for s in &body.steps {
            let Step::Gather { from, makes, .. } = s else { continue };
            let there = self.places[from];
            self.places.entry(*makes).or_insert_with(|| Some(body.needed(&readers, &[*makes])).filter(|p| p.group == there.group).unwrap_or(there));
        }
    }

    /// What a group reads and only another one has: once for each group, in the order in which it is read.
    fn sends(&mut self) -> Vec<Send> {
        let (ir, plan) = (self.ir, &self.ir.plan);
        let mut all = vec![];
        let mut known: HashSet<(ValueId, Option<usize>, usize)> = HashSet::new();
        let mut unusable: BTreeSet<LevelId> = BTreeSet::new();
        for (k, s) in ir.bodies[TOP].steps.iter().enumerate() {
            for r in plan.reads(s, self.places[&s.makes()[0]].group) {
                let from = r.layer.map_or(self.places[&r.value].group, |l| plan.group(l));
                let (Some(from), Some(to)) = (from, r.by) else { continue };
                if from == to || !known.insert((r.value, r.layer, to)) {
                    continue;
                }
                let level = plan.crosses(from, to);
                if let Err(why) = ir.links.usable(plan, level) && unusable.insert(level) {
                    self.problems.push(Mistake::at(&ir.origin(TOP, k).site, why.to_string()).help("the layers next to each other are on different devices of this level, so it needs links"));
                }
                all.push(Send { value: r.value, layer: r.layer, from, to });
            }
        }
        all
    }
}

impl Body {
    /// Where values have to be that are made together and that no layer says anything about. `readers`: the groups that read each value.
    fn needed(&self, readers: &BTreeMap<ValueId, BTreeSet<Option<usize>>>, all: &[ValueId]) -> Place {
        if self.returned.iter().any(|r| all.contains(&r.value)) {
            return Place { group: None, why: Why::Returned };
        }
        let by: BTreeSet<Option<usize>> = all.iter().filter_map(|v| readers.get(v)).flatten().copied().collect();
        match by.first() {
            Some(Some(g)) if by.len() == 1 => Place { group: Some(*g), why: Why::Readers },
            Some(_) => Place { group: None, why: Why::Several },
            None => Place { group: None, why: Why::Unread },
        }
    }
}

/// One value that a step reads.
struct Read {
    value: ValueId,
    /// The value is a repeat, and this is the result of one of its layers. `None` for the last one.
    layer: Option<usize>,
    /// The group that reads it. `None`: all devices.
    by: Option<usize>,
}

impl Plan {
    /// All that a step reads, in the order in which its instructions do. `group` computes the step, if it is not a repeat of divided
    /// layers.
    fn reads(&self, step: &Step, group: Option<usize>) -> Vec<Read> {
        let read = |value: ValueId| Read { value, layer: None, by: group };
        match step {
            Step::Pad { from, .. } | Step::Gather { from, .. } => vec![read(*from)],
            Step::Compute { reads, .. } => reads.iter().map(|v| read(*v)).collect(),
            Step::Repeat(r @ Repeat { axis, layers, first, uses, makes, .. }) => {
                if !self.divides_layers(*axis) {
                    return uses.iter().map(|k| read(r.given(*k).map_or_else(|a| a.value(), |k| first[k]))).collect();
                }
                let one = |l: usize, k: usize| {
                    let (value, layer) = match r.given(k) {
                        Ok(k) if l == 0 => (first[k], None),
                        Ok(k) => (makes[k], Some(l - 1)),
                        Err(Argument::Shared(v) | Argument::Lookup(v)) => (v, None),
                        // it is loaded where the layer is
                        Err(Argument::Entry(_)) => return None,
                    };
                    Some(Read { value, layer, by: self.group(l) })
                };
                (0..*layers).flat_map(|l| uses.iter().filter_map(move |k| one(l, *k))).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, divided, value};
    use test_case::test_case;

    /// Two nodes with a layer each, or `layers` of them. `c` is read by every layer.
    fn model(before: &str, after: &str, layers: usize) -> String {
        format!("g(x, w, c):\n  return x * w * c\n\nf(x : {{t:8}}, c : {{t}}, w : {{layer:{layers}, t}}):\n  a = {before}\n  y = repeat g over layer (a ; w, c)\n  return {after}\n")
    }

    fn located(model: &str) -> Divided {
        crate::passes::testing::located(&context(2, 2, "  node: layer"), model)
    }

    #[test_case("a", Some(0), Why::Readers; "before the layers, only the first one reads it")]
    #[test_case("c", None, Why::Several; "every layer reads it")]
    #[test_case("x", Some(0), Why::Readers; "it is read where the value is that is made of it")]
    #[test_case("y", Some(1), Why::Layer(1); "the last layer")]
    #[test_case("unread", None, Why::Unread; "nothing reads it")]
    fn places(name: &str, group: Option<usize>, why: Why) {
        let ir = located(&model("silu(x)", "silu(y)", 2).replace("  a = ", "  unread = x + c\n  a = ").replace("unread = x + c", "unread = silu(c)"));
        assert_eq!(ir.bodies[TOP].values[value(&ir, name)].place, Place { group, why });
    }

    #[test]
    fn what_is_computed_from_a_layer_is_where_it_is() {
        let ir = located(&model("silu(x)", "silu(y)", 2));
        let y = value(&ir, "y");
        assert_eq!(ir.bodies[TOP].values[ir.bodies[TOP].returned[0].value].place, Place { group: Some(1), why: Why::Reads(y) });
    }

    /// What a group has already is not sent, and what it reads twice is sent once.
    #[test]
    fn values_that_are_sent() {
        let sends = |m: &str| located(m).bodies[TOP].sends.iter().map(|s| (s.layer, s.from, s.to)).collect::<Vec<_>>();
        assert_eq!(sends(&model("silu(x)", "silu(y)", 2)), [(Some(0), 0, 1)]);
        assert_eq!(sends(&model("silu(x)", "silu(y)", 6)), [(Some(2), 0, 1)]);
    }

    #[test]
    fn one_group_has_all_layers() {
        let cx = context(1, 2, "  node: layer");
        let ir = crate::passes::testing::located(&cx, &model("silu(x)", "silu(y)", 2));
        assert_eq!(ir.bodies[TOP].sends, []);
        assert_eq!(ir.bodies[TOP].values[value(&ir, "a")].place, Place { group: Some(0), why: Why::Readers });
    }

    #[test]
    fn a_result_that_no_layer_is_needed_for() {
        let ir = located(&model("silu(x)", "silu(a)", 2));
        assert_eq!(ir.bodies[TOP].values[ir.bodies[TOP].returned[0].value].place, Place { group: None, why: Why::Returned });
    }

    /// Whoever has the pieces gathers them. Layer 0 needs all of `c`, and the others read pieces of it, or nothing does.
    #[test_case("c", None, Why::Several; "also on the other node")]
    #[test_case("silu(x)", Some(0), Why::Readers; "only where all of it is needed")]
    fn what_is_gathered(other: &str, group: Option<usize>, why: Why) {
        let model = format!("a(x, w, c):\n  return x * w * softmax(c, over=t)\n\nb(x, w, c):\n  return x * w * c\n\nf(x : {{t:8}}, c : {{t}}, w : {{layer:2, t}}):\n  y = repeat a over layer[0..0] (x ; w, c)\n  return repeat b over layer[1..1] (y ; w, {other})\n");
        let ir = crate::passes::testing::located(&context(2, 2, "  node: layer\n  chip: t"), &model);
        let body = &ir.bodies[TOP];
        let (from, makes) = body.steps.iter().find_map(|s| if let Step::Gather { from, makes, .. } = s { Some((*from, *makes)) } else { None }).unwrap();
        assert_eq!((body.values[from].place, body.values[makes].place.group), (Place { group, why }, group));
    }

    /// All devices have a result that does not come from a layer, also if only one group reads it.
    #[test]
    fn what_is_gathered_and_returned() {
        let cx = context(2, 2, "  node: layer\n  chip: t\n  z → whole");
        let ir = crate::passes::testing::located(&cx, "a(x, w, z):\n  return x * w * softmax(z, over=t)\n\nf(x : {t:8}, w : {layer:1, t}):\n  z = silu(x)\n  y = repeat a over layer (x ; w, z)\n  return y, z\n");
        let gathered: Vec<_> = ir.bodies[TOP].steps.iter().filter_map(|s| if let Step::Gather { from, makes, .. } = s { Some([*from, *makes].map(|v| ir.bodies[TOP].values[v].place.group)) } else { None }).collect();
        assert_eq!(gathered, [[None, None]]);
    }

    /// Without layers of its own, nothing is said of a group.
    #[test]
    fn layers_that_are_not_divided() {
        let cx = context(2, 2, "  chip: t");
        let before = divided(&cx, &model("silu(x)", "silu(y)", 2));
        assert_eq!(run(&cx, before.clone()).unwrap().0, before);
    }

    #[test]
    fn the_first_value_of_every_group_is_named() {
        let ir = divided(&context(2, 2, "  node: layer"), &model("silu(x)", "a + y", 2));
        let (a, y) = (value(&ir, "a"), value(&ir, "y"));
        let last = ir.bodies[TOP].steps.last().unwrap();
        let places = BTreeMap::from([(a, Place::of_layer(&ir.plan, 0)), (y, Place::of_layer(&ir.plan, 1))]);
        let l = Locator { ir: &ir, places, problems: vec![] };
        let found = l.groups_read(last);
        assert_eq!(found, BTreeMap::from([(0, a), (1, y)]));
        let m = l.several(ir.bodies[TOP].steps.len() - 1, &found);
        assert!(m.problem.message.contains("a is on node:0, y is on node:1"), "{m:?}");
    }
}
