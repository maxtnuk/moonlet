//! The pass `locate`: which devices have a value, if the placement gives every group of them its own layers; and what is sent between
//! groups.
//!
//! The placement speaks only of layers. The rest follows from who reads what:
//! - what belongs to a layer is where the layer is;
//! - what is computed from such values is where they are;
//! - what comes before them is where it is read, or on all devices if several groups read it.

use crate::mistake::Mistake;
use crate::pass::{Context, Outcome};
use crate::passes::blame::lines;
use crate::passes::divided::{Argument, Body, Divided, Place, Send, Step, Why, TOP};
use crate::placement::plan::Plan;
use crate::table::{LevelId, ValueId};
use moonlet_logical::MAX_PROBLEMS;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// See [`Place`] and [`Send`].
pub(crate) fn run(cx: &Context, mut ir: Divided) -> Outcome<Divided> {
    let Some(layers) = &ir.plan.layers else { return Ok((ir, vec![])) };
    let mut problems = vec![];
    let mut places = of_layers(&ir);
    forwards(&ir, &mut places, &mut problems);
    backwards(&ir, &mut places);
    let sends = sends(&ir, &places, &mut problems);
    if !problems.is_empty() {
        // all that can be wrong here comes from dividing the layers
        let divided = lines(&cx.placement, &ir.plan, &[layers.extent()]);
        problems.iter_mut().for_each(|m| m.divided = divided.clone());
        problems.truncate(MAX_PROBLEMS);
        return Err(problems);
    }
    let body = &mut ir.bodies[TOP];
    places.into_iter().for_each(|(v, p)| body.values[v].place = p);
    body.sends = sends;
    Ok((ir, vec![]))
}

type Places = BTreeMap<ValueId, Place>;

/// Inputs that belong to one layer, because the layers were written out one by one.
fn of_layers(ir: &Divided) -> Places {
    let inputs = &ir.plan.functions[TOP].values;
    let layer = |v: ValueId| inputs[v].entry.filter(|(a, _)| ir.plan.divides_layers(*a)).map(|(_, l)| l);
    inputs.ids().filter_map(|v| Some((v, at_layer(&ir.plan, layer(v)?)))).collect()
}

fn at_layer(plan: &Plan, l: usize) -> Place {
    Place { group: plan.group(l), why: Why::Layer(l) }
}

/// What is computed in a layer, or from what only some devices have.
fn forwards(ir: &Divided, places: &mut Places, problems: &mut Vec<Mistake>) {
    let body = &ir.bodies[TOP];
    for (k, s) in body.steps.iter().enumerate() {
        let layer = match s {
            Step::Repeat { axis, layers, .. } if ir.plan.divides_layers(*axis) => layers.checked_sub(1),
            _ => ir.layer(TOP, k),
        };
        let place = if let Some(l) = layer {
            at_layer(&ir.plan, l)
        } else {
            let found = groups_read(&ir.plan, s, places);
            if found.len() > 1 {
                problems.push(several(ir, k, &found));
            }
            let Some((g, v)) = found.last_key_value() else { continue };
            Place { group: Some(*g), why: Why::Reads(*v) }
        };
        places.extend(s.makes().into_iter().map(|v| (v, place)));
    }
}

/// The groups that have what a step reads, and the first such value of each.
fn groups_read(plan: &Plan, step: &Step, places: &Places) -> BTreeMap<usize, ValueId> {
    let mut found = BTreeMap::new();
    for r in reads(plan, step, None) {
        if let Some(g) = places.get(&r.value).and_then(|p| p.group) {
            found.entry(g).or_insert(r.value);
        }
    }
    found
}

/// Step number `step` needs values of several groups.
fn several(ir: &Divided, step: usize, found: &BTreeMap<usize, ValueId>) -> Mistake {
    let all: Vec<String> = found.iter().map(|(g, v)| format!("{} is on {}", ir.bodies[TOP].values[*v].name, ir.plan.group_name(*g))).collect();
    let (name, s) = (&ir.plan.functions[TOP].name, ir.origin(TOP, step));
    let message = format!("{name}: the placement does not say which devices compute '{s}': {}, because these come from different layers", all.join(", "));
    Mistake::at(&s.site, message).help("do it inside of a layer, or do not divide the layers")
}

/// The others are where they are read.
fn backwards(ir: &Divided, places: &mut Places) {
    let body = &ir.bodies[TOP];
    let mut readers: Readers = BTreeMap::new();
    for s in body.steps.iter().rev() {
        let all = s.makes();
        // the results of one step are at one place
        let place = places.get(&all[0]).copied().unwrap_or_else(|| needed(body, &readers, &all));
        places.extend(all.into_iter().map(|v| (v, place)));
        for r in reads(&ir.plan, s, place.group).into_iter().filter(|r| r.layer.is_none()) {
            readers.entry(r.value).or_default().insert(r.by);
        }
    }
    for v in ir.plan.functions[TOP].values.ids() {
        places.entry(v).or_insert_with(|| needed(body, &readers, &[v]));
    }
}

/// The groups that read a value. `None`: all devices.
type Readers = BTreeMap<ValueId, BTreeSet<Option<usize>>>;

/// Where values have to be that are made together and that no layer says anything about.
fn needed(body: &Body, readers: &Readers, all: &[ValueId]) -> Place {
    if all.contains(&body.returned) {
        return Place { group: None, why: Why::Returned };
    }
    let by: BTreeSet<Option<usize>> = all.iter().filter_map(|v| readers.get(v)).flatten().copied().collect();
    match by.first() {
        Some(Some(g)) if by.len() == 1 => Place { group: Some(*g), why: Why::Readers },
        Some(_) => Place { group: None, why: Why::Several },
        None => Place { group: None, why: Why::Unread },
    }
}

/// What a group reads and only another one has: once for each group, in the order in which it is read.
fn sends(ir: &Divided, places: &Places, problems: &mut Vec<Mistake>) -> Vec<Send> {
    let mut all = vec![];
    let mut known: HashSet<(ValueId, Option<usize>, usize)> = HashSet::new();
    let mut unusable: BTreeSet<LevelId> = BTreeSet::new();
    for (k, s) in ir.bodies[TOP].steps.iter().enumerate() {
        for r in reads(&ir.plan, s, places[&s.makes()[0]].group) {
            let from = r.layer.map_or(places[&r.value].group, |l| ir.plan.group(l));
            let (Some(from), Some(to)) = (from, r.by) else { continue };
            if from == to || !known.insert((r.value, r.layer, to)) {
                continue;
            }
            let level = ir.plan.crosses(from, to);
            if let Err(why) = ir.links.usable(&ir.plan, level) && unusable.insert(level) {
                problems.push(Mistake::at(&ir.origin(TOP, k).site, why.to_string()).help("the layers next to each other are on different devices of this level, so it needs links"));
            }
            all.push(Send { value: r.value, layer: r.layer, from, to });
        }
    }
    all
}

/// One value that a step reads.
struct Read {
    value: ValueId,
    /// The value is a repeat, and this is the result of one of its layers. `None` for the last one.
    layer: Option<usize>,
    /// The group that reads it. `None`: all devices.
    by: Option<usize>,
}

/// All that a step reads, in the order in which its instructions do. `group` computes the step, if it is not a repeat of divided
/// layers.
fn reads(plan: &Plan, step: &Step, group: Option<usize>) -> Vec<Read> {
    let read = |value: ValueId| Read { value, layer: None, by: group };
    match step {
        Step::Pad { from, .. } => vec![read(*from)],
        Step::Compute { reads, .. } => reads.iter().map(|v| read(*v)).collect(),
        Step::Repeat { axis, layers, first, others, uses, makes, .. } => {
            let given = |k: usize| k.checked_sub(1).map(|k| others[k]);
            if !plan.divides_layers(*axis) {
                return uses.iter().map(|k| read(given(*k).map_or(*first, |a| a.value()))).collect();
            }
            let one = |l: usize, k: usize| {
                let (value, layer) = match given(k) {
                    None if l == 0 => (*first, None),
                    None => (*makes, Some(l - 1)),
                    Some(Argument::Shared(v)) => (v, None),
                    // it is loaded where the layer is
                    Some(Argument::Entry(_)) => return None,
                };
                Some(Read { value, layer, by: plan.group(l) })
            };
            (0..*layers).flat_map(|l| uses.iter().filter_map(move |k| one(l, *k))).collect()
        }
    }
}
