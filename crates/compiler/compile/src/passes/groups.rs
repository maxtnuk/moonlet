//! Which devices have a value, if the placement gives every group of them its own layers; and what is sent between groups.
//!
//! The placement speaks only of layers. The rest follows from who reads what:
//! - what belongs to a layer is where the layer is;
//! - what is computed from such values is where they are;
//! - what comes before them is where it is read, or on all devices if several groups read it.

use crate::mistake::Mistake;
use crate::passes::divide::lines;
use crate::passes::divided::*;
use crate::passes::links::Links;
use crate::placement::plan::*;
use crate::placement::Placement;
use crate::table::*;
use moonlet::Coord;
use moonlet_logical::flat;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Where a step of the placed function comes from.
pub(crate) struct Origin<'a> {
    pub(crate) step: &'a flat::Step,
    /// The layer that it is part of, if divided layers were written out one by one.
    pub(crate) layer: Option<usize>,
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
                return uses.iter().map(|k| read(match given(*k) {
                    None => *first,
                    Some(Argument::Shared(v) | Argument::Entry(v)) => v,
                })).collect();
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

fn makes(step: &Step) -> Vec<ValueId> {
    match step {
        Step::Pad { makes, .. } | Step::Repeat { makes, .. } => vec![*makes],
        Step::Compute { makes, .. } => makes.iter().map(|(v, _)| *v).collect(),
    }
}

/// Finds the place of every value of the function that is placed, and what has to be sent.
pub(crate) fn settle(placement: &Placement, plan: &Plan, links: &Links, function: &FunctionInfo, body: &mut Body, origins: &[Origin]) -> Vec<Mistake> {
    let Some(layers) = &plan.layers else { return vec![] };
    // all that can be wrong here comes from dividing the layers
    let at = |o: &Origin, message: String| Mistake { divided: lines(placement, plan, &[layers.extent()]), ..Mistake::at(&o.step.site, message) };
    let mut problems = vec![];
    let mut places: BTreeMap<ValueId, Place> = BTreeMap::new();
    for v in function.values.ids() {
        if let Some((_, l)) = function.values[v].entry.filter(|(a, _)| *a == layers.axis) {
            places.insert(v, Place { group: plan.group(l), why: Why::Layer(l) });
        }
    }
    // forwards: from what is read
    for (s, o) in body.steps.iter().zip(origins) {
        let layer = match s {
            Step::Repeat { axis, layers, .. } if plan.divides_layers(*axis) => layers.checked_sub(1),
            _ => o.layer,
        };
        let place = if let Some(l) = layer {
            Place { group: plan.group(l), why: Why::Layer(l) }
        } else {
            let mut found: BTreeMap<usize, ValueId> = BTreeMap::new();
            for r in reads(plan, s, None) {
                if let Some(g) = places.get(&r.value).and_then(|p| p.group) {
                    found.entry(g).or_insert(r.value);
                }
            }
            if found.len() > 1 {
                let all: Vec<String> = found.iter().map(|(g, v)| format!("{} is on {}", body.values[*v].name, plan.group_name(*g))).collect();
                let message = format!("{}: the placement does not say which devices compute '{}': {}, because these come from different layers", function.name, o.step, all.join(", "));
                problems.push(at(o, message).help("do it inside of a layer, or do not divide the layers"));
            }
            let Some((g, v)) = found.last_key_value() else { continue };
            Place { group: Some(*g), why: Why::Reads(*v) }
        };
        makes(s).into_iter().for_each(|v| {
            places.insert(v, place);
        });
    }
    // backwards: the others are where they are read
    let mut readers: BTreeMap<ValueId, BTreeSet<Option<usize>>> = BTreeMap::new();
    let needed = |readers: &BTreeMap<ValueId, BTreeSet<Option<usize>>>, all: &[ValueId]| {
        if all.contains(&body.returned) {
            return Place { group: None, why: Why::Returned };
        }
        let by: BTreeSet<Option<usize>> = all.iter().filter_map(|v| readers.get(v)).flatten().copied().collect();
        match by.first() {
            Some(Some(g)) if by.len() == 1 => Place { group: Some(*g), why: Why::Readers },
            Some(_) => Place { group: None, why: Why::Several },
            None => Place { group: None, why: Why::Unread },
        }
    };
    for s in body.steps.iter().rev() {
        let all = makes(s);
        let place = places.get(&all[0]).copied().unwrap_or_else(|| needed(&readers, &all));
        all.into_iter().for_each(|v| {
            places.insert(v, place);
        });
        for r in reads(plan, s, place.group).into_iter().filter(|r| r.layer.is_none()) {
            readers.entry(r.value).or_default().insert(r.by);
        }
    }
    for v in function.values.ids() {
        places.entry(v).or_insert_with(|| needed(&readers, &[v]));
    }
    places.into_iter().for_each(|(v, p)| body.values[v].place = p);

    let mut known: HashSet<(ValueId, Option<usize>, usize)> = HashSet::new();
    let mut unusable: BTreeSet<LevelId> = BTreeSet::new();
    for (s, o) in body.steps.iter().zip(origins) {
        for r in reads(plan, s, body.values[makes(s)[0]].place.group) {
            let from = r.layer.map_or(body.values[r.value].place.group, |l| plan.group(l));
            let (Some(from), Some(to)) = (from, r.by) else { continue };
            if from == to || !known.insert((r.value, r.layer, to)) {
                continue;
            }
            let send = Send { value: r.value, layer: r.layer, from, to };
            let level = plan.digits[plan.hops(from, to)[0].0].level;
            if let Err(why) = links.usable(plan, level) {
                if unusable.insert(level) {
                    problems.push(at(o, why).help("the layers next to each other are on different devices of this level, so it needs links"));
                }
            }
            body.sends.push(send);
        }
    }
    problems
}

impl Plan {
    pub(crate) fn divides_layers(&self, axis: AxisId) -> bool {
        self.layers.as_ref().is_some_and(|l| l.axis == axis)
    }

    /// The number of the group of devices that computes a layer.
    pub(crate) fn group(&self, layer: usize) -> Option<usize> {
        let mut end = 0;
        self.layers.as_ref()?.blocks.iter().position(|n| {
            end += n;
            layer < end
        })
    }

    /// A group as one number for each digit that tells groups apart.
    pub(crate) fn numbers(&self, mut group: usize) -> Vec<(DigitId, usize)> {
        let digits = self.layers.iter().flat_map(|l| l.digits.iter().rev());
        let mut all: Vec<_> = digits.map(|d| {
            let n = self.digits[*d].count;
            let k = group % n;
            group /= n;
            (*d, k)
        }).collect();
        all.reverse();
        all
    }

    /// The digits in which two groups differ, and the numbers of both.
    pub(crate) fn hops(&self, from: usize, to: usize) -> Vec<(DigitId, usize, usize)> {
        self.numbers(from).into_iter().zip(self.numbers(to)).filter(|(a, b)| a.1 != b.1).map(|((d, a), (_, b))| (d, a, b)).collect()
    }

    /// `@node:1 @chip:0` as the IR has it.
    pub(crate) fn owner(&self, group: Option<usize>) -> Vec<Coord> {
        let Some(g) = group else { return vec![] };
        self.numbers(g).into_iter().map(|(d, index)| Coord { digit: self.names(&[d]).remove(0), index }).collect()
    }

    pub(crate) fn group_name(&self, group: usize) -> String {
        let all: Vec<String> = self.owner(Some(group)).iter().map(|c| c.to_string()).collect();
        if all.is_empty() { "all devices".to_string() } else { all.join(" ") }
    }
}
