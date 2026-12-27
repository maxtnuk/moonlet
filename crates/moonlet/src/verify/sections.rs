//! See SPEC-PROVISIONAL 2. Provisional, like the syntax.

use crate::text::code::codes;
use super::{Checker, Rule, State, SystemFinding, SystemReport};
use crate::error::TopologyError;
use crate::ops::Kind;
use crate::program::parts::Parts;
use crate::topology::{Graph, Topology};
use crate::types::{BinaryName, Name, Type, Value};
use crate::sections::Devices;
use crate::topology::route::Net;
use std::collections::HashSet;

impl Parts<'_> {
    /// GR1 · GR2 · GR3. If one of these rules is broken, the other rules cannot be checked.
    pub(super) fn heads(&self, titles: &[usize], report: &mut SystemReport) -> Vec<Option<Devices>> {
        let parts = &self.parts;
        let mut bad = |k: usize, rule: Rule, detail: String| report.violations.push(SystemFinding { rule, line: titles[k], at: None, detail, help: None });
        let mut out: Vec<Option<Devices>> = vec![];
        for (k, p) in parts.iter().enumerate() {
            let Some(h) = p.head else {
                if parts.len() > 1 {
                    bad(k, Rule::GR1, "every program must have a name if there are several".to_string());
                }
                out.push(None);
                continue;
            };
            if parts[..k].iter().any(|q| q.name() == Some(&h.name)) {
                bad(k, Rule::GR1, format!("names of programs must be unique, but there is another `{}`", h.name));
            }
            let devices = h.on.devices(self.topology).map_err(|e| bad(k, Rule::GR2, e.to_string())).ok();
            let twice = devices.iter().flat_map(|d| &d.elements).find_map(|e| {
                let other = out.iter().position(|o| o.as_ref().is_some_and(|o| o.elements.contains(e)))?;
                Some((e, parts[other].name()?))
            });
            if let Some((e, other)) = twice {
                bad(k, Rule::GR3, format!("a device must be in one program only, but `{e}` is in `{other}` too"));
            }
            out.push(devices);
        }
        out
    }
}

/// GR5 · GR6 · F5 and F8 across programs · MV1 – MV4, as (program, finding).
pub(super) fn across(t: &Topology, devices: &[Option<Devices>], all: &[Checker]) -> Result<Vec<(usize, SystemFinding)>, TopologyError> {
    let mut out = vec![];
    if all.iter().flat_map(|c| &c.all).all(|p| !matches!(p.instr.op.kind(), Kind::Move { .. }) && p.instr.after.iter().all(|r| r.section.is_none())) {
        return Ok(out);
    }
    let named = |name: &Name| all.iter().position(|c| c.part.name() == Some(name));
    let graph = t.graph()?;
    let net = Net::new(&graph);
    for (k, c) in all.iter().enumerate() {
        for (i, p) in c.all.iter().enumerate() {
            let mut bad = |rule: Rule, detail: String| out.push((k, c.finding(i, rule, detail)));
            let from = if let Kind::Move { from, .. } = p.instr.op.kind() { Some(from) } else { None };
            for r in &p.instr.after {
                let Some(s) = &r.section else { continue };
                if from != Some(s) || c.part.name() == Some(s) {
                    bad(Rule::GR5, format!("only a `move` may wait for another program, and only for the one it gets its value from: `{r}`"));
                } else if named(s).is_some_and(|o| !all[o].by_id.contains_key(&(&r.binary, &r.id))) {
                    bad(Rule::F5, format!("there is no `{r}`, which is named in `after`"));
                }
            }
            let Kind::Move { x, from } = p.instr.op.kind() else { continue };
            let Some(o) = named(from).filter(|o| *o != k) else {
                bad(Rule::MV1, format!("`from={from}` must be another program of this file"));
                continue;
            };
            let sender = &all[o];
            let Some(makers) = sender.makers.get(x) else {
                bad(Rule::MV1, format!("the program `{from}` must make `{x}`"));
                continue;
            };
            let near = p.instr.after.iter().filter(|r| r.section.as_ref() == Some(from)).filter_map(|r| sender.by_id.get(&(&r.binary, &r.id))).flatten();
            if !near.copied().any(|m| makers.contains(&m) || sender.reaches(m, makers)) {
                bad(Rule::F8, format!("this line reads `{x}`, but does not wait for `{}`, which makes it", sender.at(makers[0])));
            }
            let Some(made) = sender.made(x) else { continue };
            value_fits(made, &p.instr.out, &mut bad);
            let (Some(sends), Some(gets)) = (&devices[o], &devices[k]) else { continue };
            link_fits(&graph, &net, from, (sends, gets), &p.binary, &mut bad);
        }
    }
    cycles(all, &named, &mut out);
    Ok(out)
}

/// MV2 · DT5 · MV3: `out` is `made` with other splits.
fn value_fits(made: &Type, out: &Value, bad: &mut dyn FnMut(Rule, String)) {
    let got = &out.ty;
    if !made.axes.iter().map(|a| (&a.name, a.size)).eq(got.axes.iter().map(|a| (&a.name, a.size))) {
        bad(Rule::MV2, format!("a `move` changes only how a value is split, so axes, sizes and padding must be those of `{made}`, found `{got}`"));
    }
    if made.elem != got.elem {
        bad(Rule::DT5, format!("`move` of this value gives `{}`, but the line says `{}` for `{}`; only `convert` changes the element type", made.elem, got.elem, out.name));
    }
    if !State::of(made).partial.is_empty() || !State::of(got).partial.is_empty() {
        bad(Rule::MV3, format!("a partial sum must be reduced before it is moved, and a `move` does not make one: `{made} → {got}`"));
    }
}

/// MV1 · MV4: the move is in a link kind on the way.
fn link_fits(graph: &Graph, net: &Net, from: &Name, (sends, gets): (&Devices, &Devices), link: &BinaryName, bad: &mut dyn FnMut(Rule, String)) {
    let [one] = &sends.elements[..] else {
        bad(Rule::MV1, format!("a `move` from a program on several devices is not supported yet, and `{from}` has {}", sends.elements.len()));
        return;
    };
    let number = |e| graph.elements.iter().position(|(x, _)| x == e).expect("devices are elements of the graph");
    let mut kinds: Vec<&str> = vec![];
    for to in &gets.elements {
        match net.path(number(one), number(to)) {
            Err(e) => bad(Rule::MV4, e.to_string()),
            Ok(path) => kinds.extend(path.iter().map(|(edge, _)| net.edges[*edge].0.as_str())),
        }
    }
    kinds.sort_unstable();
    kinds.dedup();
    if !kinds.is_empty() && !kinds.contains(&link.as_str()) {
        bad(Rule::MV4, format!("a `move` must be in a link kind on the way from `{one}` to the devices of this program, {}, but is in `{}`", codes(&kinds), link));
    }
}

/// GR6: a cycle of after that goes through several programs. F6 finds the others.
fn cycles(all: &[Checker], named: &dyn Fn(&Name) -> Option<usize>, out: &mut Vec<(usize, SystemFinding)>) {
    let next = |(k, i): (usize, usize)| -> Vec<(usize, usize)> {
        let refs = all[k].all[i].instr.after.iter().filter_map(|r| Some((r.section.as_ref().map_or(Some(k), named)?, (&r.binary, &r.id))));
        refs.flat_map(|(o, id)| all[o].by_id.get(&id).into_iter().flatten().map(move |j| (o, *j))).collect()
    };
    // the instructions that are done, and the way to the current one with what is left to visit
    let mut done = HashSet::new();
    for root in all.iter().enumerate().flat_map(|(k, c)| (0..c.all.len()).map(move |i| (k, i))) {
        let mut way = vec![(root, next(root))];
        while let Some((at, todo)) = way.last_mut() {
            let at = *at;
            let Some(p) = todo.pop() else {
                done.insert(at);
                way.pop();
                continue;
            };
            if done.contains(&p) {
                continue;
            }
            match way.iter().position(|(q, _)| *q == p) {
                None => way.push((p, next(p))),
                Some(start) if way[start..].iter().any(|(q, _)| q.0 != p.0) => {
                    let detail = format!("`after` leads back to this instruction through `{}` and other programs; it must not form a cycle", all[p.0].at(p.1));
                    out.push((at.0, all[at.0].finding(at.1, Rule::GR6, detail)));
                }
                Some(_) => {}
            }
        }
    }
}
