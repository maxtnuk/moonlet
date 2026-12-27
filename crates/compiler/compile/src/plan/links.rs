//! All of it is read from the topology. Nothing is weighed against anything else, and no time is estimated.

use crate::error::LinkError;
use crate::plan::Plan;
use crate::plan::table::{AxisId, DigitId, LevelId, Table};
use moonlet::error::TopologyError;
use moonlet::topology::route::Net;
use moonlet::topology::{Bandwidth, Graph, Link};
use moonlet::{counted, BinaryName, Name, Topology};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Links(Table<LevelId, Joint>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Joint {
    /// The link in the `level` line.
    pub(crate) link: Link,
    /// Why the whole level cannot communicate in one step. `None` if it can.
    unusable: Option<String>,
    /// None if one step is enough. An error if there are faster links that no stages can use: then it is one step too.
    stages: Result<Vec<Stage>, LinkError>,
}

/// These devices add up what they have, over this link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stage {
    pub(crate) link: Name,
    pub(crate) bw: Bandwidth,
    /// Numbers of devices within the level.
    pub(crate) groups: Vec<Vec<usize>>,
}

impl Links {
    /// All groups of a level must have the same number of members.
    pub(crate) fn of(topology: &Topology, plan: &Plan) -> Result<Links, TopologyError> {
        let graph = topology.graph()?;
        let devices = plan.levels.iter().map(|l| l.count).product();
        let speeds = Speeds::of(&graph, devices);
        let mut all = Table::new();
        let mut step = devices;
        for l in &graph.levels {
            step /= l.count;
            let groups: Vec<Vec<usize>> = (0..devices).filter(|d| d / step % l.count == 0).map(|d| (0..l.count).map(|k| d + k * step).collect()).collect();
            let other = topology.overrides.iter().find(|o| o.name == l.name && o.link.kind != l.link.kind);
            let unusable = if let Some(o) = other {
                Some(format!("`{}[{}]` has `{}` links and the others have `{}`, but the IR has one kind for all", o.name, o.index, o.link.kind, l.link.kind))
            } else if !graph.edges.iter().any(|e| e.link.kind == l.link.kind) {
                Some(format!("its links, `{}`, are replaced by others, and the IR cannot say which of them to use", l.link.kind))
            } else {
                groups.iter().find(|g| !speeds.joined(g)).map(|_| "the links do not join all of them".to_string())
            };
            let usable = unusable.is_none().then_some(&l.link);
            let _: LevelId = all.add(Joint { link: l.link.clone(), unusable, stages: speeds.stages(&groups, usable) });
        }
        Ok(Links(all))
    }

    pub(crate) fn joint(&self, l: LevelId) -> &Joint {
        &self.0[l]
    }

    /// In this order. No stages: in one step.
    ///
    /// Inner levels come first (rule L8). A sum over only a part of a level is made in one step, because the IR has stages only
    /// for all devices of a level.
    pub(crate) fn reduction(&self, plan: &Plan, partial: &[DigitId]) -> Result<Vec<(LevelId, &[Stage])>, LinkError> {
        let levels: BTreeSet<LevelId> = partial.iter().map(|d| plan.digits[*d].level).collect();
        let one = |l: LevelId| {
            let stages: &[Stage] = if plan.whole(l, partial) { self.0[l].stages.as_deref().unwrap_or_default() } else { &[] };
            if stages.is_empty() {
                self.usable(plan, l)?;
            }
            Ok((l, stages))
        };
        levels.into_iter().rev().map(one).collect()
    }

    /// Why a sum over all of a level does not use the faster links between some of its devices.
    pub(crate) fn unused(&self, l: LevelId) -> Option<&LinkError> {
        self.0[l].stages.as_ref().err()
    }

    /// Within an axis, the digits that count least come first, so that every step joins neighbouring pieces (rule AG3). If
    /// that leaves a choice, the inner level comes first, and then the axis whose name does.
    pub(crate) fn gathering(&self, plan: &Plan, axes: &[(AxisId, Vec<DigitId>)]) -> Result<Vec<(LevelId, AxisId)>, LinkError> {
        let mut left: Vec<(AxisId, Vec<LevelId>)> = axes.iter().map(|(a, d)| (*a, d.iter().map(|d| plan.digits[*d].level).collect())).collect();
        let mut all = vec![];
        loop {
            let ready = left.iter().filter_map(|(a, levels)| Some((*levels.last()?, *a)));
            let Some((l, a)) = ready.min_by(|x, y| y.0.cmp(&x.0).then_with(|| plan.axes[x.1].name.as_str().cmp(plan.axes[y.1].name.as_str()))) else { return Ok(all) };
            self.usable(plan, l)?;
            left.iter_mut().filter(|(x, _)| *x == a).for_each(|(_, levels)| levels.retain(|x| *x != l));
            all.push((l, a));
        }
    }

    pub(crate) fn usable(&self, plan: &Plan, l: LevelId) -> Result<(), LinkError> {
        self.0[l].unusable.as_ref().map_or(Ok(()), |why| Err(plan.unusable(l, why.clone())))
    }
}

impl Plan {
    /// Whether these are all digits of the level.
    pub(crate) fn whole(&self, l: LevelId, digits: &[DigitId]) -> bool {
        self.digits.ids().filter(|d| self.digits[*d].level == l).all(|d| digits.contains(&d))
    }

    fn unusable(&self, l: LevelId, why: String) -> LinkError {
        LinkError::Unusable { level: self.levels[l].name.clone(), devices: self.levels[l].count, why }
    }
}

impl Joint {
    /// The link, or the stages with the devices of each.
    pub(crate) fn show(&self) -> String {
        let one = match self.link.bw {
            Some(bw) => format!("{} bw={bw}", self.link.kind),
            None => self.link.kind.to_string(),
        };
        let set = |g: &Vec<usize>| format!("{{{}}}", g.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "));
        let stage = |s: &Stage| format!("{} bw={} {}", s.link, s.bw, s.groups.iter().map(set).collect::<String>());
        match &self.stages {
            Err(why) => format!("{one}; a sum over all of it does not use the faster links: {why}"),
            Ok(all) if !all.is_empty() => format!("{one}; a sum over all of it in {}: {}", counted(all.len(), "stage"), all.iter().map(stage).collect::<Vec<_>>().join(", then ")),
            _ => one,
        }
    }

    pub(crate) fn staged(&self) -> bool {
        self.stages.as_ref().is_ok_and(|s| !s.is_empty())
    }
}

/// Which devices are joined if only links from some bandwidth on are used.
struct Speeds {
    /// Fastest first. Devices with the same number are joined.
    by: Vec<(Bandwidth, Vec<usize>)>,
    /// The kinds of links with each bandwidth.
    kinds: BTreeMap<Bandwidth, BTreeSet<String>>,
    /// The same with all links, also those without a bandwidth.
    all: Vec<usize>,
    net: Net,
    devices: usize,
}

impl Speeds {
    fn of(graph: &Graph, devices: usize) -> Speeds {
        let net = Net::new(graph);
        let at: std::collections::HashMap<_, _> = graph.elements.iter().enumerate().map(|(i, (e, _))| (e, i)).collect();
        let mut above: Vec<usize> = (0..graph.elements.len()).collect();
        let bws: BTreeSet<Bandwidth> = graph.edges.iter().filter_map(|e| e.link.bw).collect();
        let mut add = |bw: Option<Bandwidth>| -> Vec<usize> {
            for e in graph.edges.iter().filter(|e| e.link.bw == bw) {
                let (a, b) = (root(&mut above, at[&e.a]), root(&mut above, at[&e.b]));
                above[a.max(b)] = a.min(b);
            }
            (0..devices).map(|d| root(&mut above, d)).collect()
        };
        let by = bws.into_iter().rev().map(|bw| (bw, add(Some(bw)))).collect();
        let mut kinds: BTreeMap<Bandwidth, BTreeSet<String>> = BTreeMap::new();
        for link in graph.edges.iter().map(|e| &e.link) {
            if let Some(bw) = link.bw {
                kinds.entry(bw).or_default().insert(link.kind.to_string());
            }
        }
        Speeds { by, kinds, all: add(None), net, devices }
    }

    fn joined(&self, group: &[usize]) -> bool {
        group.iter().all(|d| self.all[*d] == self.all[group[0]])
    }

    /// An error if two groups differ. `usable`: the link of the level, if all of it can communicate over that in one step.
    fn stages(&self, groups: &[Vec<usize>], usable: Option<&Link>) -> Result<Vec<Stage>, LinkError> {
        let mut found: Option<Vec<Stage>> = None;
        for g in groups {
            let new = self.group(g, usable)?;
            let same = |old: &Vec<Stage>| old.iter().map(|s| (&s.link, &s.groups)).eq(new.iter().map(|s| (&s.link, &s.groups)));
            if found.as_ref().is_some_and(|old| !same(old)) {
                return Err(LinkError::Differ);
            }
            found.get_or_insert(new);
        }
        Ok(found.unwrap_or_default())
    }

    /// Fastest links first. `{0 1}{2 3}`, then `{0 2}{1 3}` over slower ones: the first of every part, and the second of every part.
    fn group(&self, members: &[usize], usable: Option<&Link>) -> Result<Vec<Stage>, LinkError> {
        let mut parts: Vec<Vec<usize>> = (0..members.len()).map(|k| vec![k]).collect();
        let mut stages = vec![];
        // if links without a bandwidth are needed, there is nothing to compare
        if !self.by.last().is_some_and(|(_, on)| members.iter().all(|d| on[*d] == on[members[0]])) {
            return Ok(stages);
        }
        for (bw, on) in &self.by {
            let mut now: Vec<Vec<usize>> = vec![];
            for k in 0..members.len() {
                match now.iter_mut().find(|p| on[members[p[0]]] == on[members[k]]) {
                    Some(p) => p.push(k),
                    None => now.push(vec![k]),
                }
            }
            let mut groups = vec![];
            for whole in &now {
                let inner: Vec<&Vec<usize>> = parts.iter().filter(|p| whole.contains(&p[0])).collect();
                if inner.len() < 2 {
                    continue;
                }
                if inner.iter().any(|p| p.len() != inner[0].len()) {
                    return Err(LinkError::Sizes { sizes: inner.iter().map(|p| p.len()).collect() });
                }
                groups.extend((0..inner[0].len()).map(|j| inner.iter().map(|p| p[j]).collect::<Vec<_>>()));
            }
            if !groups.is_empty() {
                let links: BTreeSet<String> = groups.iter().map(|g| self.slowest(*bw, members[g[0]], members[g[1]])).collect::<Result<_, _>>()?;
                let mut links = links.into_iter();
                let (Some(link), None) = (links.next(), links.next()) else {
                    return Err(LinkError::Kinds { bw: *bw });
                };
                stages.push(Stage { link: Name::new(&link).expect("the kind of a link is a name"), bw: *bw, groups });
            }
            parts = now;
        }
        if let [only] = &stages[..] {
            // the kind can be that of the level, as in `nvlink bw=100` with links of `nvlink bw=900` around: then the level says it
            if !usable.is_some_and(|l| only.link != l.kind && l.bw.is_some_and(|bw| only.bw > bw)) {
                return Ok(vec![]);
            }
            // the devices have to be joined by this kind alone, because the line has only one
            let kind = BinaryName::new(only.link.as_str()).expect("a name");
            if !self.net.among(members, self.devices, &kind) {
                return Err(LinkError::Through { bw: only.bw });
            }
        }
        Ok(stages)
    }

    /// Of the links on the way between two devices that links from `bw` on join, and faster ones do not. So the slowest has `bw`, and a path
    /// is only needed if several kinds do: to look for one in each group takes long with 100,000 devices.
    fn slowest(&self, bw: Bandwidth, a: usize, b: usize) -> Result<String, TopologyError> {
        if let Some(only) = self.kinds.get(&bw).filter(|k| k.len() == 1).and_then(BTreeSet::first) {
            return Ok(only.clone());
        }
        let path = self.net.path(a, b)?;
        let slow = path.iter().map(|(k, _)| &self.net.edges[*k]).min_by_key(|(_, bw)| *bw).expect("the two devices are different");
        Ok(slow.0.clone())
    }
}

fn root(above: &mut [usize], mut x: usize) -> usize {
    while above[x] != x {
        above[x] = above[above[x]];
        x = above[x];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::plan;
    use crate::Context;

    /// The links of the levels, outermost first, as they are shown; or why nothing can be reduced over a level.
    fn links(topology: &str) -> Vec<String> {
        let t = Topology::parse("t", topology).unwrap();
        let plan = plan(&Context::new("place f on G:\n".parse().unwrap(), t.clone()), "f(x : {t:8}):\n  return x\n");
        let links = Links::of(&t, &plan).unwrap();
        plan.digits.ids().map(|d| links.reduction(&plan, &[d]).map_or_else(|why| why.to_string(), |r| links.joint(r[0].0).show())).collect()
    }

    const PAIRS: &str = "edge chip[0] — chip[1]  nvlink bw=900\nedge chip[2] — chip[3]  nvlink bw=900\n";

    #[test]
    fn stages_follow_the_links() {
        let four = "level chip device\nlevel node = chip × 4  pcie bw=64\n";
        assert_eq!(links(four), ["pcie bw=64"]);
        assert_eq!(links(&format!("{four}{PAIRS}")), ["pcie bw=64; a sum over all of it in 2 stages: nvlink bw=900 {0 1}{2 3}, then pcie bw=64 {0 2}{1 3}"]);
        // the order is that of the numbers, also below 1
        assert_eq!(
            links(&format!("{}{}", four.replace("=64", "=0.125"), PAIRS.replace("=900", "=0.5"))),
            ["pcie bw=0.125; a sum over all of it in 2 stages: nvlink bw=0.5 {0 1}{2 3}, then pcie bw=0.125 {0 2}{1 3}"]
        );
        // the bandwidth of pcie is not known, so nothing says that it is slower
        assert_eq!(links(&format!("{}{PAIRS}", four.replace(" bw=64", ""))), ["pcie"]);
        // faster links that join all of them are enough, but nothing says so if the bandwidth of the level is not known
        let chain = format!("{four}{PAIRS}edge chip[1] — chip[2]  nvlink bw=900\n");
        assert_eq!(links(&chain), ["pcie bw=64; a sum over all of it in 1 stage: nvlink bw=900 {0 1 2 3}"]);
        assert_eq!(links(&chain.replace(" bw=64", "")), ["pcie"]);
        assert_eq!(links(&chain.replace("=900", "=64")), ["pcie bw=64"]);
        // the same kind as that of the level needs no stage
        assert_eq!(links(&chain.replace("pcie", "nvlink")), ["nvlink bw=64"]);
        // links of the outer level that go through other elements
        let two = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\nelement nic[n, 0..1] nic\nedge chip[n, c] — nic[n, c]  pcie bw=64\nedge nic[0, i] — nic[1, i]  ib bw=50  replace pod\n";
        assert_eq!(links(two), ["ib bw=50", "nvswitch bw=900"]);
        // three speeds
        let eight = "level chip device\nlevel node = chip × 8  pcie bw=64\nedge chip[c] — a[c/2]  nvlink bw=900\nedge chip[c] — b[c/4]  switch bw=300\nelement a[0..3] nvswitch\nelement b[0..1] switch\n";
        assert_eq!(links(eight), ["pcie bw=64; a sum over all of it in 3 stages: nvlink bw=900 {0 1}{2 3}{4 5}{6 7}, then switch bw=300 {0 2}{1 3}{4 6}{5 7}, then pcie bw=64 {0 4}{1 5}{2 6}{3 7}"]);
    }

    #[test]
    fn links_without_a_switch() {
        // links between devices with the kind of the level that they replace could be read as joining it evenly
        let edge = Topology::parse("t", "level chip device\nlevel node = chip × 4  pcie bw=64\nedge chip[0] — chip[1]  pcie bw=64  replace node\n").unwrap_err();
        assert!(edge.reason.to_string().contains("write `ring`, `line` or `full` at the end of the level line, as in `level node = chip × 4  pcie bw=64  ring`"), "{edge}");
        assert_eq!(links("level core device\nlevel board = core × 4  wire bw=100  ring\n"), ["wire bw=100"]);
        assert_eq!(links("level core device\nlevel row = core × 4  wire bw=100  ring\nlevel grid = row × 4  wire bw=100  line\n"), ["wire bw=100", "wire bw=100"]);
        // a slower switch for all of them changes nothing
        assert_eq!(links("level core device\nlevel board = core × 4  wire bw=100  ring\nelement s[0] pciesw\nedge core[c] — s[0]  pcie bw=20\n"), ["wire bw=100"]);
        // faster pairs in a ring of 8: the second stage goes over the ring
        let pairs: String = (0..4).map(|k| format!("edge core[{}] — core[{}]  fast bw=400\n", 2 * k, 2 * k + 1)).collect();
        let ring = format!("level core device\nlevel board = core × 8  wire bw=100  ring\n{pairs}");
        assert_eq!(links(&ring), ["wire bw=100; a sum over all of it in 2 stages: fast bw=400 {0 1}{2 3}{4 5}{6 7}, then wire bw=100 {0 2 4 6}{1 3 5 7}"]);
    }

    #[test]
    fn faster_links_that_are_not_used() {
        let four = "level chip device\nlevel node = chip × 4  pcie bw=64\n";
        let why = |more: &str| links(&format!("{four}{more}")).remove(0);
        let one_step = "pcie bw=64; a sum over all of it does not use the faster links: ";
        assert_eq!(why("edge chip[0] — chip[1]  nvlink bw=900\n"), format!("{one_step}they join parts of different sizes (2, 1, 1), and it is not defined how such parts add up their sums"));
        assert_eq!(why("edge chip[0] — chip[1]  nvlink bw=900\nedge chip[2] — chip[3]  fiber bw=900\n"), format!("{one_step}several kinds of links have `bw=900` between them, but a stage has one kind"));
        // links that join all of them, but not one kind alone, or only through devices of another node
        let chain = "edge chip[0] — chip[1]  nvlink bw=900\nedge chip[2] — chip[3]  nvlink bw=900\nedge chip[1] — chip[2]  fiber bw=900\n";
        let mixed = "the links from `bw=900` on join them only with several kinds, or through other devices, but a stage has one kind of link between its own devices";
        assert_eq!(why(chain), format!("{one_step}{mixed}"));
        let pod = "level chip device\nlevel node = chip × 2  pcie bw=64\nlevel pod = node × 2  ib bw=50\nedge chip[0, 0] — chip[1, 0]  nvlink bw=900\nedge chip[0, 1] — chip[1, 0]  nvlink bw=900\nedge chip[0, 1] — chip[1, 1]  nvlink bw=900\n";
        assert_eq!(links(pod)[0], "ib bw=50; a sum over all of it in 1 stage: nvlink bw=900 {0 1}");
        assert_eq!(links(pod)[1], format!("{one_step}{mixed}"));
        // without a link for one step there is nothing left
        let ring = "edge chip[0] — chip[1]  ring bw=9  replace node\nedge chip[1] — chip[2]  ring bw=9\nedge chip[2] — chip[3]  ring bw=9\n";
        assert!(why(ring).contains("its links, `pcie`, are replaced"));
        assert!(why(&ring.replace("bw=9 ", "bw=900 ").replace("bw=9\n", "bw=900\n")).contains("its links, `pcie`, are replaced"));
        let two = "level chip device\nlevel node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=9\n";
        assert!(links(&format!("{two}level node[1] = chip × 4  nvlink bw=64\n"))[1].contains("`node[1]` has `nvlink` links"));
        let uneven = "edge chip[0, 0] — chip[0, 1]  nvlink bw=900\nedge chip[0, 2] — chip[0, 3]  nvlink bw=900\n";
        assert!(links(&format!("{two}{uneven}"))[1].starts_with(&format!("{one_step}they do not join them in the same way everywhere")));
    }
}
