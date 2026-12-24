//! The path between two elements: a shortest widest path.
//!
//! The path whose slowest link is fastest; among those the shortest; among those the first by element names.
//! Links without a bandwidth cannot be compared. They are used only if the others do not connect the two elements; the path is then the shortest over all links.

use super::{Bandwidth, Graph};
use crate::error::TopologyError;
use crate::types::BinaryName;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Prepared for finding paths.
pub struct Net {
    names: Vec<String>,
    /// (neighbour, link number), per element.
    near: Vec<Vec<(usize, usize)>>,
    /// (kind, bandwidth), per link.
    pub edges: Vec<(String, Option<Bandwidth>)>,
    /// The names of the two elements without their numbers, and whether it comes from a level and not from an `edge` line.
    from: Vec<([BinaryName; 2], bool)>,
    /// Those that occur, fastest first.
    speeds: Vec<Bandwidth>,
}

/// (link number, element it leaves).
pub type Hop = (usize, usize);

impl Net {
    /// Elements are numbered in the order of `g.elements`, devices first.
    pub fn new(g: &Graph) -> Net {
        let at: HashMap<_, _> = g.elements.iter().enumerate().map(|(i, (e, _))| (e, i)).collect();
        let mut near = vec![vec![]; g.elements.len()];
        for (k, e) in g.edges.iter().enumerate() {
            let (a, b) = (at[&e.a], at[&e.b]);
            near[a].push((b, k));
            near[b].push((a, k));
        }
        let speeds: BTreeSet<Bandwidth> = g.edges.iter().filter_map(|e| e.link.bw).collect();
        Net {
            names: g.elements.iter().map(|(e, _)| e.to_string()).collect(),
            near,
            edges: g.edges.iter().map(|e| (e.link.kind.to_string(), e.link.bw)).collect(),
            from: g.edges.iter().map(|e| ([e.a.base.clone(), e.b.base.clone()], e.level.is_some())).collect(),
            speeds: speeds.into_iter().rev().collect(),
        }
    }

    pub fn path(&self, from: usize, to: usize) -> Result<Vec<Hop>, TopologyError> {
        self.widest(from, to, |_| true).ok_or_else(|| TopologyError::NoPath { from: self.names[from].clone(), to: self.names[to].clone() })
    }

    /// The path of what a line of `binary`, a kind of link or a switch, sends. A faster link beside it is not taken, because the line does
    /// not say so: with `pcie` for all chips and `nvlink` between two of them, a `pcie` line crosses only `pcie`.
    ///
    /// Only links of the binary; if they do not join the two, also those of the levels (chip → node → `ib` → node → chip); if they
    /// do not either, all (chip → network card → `ib` → …). If none of these crosses a link of the binary, or there is no `edge` line,
    /// it is [`Net::path`].
    pub fn path_over(&self, binary: &BinaryName, from: usize, to: usize) -> Result<Vec<Hop>, TopologyError> {
        if self.from.iter().all(|(_, level)| *level) {
            return self.path(from, to);
        }
        let own = |k: usize| self.edges[k].0 == binary.as_str() || self.from[k].0.contains(binary);
        let usable: [&dyn Fn(usize) -> bool; 3] = [&own, &|k| own(k) || self.from[k].1, &|_| true];
        let path = usable.iter().find_map(|u| self.widest(from, to, u).filter(|p| p.iter().any(|(k, _)| own(*k))));
        path.map_or_else(|| self.path(from, to), Ok)
    }

    /// Whether links of `kind` join these devices, through other elements but through no other one of the first `devices` elements.
    pub fn among(&self, set: &[usize], devices: usize, kind: &BinaryName) -> bool {
        let Some(&first) = set.first() else { return true };
        let (mut seen, mut queue) = (HashSet::from([first]), vec![first]);
        while let Some(x) = queue.pop() {
            for (y, k) in &self.near[x] {
                if self.edges[*k].0 == kind.as_str() && (*y >= devices || set.contains(y)) && seen.insert(*y) {
                    queue.push(*y);
                }
            }
        }
        set.iter().all(|d| seen.contains(d))
    }

    fn widest(&self, from: usize, to: usize, usable: impl Fn(usize) -> bool) -> Option<Vec<Hop>> {
        let fast = self.speeds.iter().find_map(|s| self.shortest(from, to, |k| usable(k) && self.edges[k].1 >= Some(*s)));
        fast.or_else(|| self.shortest(from, to, usable))
    }

    /// `usable` is asked about the number of a link.
    fn shortest(&self, from: usize, to: usize, usable: impl Fn(usize) -> bool) -> Option<Vec<Hop>> {
        let next = |x: usize| self.near[x].iter().copied().filter(|&(_, k)| usable(k));
        let mut left = vec![usize::MAX; self.names.len()];
        left[to] = 0;
        let mut queue = vec![to];
        let mut i = 0;
        while let Some(&x) = queue.get(i) {
            i += 1;
            for (y, _) in next(x) {
                if left[y] == usize::MAX {
                    left[y] = left[x] + 1;
                    queue.push(y);
                }
            }
        }
        if left[from] == usize::MAX {
            return None;
        }
        let (mut path, mut x) = (vec![], from);
        while x != to {
            let closer = next(x).filter(|&(y, _)| left[y] + 1 == left[x]);
            let (y, k) = closer.min_by_key(|&(y, k)| (&self.names[y], &self.edges[k].0, k))?;
            path.push((k, x));
            x = y;
        }
        Some(path)
    }
}

#[cfg(test)]
mod tests {
    use crate::Topology;
    use test_case::test_case;

    /// The kinds of the links from chip 0 to chip 1: straight, or over a box with two links.
    #[test_case("0.125", "0.05" => "a"; "both below 1, and the straight one is faster")]
    #[test_case("0.05", "0.125" => "b b"; "both below 1, and the way round is faster")]
    #[test_case("1.25", "1.3" => "b b"; "the same before the point")]
    #[test_case("9.5", "10" => "b b"; "as numbers and not as text")]
    #[test_case("1.0", "1" => "a"; "equally fast, so the shorter one")]
    fn widest(straight: &str, round: &str) -> String {
        let lines = format!("edge chip[0] — chip[1]  a bw={straight}  replace node\nelement box[0] box\nedge chip[c] — box[0]  b bw={round}\n");
        let net = super::Net::new(&Topology::parse("t", &format!("level chip device\nlevel node = chip × 2  sw bw=1\n{lines}")).unwrap().graph().unwrap());
        net.path(0, 1).unwrap().iter().map(|(k, _)| net.edges[*k].0.as_str()).collect::<Vec<_>>().join(" ")
    }

    const PAIR: &str = "edge chip[0, 0] — chip[0, 1]  nvlink bw=900\nedge chip[0, 0] — chip[1, 0]  nvlink bw=900\n";
    const CARDS: &str = "element nic[0..1] nic\nedge chip[n, 0] — nic[n]  cable bw=100\nedge nic[0] — nic[1]  ib bw=50  replace pod\n";

    /// `wire` has no bandwidth, and the switch of the pod joins the chips too.
    #[test_case("" => "ib ib"; "without edge lines")]
    #[test_case("edge chip[0, 0] — chip[0, 1]  nvlink bw=900\n" => "wire"; "with one")]
    fn over_a_link_without_a_bandwidth(more: &str) -> String {
        let text = format!("level chip device\nlevel node = chip × 3  wire  ring\nlevel pod = node × 2  ib bw=50\n{more}");
        let net = super::Net::new(&Topology::parse("t", &text).unwrap().graph().unwrap());
        net.path_over(&crate::BinaryName::new("wire").unwrap(), 0, 1).unwrap().iter().map(|(k, _)| net.edges[*k].0.as_str()).collect::<Vec<_>>().join(" ")
    }

    /// From chip 0 to another of two nodes with two chips.
    #[test_case(PAIR, "pcie", 1 => "pcie pcie"; "not over the faster link beside it")]
    #[test_case(PAIR, "nvlink", 1 => "nvlink"; "over the faster link")]
    #[test_case(PAIR, "ib", 2 => "pcie ib ib pcie"; "the links of the levels lead there")]
    #[test_case(PAIR, "sw.node", 1 => "pcie pcie"; "over a switch")]
    #[test_case(PAIR, "nvlink", 3 => "nvlink pcie pcie"; "the levels alone would join them, but without a link of the line")]
    #[test_case(PAIR, "fiber", 1 => "nvlink"; "a kind that is not there")]
    #[test_case(CARDS, "ib", 2 => "cable ib cable"; "edge lines lead there")]
    fn over(more: &str, binary: &str, to: usize) -> String {
        let text = format!("level chip device\nlevel node = chip × 2  pcie bw=64\nlevel pod = node × 2  ib bw=50\n{more}");
        let net = super::Net::new(&Topology::parse("t", &text).unwrap().graph().unwrap());
        net.path_over(&crate::BinaryName::new(binary).unwrap(), 0, to).unwrap().iter().map(|(k, _)| net.edges[*k].0.as_str()).collect::<Vec<_>>().join(" ")
    }
}
