//! The path between two elements: a shortest widest path.
//!
//! The path whose slowest link is fastest; among those the shortest; among those the first by element names.
//! Links without a bandwidth cannot be compared. They are used only if the others do not connect the two elements; the path is then the shortest over all links.

use super::{Bandwidth, Graph};
use crate::error::TopologyError;
use crate::types::BinaryName;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

/// Prepared for finding paths.
pub struct Net {
    names: Vec<String>,
    /// (neighbour, link number), per element.
    near: Vec<Vec<(usize, usize)>>,
    /// (kind, bandwidth), per link.
    pub edges: Vec<(String, Option<Bandwidth>)>,
    /// The names of the two elements without their numbers, and whether it comes from a level and not from an `edge` line.
    from: Vec<([BinaryName; 2], bool)>,
    /// The bandwidths that some link has, the fastest first.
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
        self.toward(to, None).path(from)
    }

    /// To find the paths of several elements to the same one. With `over`, a kind of link or a switch, they are those of what a line of this
    /// binary sends. A faster link beside it is not taken, because the line does not say so: with `pcie` for all chips and `nvlink` between
    /// two of them, a `pcie` line crosses only `pcie`.
    pub fn toward<'n>(&'n self, to: usize, over: Option<&'n BinaryName>) -> Toward<'n> {
        Toward { net: self, to, over, trees: HashMap::new() }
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
}

/// The paths to one element. What is found for one start is kept for the next.
pub struct Toward<'n> {
    net: &'n Net,
    to: usize,
    over: Option<&'n BinaryName>,
    /// The paths for each choice of links and each slowest bandwidth that is allowed, as a place in `speeds`. The place after the last one also
    /// allows links without a bandwidth.
    trees: HashMap<(Links, usize), Tree>,
}

/// Which links a path can use.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Links {
    /// Those of the binary.
    Own,
    /// Also those of the levels: chip → node → `ib` → node → chip.
    Levels,
    /// chip → network card → `ib` → …
    All,
}

/// (number of steps to the end, next element, link to it), per element that has a path.
type Tree = Vec<Option<(usize, usize, usize)>>;

impl Toward<'_> {
    /// Only links of the binary; if they do not join the two, also those of the levels; if they do not either, or without crossing a link of
    /// the binary, all.
    pub fn path(&mut self, from: usize) -> Result<Vec<Hop>, TopologyError> {
        let of_the_binary = if self.over.is_some() { &[Links::Own, Links::Levels][..] } else { &[] };
        for &links in of_the_binary {
            if let Some(path) = self.widest(from, links).filter(|p| p.iter().any(|(k, _)| self.usable(*k, Links::Own))) {
                return Ok(path);
            }
        }
        self.widest(from, Links::All).ok_or_else(|| TopologyError::NoPath { from: self.net.names[from].clone(), to: self.net.names[self.to].clone() })
    }

    fn usable(&self, k: usize, links: Links) -> bool {
        let own = || self.over.is_some_and(|o| self.net.edges[k].0 == o.as_str() || self.net.from[k].0.contains(o));
        match links {
            Links::Own => own(),
            Links::Levels => own() || self.net.from[k].1,
            Links::All => true,
        }
    }

    fn widest(&mut self, from: usize, links: Links) -> Option<Vec<Hop>> {
        (0..=self.net.speeds.len()).find_map(|speed| {
            if !self.trees.contains_key(&(links, speed)) {
                self.trees.insert((links, speed), self.tree(links, speed));
            }
            let tree = &self.trees[&(links, speed)];
            let (mut path, mut x) = (vec![], from);
            while x != self.to {
                let (_, y, k) = tree[x]?;
                path.push((k, x));
                x = y;
            }
            Some(path)
        })
    }

    fn tree(&self, links: Links, speed: usize) -> Tree {
        let least = self.net.speeds.get(speed);
        let usable = |k: usize| self.usable(k, links) && least.is_none_or(|s| self.net.edges[k].1 >= Some(*s));
        let first = |(y, k): (usize, usize)| (&self.net.names[y], &self.net.edges[k].0, k);
        let mut tree: Tree = vec![None; self.net.names.len()];
        let mut queue = VecDeque::from([(self.to, 0)]);
        while let Some((x, steps)) = queue.pop_front() {
            for &(y, k) in self.net.near[x].iter().filter(|(y, k)| *y != self.to && usable(*k)) {
                match tree[y] {
                    None => queue.push_back((y, steps + 1)),
                    // of the paths that are as short, the first by names
                    Some((n, z, l)) if n == steps + 1 && first((x, k)) < first((z, l)) => {}
                    Some(_) => continue,
                }
                tree[y] = Some((steps + 1, x, k));
            }
        }
        tree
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

    /// The links to chip 2 come first.
    const SQUARE: &str = "edge chip[0] — chip[2]  a bw=9\nedge chip[2] — chip[3]  a bw=9\nedge chip[0] — chip[1]  a bw=9\nedge chip[1] — chip[3]  a bw=9\n";

    #[test_case(0, 3 => vec![0, 1]; "there")]
    #[test_case(3, 0 => vec![3, 1]; "back")]
    fn the_first_by_name(from: usize, to: usize) -> Vec<usize> {
        let net = super::Net::new(&Topology::parse("t", &format!("level chip device\nlevel node = chip × 4  sw bw=5\n{SQUARE}")).unwrap().graph().unwrap());
        net.path(from, to).unwrap().iter().map(|(_, x)| *x).collect()
    }

    /// Between any two of six elements, with ways as short as each other: what was found for the starts before changes nothing.
    #[test_case(None; "over any links")]
    #[test_case(Some("a"); "over some that do not reach all")]
    #[test_case(Some("b"); "over slow ones")]
    fn several_starts(over: Option<&str>) {
        let edges = format!("{SQUARE}edge chip[3] — chip[4]  b bw=2\n");
        let net = super::Net::new(&Topology::parse("t", &format!("level chip device\nlevel node = chip × 5  sw bw=5\n{edges}")).unwrap().graph().unwrap());
        let over = over.map(|o| crate::BinaryName::new(o).unwrap());
        for to in 0..net.names.len() {
            let mut toward = net.toward(to, over.as_ref());
            for from in 0..net.names.len() {
                assert_eq!(toward.path(from).unwrap(), net.toward(to, over.as_ref()).path(from).unwrap(), "{from} → {to}");
            }
        }
    }

    const PAIR: &str = "edge chip[0, 0] — chip[0, 1]  nvlink bw=900\nedge chip[0, 0] — chip[1, 0]  nvlink bw=900\n";
    const CARDS: &str = "element nic[0..1] nic\nedge chip[n, 0] — nic[n]  cable bw=100\nedge nic[0] — nic[1]  ib bw=50  replace pod\n";

    /// `wire` has no bandwidth, and the switch of the pod joins the chips too.
    #[test_case("" => "wire"; "without edge lines")]
    #[test_case("edge chip[0, 0] — chip[0, 1]  nvlink bw=900\n" => "wire"; "with one")]
    fn over_a_link_without_a_bandwidth(more: &str) -> String {
        let text = format!("level chip device\nlevel node = chip × 3  wire  ring\nlevel pod = node × 2  ib bw=50\n{more}");
        let net = super::Net::new(&Topology::parse("t", &text).unwrap().graph().unwrap());
        net.toward(1, Some(&crate::BinaryName::new("wire").unwrap())).path(0).unwrap().iter().map(|(k, _)| net.edges[*k].0.as_str()).collect::<Vec<_>>().join(" ")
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
        net.toward(to, Some(&crate::BinaryName::new(binary).unwrap())).path(0).unwrap().iter().map(|(k, _)| net.edges[*k].0.as_str()).collect::<Vec<_>>().join(" ")
    }
}
