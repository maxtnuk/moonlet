//! `edge` lines can join devices of a level with faster links than its own.
//!
//! In this example, all chips share `pcie bw=64`, and chips 0 and 1 have `nvlink bw=900` too:
//!
//! ```text
//! pcie:sd1: send x group=chip from=0 to=1 → …      nvlink:sd1: send x group=chip from=0 to=1 → …
//! pcie:sd2: send y group=chip from=1 to=2 → …      pcie:sd2: send y group=chip from=1 to=2 → …
//! ```
//!
//! This is done with the finished lines, because the links that count are those of the devices that have the value, and these differ between the
//! layers of a function. The faster links of a sum are its stages, which `divide` knows already.

use moonlet::error::TopologyError;
use moonlet::topology::route::Net;
use moonlet::topology::Bandwidth;
use moonlet::verify::Levels;
use moonlet::{BinaryName, InstrRef, Placed, Program, System, Type, ValueName};
use moonlet_cost::{OtherLinks, Seconds};
use std::collections::HashMap;

/// The system with the fastest links for its lines, and the order of lines that follows from these.
pub(super) fn links(s: System) -> Result<System, TopologyError> {
    let graph = s.topology.graph()?;
    let mut kinds: Vec<BinaryName> = vec![];
    // without `edge` lines, the members of a level are joined only by its own links
    for e in graph.edges.iter().filter(|e| e.level.is_none() && e.link.bw.is_some()) {
        let kind = BinaryName::new(e.link.kind.as_str()).expect("the kind of a link is a name");
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    if kinds.is_empty() {
        return Ok(s);
    }
    // of groups that differ in size it is not known what a line crosses, and rule L5 allows only the link of the level
    let Ok(facts) = OtherLinks::of(&s) else { return Ok(s) };
    let levels = s.levels()?;
    let every = s.program.every();
    let made = every.iter().flat_map(|p| p.instr.outs().cloned().chain(p.instr.carried())).map(|o| (o.name, o.ty)).collect();
    let devices = levels.levels.iter().map(|l| l.count).product();
    let mut choice = Choice { kinds, facts, levels, net: Net::new(&graph), devices, made, known: HashMap::new() };
    let new: HashMap<InstrRef, BinaryName> = every.into_iter().filter_map(|p| Some((p.at(), choice.of(p)?))).collect();
    if new.is_empty() {
        return Ok(s);
    }
    let System { topology, ops, program: Program { splits, mut instrs }, returns } = s;
    instrs.iter_mut().for_each(|p| moved(p, &new));
    Ok(System { ops, ..System::new(topology, Program { splits, instrs }, returns) })
}

/// Gives the lines their new links, also in the `after(…)` of those that wait for them.
fn moved(p: &mut Placed, new: &HashMap<InstrRef, BinaryName>) {
    if let Some(link) = new.get(&p.at()) {
        p.binary = link.clone();
    }
    for a in &mut p.instr.after {
        if let Some(link) = new.get(a) {
            a.binary = link.clone();
        }
    }
    p.instr.bodies.iter_mut().flat_map(|b| &mut b.lines).for_each(|p| moved(p, new));
}

/// What a line does: its link, its instruction, and the devices of each group.
type Exchange = (BinaryName, &'static str, Vec<Vec<usize>>);

struct Choice {
    /// In the order of the topology.
    kinds: Vec<BinaryName>,
    facts: OtherLinks,
    levels: Levels,
    net: Net,
    /// How many there are. They are the first elements of the topology.
    devices: usize,
    made: HashMap<ValueName, Type>,
    /// Which links are fastest does not depend on the size of a value.
    known: HashMap<Exchange, Option<BinaryName>>,
}

impl Choice {
    /// `None` if the line stays where it is.
    fn of(&mut self, p: &Placed) -> Option<BinaryName> {
        let op = &p.instr.op;
        if !["all_gather", "all_to_all", "send"].contains(&op.mnemonic()) {
            return None;
        }
        let inputs: Vec<&Type> = op.inputs().into_iter().map(|v| self.made.get(v)).collect::<Option<_>>()?;
        let groups: Vec<_> = self.levels.peers(op, &inputs, &p.instr.out.ty).ok()?.into_iter().map(|g| g.devices).collect();
        let what = (p.binary.clone(), op.mnemonic(), groups);
        if let Some(known) = self.known.get(&what) {
            return known.clone();
        }
        let best = self.fastest(p, &what.2);
        self.known.insert(what, best.clone());
        best
    }

    /// The links that take the least time, if this is less than that of the level. Of several, the first in the topology.
    fn fastest(&self, p: &Placed, groups: &[Vec<usize>]) -> Option<BinaryName> {
        let (bw, mut least) = self.time(p, &p.binary)?;
        let mut best = None;
        for link in self.kinds.iter().filter(|k| **k != p.binary && groups.iter().all(|g| self.net.among(g, self.devices, k))) {
            // links that are no faster can take less time too, if fewer groups share them; but the placement chose the level
            if let Some((_, time)) = self.time(p, link).filter(|(b, time)| *b > bw && *time < least) {
                (least, best) = (time, Some(link.clone()));
            }
        }
        best
    }

    /// The bandwidth of the slowest link that is crossed, and the time of the line over `link`. `None` if one is not known.
    fn time(&self, p: &Placed, link: &BinaryName) -> Option<(Bandwidth, Seconds)> {
        let facts = self.facts.facts(p, link).ok()??;
        Some((facts.links.iter().map(|l| l.bw).min()??, facts.without_latency().ok()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Topology;
    use test_case::test_case;

    const FOUR: &str = "level node = chip × 4  pcie bw=64";
    const TWO: &str = "level node = chip × 4  pcie bw=64\nlevel pod = node × 2  ib bw=50";

    /// The plan with these lines, which begins with `x` on all or some devices.
    fn chosen(topology: &str, x: &str, lines: &str) -> String {
        let last = lines.lines().rfind(|l| !l.starts_with("    ")).unwrap();
        let result = last.split_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let levels = topology.lines().map(|l| format!("  {l}\n")).collect::<String>();
        let text = format!("topology\n  level chip device\n{levels}\nprogram\n{lines}\n  return {result}\n").replace("$X", &format!("  chip:ld1: load x ← ext → x : {x}"));
        let s = links(System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        let wrong = s.verify().unwrap().violations;
        assert!(wrong.is_empty(), "{wrong:?}\n{s}");
        // what is written is in canonical order
        assert_eq!(System::parse("t", &s.to_string()).unwrap(), s);
        s.to_string()
    }

    fn link(program: &str, id: &str) -> String {
        program.lines().find_map(|l| l.trim().split_once(&format!(":{id}: "))).unwrap().0.to_string()
    }

    fn gather(topology: &str) -> String {
        link(&chosen(topology, "{t:8/chip} f64", "$X\n  pcie:ag1: all_gather x group=chip axis=t order=[0 1 2 3] → y : {t:8} f64 ^  after(chip:ld1)"), "ag1")
    }

    fn edges(kind: &str, bw: &str, pairs: &[(usize, usize)]) -> String {
        pairs.iter().map(|(a, b)| format!("\nedge chip[{a}] — chip[{b}]  {kind}{bw}")).collect()
    }

    const CHAIN: &[(usize, usize)] = &[(0, 1), (1, 2), (2, 3)];
    const RING: &[(usize, usize)] = &[(0, 1), (1, 2), (2, 3), (3, 0)];

    #[test_case(FOUR, "" => "pcie"; "without edges")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", RING) => "nvlink"; "a ring")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", CHAIN) => "nvlink"; "a chain")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", &[(0, 1), (2, 3)]) => "pcie"; "pairs")]
    #[test_case(FOUR, &edges("nvlink", " bw=64", RING) => "pcie"; "as fast")]
    #[test_case(FOUR, &edges("nvlink", " bw=9", RING) => "pcie"; "slower")]
    #[test_case(FOUR, &edges("nvlink", "", RING) => "pcie"; "of an unknown bandwidth")]
    #[test_case("level node = chip × 4  pcie", &edges("nvlink", " bw=900", RING) => "pcie"; "the bandwidth of the level is not known")]
    #[test_case(FOUR, &[edges("slow", " bw=100", RING), edges("fast", " bw=900", CHAIN), edges("middle", " bw=300", RING)].concat() => "fast"; "the fastest of several")]
    #[test_case(FOUR, &[edges("zlink", " bw=900", RING), edges("alink", " bw=900", RING)].concat() => "zlink"; "the first of the topology")]
    #[test_case(FOUR, &[edges("nvlink", " bw=900", CHAIN), edges("fiber", " bw=9000", &[(3, 0)])].concat() => "nvlink"; "one that does not join them")]
    #[test_case(FOUR, &[edges("nvlink", " bw=900", &CHAIN[1..]), edges("nvlink", " bw=50", &CHAIN[..1])].concat() => "pcie"; "one link of the kind is slow")]
    fn a_gather(level: &str, edges: &str) -> String {
        gather(&format!("{level}{edges}"))
    }

    fn swap(topology: &str) -> String {
        link(&chosen(topology, "{t:8/chip, h:8} f64", "$X\n  pcie:aa1: all_to_all x group=chip from=t to=h order=[0 1 2 3] → y : {t:8, h:8/chip} f64  after(chip:ld1)"), "aa1")
    }

    /// Of 16 parts, 3 leave each chip over `pcie`, and 4 go over the link in the middle of a chain.
    #[test_case(FOUR, "" => "pcie"; "without edges")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", RING) => "nvlink"; "a ring")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", CHAIN) => "nvlink"; "a chain")]
    #[test_case(FOUR, &edges("nvlink", " bw=80", CHAIN) => "pcie"; "faster links that take longer")]
    #[test_case(FOUR, &edges("nvlink", " bw=88", CHAIN) => "nvlink"; "less time")]
    #[test_case(FOUR, &edges("nvlink", " bw=900", &[(0, 1), (2, 3)]) => "pcie"; "pairs")]
    #[test_case(FOUR, &edges("nvlink", " bw=9", RING) => "pcie"; "slower")]
    #[test_case(FOUR, &edges("nvlink", "", RING) => "pcie"; "of an unknown bandwidth")]
    #[test_case("level node = chip × 4  pcie", &edges("nvlink", " bw=900", RING) => "pcie"; "the bandwidth of the level is not known")]
    fn a_swap(level: &str, edges: &str) -> String {
        swap(&format!("{level}{edges}"))
    }

    /// With `full`, each of three links carries a piece at the same time. A chain passes on three pieces over one.
    #[test_case(" bw=100" => "pcie"; "faster links that take longer")]
    #[test_case(" bw=192" => "pcie"; "the same time")]
    #[test_case(" bw=200" => "nvlink"; "less time")]
    fn a_level_where_each_is_joined_with_each(bw: &str) -> String {
        gather(&format!("{FOUR}  full{}", edges("nvlink", bw, CHAIN)))
    }

    /// The chips of a pair are at one box. Each has a `pcie` link of its own to the other pair, but both groups cross the link between the boxes.
    #[test_case("100" => "pcie"; "faster links that take longer")]
    #[test_case("128" => "pcie"; "the same time")]
    #[test_case("200" => "nvlink"; "less time")]
    fn groups_that_share_a_link(between: &str) -> String {
        let boxes = format!("level pair = chip × 2  bus bw=900\nlevel node = pair × 2  pcie bw=64  line\nelement box[0..1] box\nedge chip[n, c] — box[n]  nvlink bw=900\nedge box[0] — box[1]  nvlink bw={between}");
        link(&chosen(&boxes, "{t:8/pair} f64 ^chip", "$X\n  pcie:ag1: all_gather x group=pair axis=t order=[0 1] → y : {t:8} f64 ^  after(chip:ld1)"), "ag1")
    }

    /// Only node 1 has a ring.
    #[test_case(" @node:1", " ^chip @node:1" => "nvlink"; "the node with the links has it")]
    #[test_case(" @node:0", " ^chip @node:0" => "pcie"; "the other one")]
    #[test_case(" ^node", " ^" => "pcie"; "both")]
    fn only_devices_with_the_value_count(before: &str, after: &str) -> String {
        let ring: String = RING.iter().map(|(a, b)| format!("\nedge chip[1, {a}] — chip[1, {b}]  nvlink bw=900")).collect();
        let lines = format!("$X\n  pcie:ag1: all_gather x group=chip axis=t order=[0 1 2 3] → y : {{t:8}} f64{after}  after(chip:ld1)");
        link(&chosen(&format!("{TWO}{ring}"), &format!("{{t:8/chip}} f64{before}"), &lines), "ag1")
    }

    /// The four chips of a node share `ib bw=50` to the other node, and each has a link of its own.
    #[test_case("40" => "ib"; "a slower link that takes less time")]
    #[test_case("50" => "ib"; "a link that is as fast and takes less time")]
    #[test_case("60" => "fiber"; "a faster link")]
    fn links_that_are_not_shared(bw: &str) -> String {
        let across = format!("{TWO}\nedge chip[0, c] — chip[1, c]  fiber bw={bw}");
        link(&chosen(&across, "{t:8} f64 ^chip @node:0", "$X\n  ib:sd1: send x group=node from=0 to=1 → y : {t:8} f64 ^chip @node:1  after(chip:ld1)"), "sd1")
    }

    /// Chip 0 of both nodes sends to chip 2. In node 1 the faster links lead there only through chip 1.
    #[test_case("[0, 2]" => "pcie"; "in one node")]
    #[test_case("[n, 2]" => "nvlink"; "in both nodes")]
    fn every_group_has_to_be_joined(to: &str) -> String {
        let from = to.replace('2', "0");
        let edges = format!("{TWO}\nedge chip{from} — chip{to}  nvlink bw=900\nedge chip[1, 0] — chip[1, 1]  nvlink bw=900\nedge chip[1, 1] — chip[1, 2]  nvlink bw=900");
        link(&chosen(&edges, "{t:8} f64 ^node @chip:0", "$X\n  pcie:sd1: send x group=chip from=0 to=2 → y : {t:8} f64 ^node @chip:2  after(chip:ld1)"), "sd1")
    }

    /// Of lines that could be next, the smallest name of a binary comes first.
    #[test]
    fn the_order_of_lines_follows() {
        let ring: String = RING.iter().map(|(a, b)| format!("\nedge chip[n, {a}] — chip[n, {b}]  alink bw=900")).collect();
        let program = chosen(&format!("{TWO}{ring}"), "{t:8/chip, h:2/node} f64", "$X
  ib:ag2: all_gather x group=node axis=h order=[0 1] → z : {t:8/chip, h:2} f64 ^node  after(chip:ld1)
  pcie:ag1: all_gather x group=chip axis=t order=[0 1 2 3] → y : {t:8, h:2/node} f64 ^chip  after(chip:ld1)
  chip:e1: silu y[t, h/node] → s : {t:8, h:2/node} f64 ^chip  after(pcie:ag1)");
        let ids: Vec<&str> = program.lines().filter_map(|l| l.trim().split_once(": all_gather")).map(|(id, _)| id).collect();
        assert_eq!(ids, ["alink:ag1", "ib:ag2"]);
    }

    #[test_case(0, 1 => "nvlink"; "a link between the two")]
    #[test_case(1, 0 => "nvlink"; "the other way")]
    #[test_case(0, 2 => "pcie"; "only through another device")]
    fn a_send(from: usize, to: usize) -> String {
        let lines = format!("$X\n  pcie:sd1: send x group=chip from={from} to={to} → y : {{t:8}} f64 @chip:{to}  after(chip:ld1)");
        link(&chosen(&format!("{FOUR}{}", edges("nvlink", " bw=900", CHAIN)), &format!("{{t:8}} f64 @chip:{from}"), &lines), "sd1")
    }

    /// The names of the binaries give the order, and `after` has them too, also in a loop.
    #[test]
    fn what_waits_for_a_line() {
        let program = chosen(&format!("{FOUR}{}", edges("alink", " bw=900", RING)), "{t:8, h:4/chip} f64", "$X
  chip:lp1: loop i:2 → y : {t:8, h:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[t/i, h/chip] → p : {t:8/i, h:4/chip} f64
    pcie:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → q : {t:8/i, h:4} f64 ^  after(chip:e1)
    chip:e2: silu q[t/i, h] → r : {t:8/i, h:4} f64 ^  after(pcie:ag1)
    yield r
  chip:e3: sumsq y[t, h/chip] over=h → s.p : {t:8} f64 +chip  after(chip:lp1)
  pcie:ar1: all_reduce s.p group=chip op=sum order=[0 1 2 3] → s : {t:8} f64 ^  after(chip:e3)");
        assert_eq!((link(&program, "ag1"), link(&program, "ar1")), ("alink".to_string(), "pcie".to_string()));
        assert!(program.contains("chip:e2: silu q[t/i, h] → r : {t:8/i, h:4} f64 ^  after(alink:ag1)"), "{program}");
    }

    /// Only one node has three chips, so lines have no groups of one size.
    #[test]
    fn nodes_that_differ() {
        let t = format!("level chip device\n{TWO}\nlevel node[1] = chip × 3  pcie bw=64");
        let t = Topology::parse("t", &format!("{t}\nedge chip[n, 0] — chip[n, 1]  nvlink bw=900\n")).unwrap();
        let s = System::new(t, Program { splits: vec![], instrs: vec!["pcie:sd1: send x group=chip from=0 to=1 → y : {t:8} f64 @node:0 @chip:1".parse().unwrap()] }, vec![]);
        assert_eq!(links(s.clone()).unwrap(), s);
    }
}
