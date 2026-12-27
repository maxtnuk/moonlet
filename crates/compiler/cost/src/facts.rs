//! What is counted for every instruction, and which links it crosses.
//!
//! These choices are provisional. They have not been validated and may change:
//! - With three or more devices there is no single path for a group. Its links are the union of the paths between every two devices in both
//!   directions, so that no ring order has to be chosen. For `scatter` and `broadcast` only the paths from the root count, for `send` only those from
//!   sender to receiver.
//! - A group that crosses the same link several times counts as one flow in `sharing`. On such topologies an estimate can be too short.
//! - Links without a bandwidth cannot be compared. If links with a bandwidth connect the two elements, those are used, and otherwise the shortest path over
//!   all links.
//! - If several links join the same two elements, only the first by the name of its kind is used.
//! - The paths of a `switch_reduce` are counted by the same rules, and no model here has a formula of its own for it.

use crate::lines::Lines;
use crate::{Across, CommFacts, ComputeFacts, Error, Fact, LinkUse, Work};
use moonlet::error::PeersError;
use moonlet::memory::ACROSS;
use moonlet::{BinaryName, Digit, Instr, Name, Operand, Placed, Section, Size, System, SystemFile, Topology, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use moonlet::topology::route::{Hop, Net};
use moonlet::topology::Shape;
use moonlet::verify::{Level, Levels, Peers};
use moonlet::ops::{Kind, Muls, Participants};

/// Loops over layers are written out first ([`moonlet::unroll`]). Of a loop over pieces, every round has facts, in the order of its [turns](moonlet::Turns), so
/// with `ahead` the rounds are mixed. What a loop waits for, and what waits for it, is as `moonlet run --overlap` does it.
///
/// Bytes are those of the element type that each value has in the text ([`DType::bytes`](moonlet::DType::bytes)).
pub fn facts(s: &System) -> Result<Vec<Fact>, Error> {
    if let Some(f) = s.verify()?.violations.first() {
        return Err(Error::Violation(f.clone().into()));
    }
    let flat = SystemFile::from(s.clone()).unroll_layers()?;
    let [only] = &flat.sections[..] else { return Err(Error::NamedPrograms) };
    Ok(Lines::new(Ctx::new(&flat, 0)?).all(&only.program.instrs)?.facts)
}

pub(crate) struct Ctx {
    /// A device number is the numbers of its levels combined, outermost most significant.
    pub(crate) devices: usize,
    /// The number of each device in the graph of the topology, and after them that of the first device of every program of the file: a `move` comes from one of these.
    elements: Vec<usize>,
    programs: Vec<Option<Name>>,
    levels: Levels,
    net: Net,
    made: HashMap<ValueName, Type>,
    /// The values that [`ComputeFacts::bytes_permuted`] counts.
    permuted: BTreeSet<ValueName>,
    /// Loops over pieces, with the number of their rounds: a size such as `4/i` is divided by it.
    pub(crate) loops: Vec<(Name, usize)>,
    /// Per level, as the IR names it (the inner name of a level line): how its devices are joined.
    shapes: HashMap<Name, Shape>,
    topology: Topology,
}

/// `matmul a[tok, head, hd], b[t, head, hd] → y : {tok, head, t}`, where `head` is behind `tok`.
fn batches_behind(i: &Instr) -> bool {
    let [a, b] = i.op.operands() else { return false };
    let shared = |x: &Name| [a, b].iter().all(|o| o.axes.iter().any(|y| y.name == *x));
    i.op.mnemonic() == "matmul" && i.out.ty.axes.iter().skip_while(|x| shared(&x.name)).any(|x| shared(&x.name))
}

/// How the links that a line crosses join the devices of a group.
enum Joined {
    /// As the level line says. `None` for a part of a level, a stage, `send` and `move`.
    As(Option<Shape>),
    /// By links of `edge` lines: the topology does not say which shape they make.
    ByEdges,
}

impl Ctx {
    /// `program`: its number in the file, whose loops over layers are written out.
    pub(crate) fn new(file: &SystemFile, program: usize) -> Result<Ctx, Error> {
        let graph = file.topology.graph()?;
        let numbers: HashMap<_, _> = graph.elements.iter().enumerate().map(|(k, (e, _))| (e, k)).collect();
        let devices = |s: &Section| match &s.head {
            None => Ok(graph.elements.iter().enumerate().filter(|(_, (e, _))| e.base.as_str() == file.topology.device.as_str()).map(|(k, _)| k).collect::<Vec<_>>()),
            Some(h) => Ok::<_, Error>(h.on.devices(&file.topology)?.elements.iter().map(|e| numbers[e]).collect()),
        };
        let mut elements = devices(&file.sections[program])?;
        let count = elements.len();
        for s in &file.sections {
            elements.extend(devices(s)?.first());
        }
        let levels = file.levels(program)?;
        if levels.levels.iter().map(|l| l.count).product::<usize>() != count {
            return Err(Error::UnevenTopology);
        }
        let all = file.sections[program].program.every();
        Ok(Ctx {
            devices: count,
            elements,
            programs: file.sections.iter().map(|s| s.name().cloned()).collect(),
            levels,
            net: Net::new(&graph),
            made: all.iter().flat_map(|p| p.instr.outs().cloned().chain(p.instr.carried())).map(|o| (o.name, o.ty)).collect(),
            permuted: all.iter().filter(|p| batches_behind(&p.instr)).map(|p| p.instr.out.name.clone()).collect(),
            loops: vec![],
            shapes: graph.levels.iter().map(|l| (l.sub.clone(), l.shape)).collect(),
            topology: file.topology.clone(),
        })
    }

    pub(crate) fn work(&self, p: &Placed) -> Result<(Work, Vec<usize>), Error> {
        let (i, binary) = (&p.instr, Some(&p.binary));
        let read = |o: &Operand| self.read(o);
        let cells = |o: &Operand| if o.axes.is_empty() { self.elements(&self.made[&o.value]) } else { read(o) };
        let mut elsewhere: BTreeMap<String, u64> = BTreeMap::new();
        let (bytes_read, muls, steps, bytes_permuted) = match i.op.kind() {
            Kind::Collective(c) => {
                let inputs: Vec<&Type> = i.op.inputs().iter().map(|v| &self.made[*v]).collect();
                let joined = self.joined(&p.binary, &c.participants(&i.op, &inputs, &i.out.ty));
                return self.comm(i, binary, &inputs, self.levels.peers(&i.op, &inputs, &i.out.ty)?, joined);
            }
            Kind::Send { x, .. } => {
                let inputs = [&self.made[x]];
                return self.comm(i, binary, &inputs, self.levels.peers(&i.op, &inputs, &i.out.ty)?, Joined::As(None));
            }
            Kind::Move { from, .. } => {
                let sender = self.devices + self.programs.iter().position(|p| p.as_ref() == Some(from)).ok_or(Error::NamedPrograms)?;
                // the sender has all of it, with the same sizes (MV2)
                let mut whole = i.out.ty.clone();
                whole.axes.iter_mut().for_each(|a| a.split.clear());
                let to = self.levels.owners(&i.out.ty, None)?;
                let pairs = to.iter().map(|d| (sender, *d)).collect();
                // its binary follows from the widest path (MV4), and not the path from the binary
                return self.comm(i, None, &[&whole], vec![Peers { devices: [&[sender], &to[..]].concat(), pairs }], Joined::As(None));
            }
            Kind::Loop { .. } => return Err(Error::Loop),
            Kind::Load { .. } => (0, Some(0), 0, 0),
            Kind::Compute => {
                // a line can read values of different element types
                let each = i.op.operands().iter().map(|o| Ok((cells(o)?, &self.made[&o.value]))).collect::<Result<Vec<_>, Error>>()?;
                let tools = i.op.def().for_tools();
                let made = i.outs().map(|o| self.elements(&o.ty)).sum::<Result<u64, _>>()?;
                let muls = match tools.muls {
                    Muls::Unknown => None,
                    Muls::None => Some(0),
                    Muls::PerCellRead => Some(each.iter().map(|(n, _)| n).sum()),
                    Muls::PerCellWritten => Some(made),
                    Muls::PerCombination => Some(self.combinations(i.op.operands())?),
                };
                let bytes = |(k, (n, t)): (usize, &(u64, &Type))| {
                    let n = if tools.picked_from == Some(k) { made } else if tools.cells_of == Some(k) { made.min(*n) } else { *n };
                    t.elem.dtype.bytes(n)
                };
                let all: Vec<u64> = each.iter().enumerate().map(bytes).collect();
                for (n, (_, t)) in all.iter().zip(&each) {
                    t.memory.iter().for_each(|m| *elsewhere.entry(m.to_string()).or_default() += n);
                }
                let permuted = i.op.operands().iter().zip(&all).filter(|(o, _)| self.permuted.contains(&o.value)).map(|(_, n)| n).sum();
                (all.iter().sum(), muls, self.steps(i)?, permuted)
            }
        };
        let mut bytes_written = 0;
        for o in i.outs() {
            let n = self.bytes(&o.ty)?;
            bytes_written += n;
            o.ty.memory.iter().for_each(|m| *elsewhere.entry(m.to_string()).or_default() += n);
        }
        // the zeros of a `pad` need not come out of the other memory, and those of a `trim` need not go there
        let across = self.across(i, bytes_read.min(bytes_written));
        Ok((Work::Compute(ComputeFacts { kind: i.op.mnemonic(), bytes_read, bytes_written, muls, steps, bytes_permuted, elsewhere, across }), self.levels.owners(&i.out.ty, None)?))
    }

    fn across(&self, i: &Instr, bytes: u64) -> Option<Across> {
        let x = i.op.operands().first().filter(|_| ACROSS.contains(&i.op.mnemonic()))?;
        let (line, from) = self.topology.joins(&self.made[&x.value], &i.out.ty)?;
        Some(Across { memory: line.name.to_string(), from: from.memory.to_string(), bw: from.bw, bytes })
    }

    fn joined(&self, binary: &BinaryName, participants: &Participants) -> Joined {
        let level = match participants {
            Participants::Digits(digits) | Participants::Pieces(digits) => digits.first().map(|d| &d.level),
            Participants::Stage { level, .. } => Some(*level),
        };
        let Some(l @ Level { name, link, stages, .. }) = level.and_then(|l| self.levels.level(l)) else { return Joined::As(None) };
        if link != binary && stages.contains(binary) {
            return Joined::ByEdges;
        }
        let (Participants::Digits(digits) | Participants::Pieces(digits)) = participants else { return Joined::As(None) };
        let whole = digits.iter().all(|d| d.level == *name) && (digits.iter().any(|d| d.part.is_none()) || l.digits().all(|d| digits.contains(&d)));
        Joined::As(whole.then(|| self.shapes.get(name).copied()).flatten())
    }

    /// `Ring` or `Full` if the links that a group crosses are exactly those of this shape, between its own devices. A link that is too slow for
    /// any path is not crossed: a ring of four with such a link is a line.
    fn made(&self, group: &Peers, crossed: &BTreeSet<Hop>) -> Option<Shape> {
        let mut ends: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        crossed.iter().for_each(|(edge, from)| ends.entry(*edge).or_default().push(*from));
        let mut near: BTreeMap<usize, usize> = group.devices.iter().map(|d| (self.elements[*d], 0)).collect();
        for both in ends.values() {
            let [a, b] = both[..] else { return None };
            for end in [a, b] {
                *near.get_mut(&end)? += 1;
            }
        }
        // it is one ring and not two, because there is a path between any two devices. Three in a ring are also each with each, and take the same time
        let each = |n: usize| near.values().all(|k| *k == n);
        match near.len() {
            0..3 => None,
            _ if each(2) => Some(Shape::Ring),
            n => each(n - 1).then_some(Shape::Full),
        }
    }

    /// `over`: the binary that says which links are used. `None`: any links.
    fn comm(&self, i: &Instr, over: Option<&BinaryName>, inputs: &[&Type], groups: Vec<Peers>, joined: Joined) -> Result<(Work, Vec<usize>), Error> {
        let size = groups.first().ok_or(Error::NoDevice)?.devices.len();
        if groups.iter().any(|g| g.devices.len() != size) {
            return Err(Error::UnevenGroups);
        }
        // a group that crosses the same link several times counts as one flow
        let mut sharing: BTreeMap<Hop, usize> = BTreeMap::new();
        let mut made = BTreeSet::new();
        for g in &groups {
            let mut used = BTreeSet::new();
            // one search finds the paths of all senders to the same device
            let mut senders: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            g.pairs.iter().for_each(|(a, b)| senders.entry(self.elements[*b]).or_default().push(self.elements[*a]));
            for (to, from) in senders {
                let mut toward = self.net.toward(to, over);
                for a in from {
                    used.extend(toward.path(a)?);
                }
            }
            if let Joined::ByEdges = joined {
                made.insert(self.made(g, &used));
            }
            used.into_iter().for_each(|h| *sharing.entry(h).or_default() += 1);
        }
        let shape = match joined {
            Joined::As(shape) => shape,
            Joined::ByEdges => made.pop_first().flatten().filter(|_| made.is_empty()),
        };
        let mut alike: BTreeMap<_, usize> = BTreeMap::new();
        for ((edge, _), n) in sharing {
            *alike.entry((&self.net.edges[edge], n)).or_default() += 1;
        }
        let links = alike.into_iter().map(|(((kind, bw), sharing), count)| LinkUse { kind: kind.clone(), bw: *bw, sharing, count });
        let work = Work::Comm(CommFacts {
            kind: i.op.mnemonic(),
            bytes_in: inputs.iter().map(|t| self.bytes(t)).sum::<Result<_, _>>()?,
            bytes_out: self.bytes(&i.out.ty)?,
            group_size: size,
            groups: groups.len(),
            links: links.collect(),
            shape,
            order: i.op.reduce_order().cloned(),
        });
        Ok((work, groups.into_iter().flat_map(|g| g.devices).collect()))
    }

    /// The cells of an axis on one device.
    fn local(&self, size: Size, split: &[Digit]) -> Result<u64, Error> {
        // memory is reserved for the most that a bound can be
        let n = size.most().ok_or(if size == Size::Unknown { Error::NoSize } else { Error::TooLarge })?;
        let parts = split.iter().try_fold(1, |a, d| Ok::<_, Error>(a * self.count(d)?))?;
        if n % parts != 0 {
            return Err(Error::Pieces { size: n, parts });
        }
        Ok((n / parts) as u64)
    }

    fn count(&self, d: &Digit) -> Result<usize, Error> {
        let of_loop = self.loops.iter().find(|(name, _)| *name == d.level);
        of_loop.map_or_else(|| Ok(self.place(d)?.1), |(_, count)| Ok(*count))
    }

    fn elements(&self, t: &Type) -> Result<u64, Error> {
        t.axes.iter().try_fold(1, |a, x| Ok(a * self.local(x.size, &x.split)?))
    }

    /// The verifier has seen that one device holds whole groups of the cells that share a scale (DT3).
    fn bytes(&self, t: &Type) -> Result<u64, Error> {
        Ok(t.elem.dtype.bytes(self.elements(t)?))
    }

    /// The cells of `o` on one device, along each axis.
    fn operand<'o>(&self, o: &'o Operand) -> Result<Vec<(&'o Name, u64)>, Error> {
        let made = &self.made[&o.value];
        let each = o.axes.iter().map(|x| {
            let of = made.axes.iter().find(|m| m.name == x.name).ok_or_else(|| Error::NoAxis { value: o.value.clone(), axis: x.name.clone() })?;
            Ok((&x.name, self.local(of.size, &x.split)?))
        });
        each.collect()
    }

    fn read(&self, o: &Operand) -> Result<u64, Error> {
        Ok(self.operand(o)?.iter().map(|(_, n)| n).product())
    }

    /// [`ComputeFacts::steps`]
    fn steps(&self, i: &Instr) -> Result<u64, Error> {
        let (Ok(over), Some(x)) = (i.op.axis("over"), i.op.operands().first()) else { return Ok(0) };
        let axes = self.operand(x)?;
        let Some(k) = axes.iter().position(|(a, _)| *a == over) else { return Ok(0) };
        // an axis of one cell does not move the others apart
        let together = axes[k + 1..].iter().all(|(_, n)| *n == 1);
        Ok(if together { 0 } else { axes[k].1 })
    }

    /// For `x[t, h]` and `W[h, f]`: t · h · f.
    fn combinations(&self, all: &[Operand]) -> Result<u64, Error> {
        let axes = all.iter().map(|o| self.operand(o)).collect::<Result<Vec<_>, _>>()?;
        Ok(axes.into_iter().flatten().collect::<BTreeMap<_, _>>().values().product())
    }

    /// (stride within the device number, count)
    fn place(&self, d: &Digit) -> Result<(usize, usize), Error> {
        self.levels.place(d).ok_or_else(|| PeersError::NoDigit { digit: d.clone() }.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn last_work(levels: &str, lines: &str) -> Work {
        let result = lines.rsplit_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n{levels}\nprogram\n{lines}\n  return {result}\n");
        let all = facts(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        all.last().unwrap().work.clone()
    }

    fn last(levels: &str, lines: &str) -> CommFacts {
        let Work::Comm(c) = last_work(levels, lines) else { panic!("{lines}") };
        c
    }

    fn links(c: &CommFacts) -> Vec<(&str, usize, usize)> {
        c.links.iter().map(|l| (l.kind.as_str(), l.sharing, l.count)).collect()
    }

    /// The result of `matmul a, b` has the axes of `a` first.
    #[test_case("t, h", "t:6, h:4" => 6 * 4 * 5 * 8; "the shared axis behind")]
    #[test_case("h, t", "h:4, t:6" => 0; "in front")]
    fn a_product_in_another_order(axes: &str, sizes: &str) -> u64 {
        let y = format!("{{{sizes}, u:5}} f64 ^");
        let text = format!("  chip:ld1: load a ← ext → a : {{{sizes}, z:2}} f64 ^\n  chip:ld2: load b ← ext → b : {{u:5, h:4, z:2}} f64 ^\n  chip:m1: matmul a[{axes}, z], b[u, h, z] contract=z → y : {y}  after(chip:ld1, chip:ld2)\n  chip:e1: silu y[{axes}, u] → s : {y}  after(chip:m1)");
        let Work::Compute(c) = last_work("  level node = chip × 1  pcie bw=64\n", &text) else { panic!("{text}") };
        c.bytes_permuted
    }

    #[test_case("softmax x[t/chip, h, z] over=h", 1 => 4; "in the middle")]
    #[test_case("softmax x[t/chip, h, z] over=z", 2 => 0; "the last axis")]
    #[test_case("softmax x[t/chip, h, z] over=h", 0 => 0; "only one cell comes after it")]
    #[test_case("sumsq x[t/chip, h, z] over=h", 1 => 4; "a sum")]
    #[test_case("silu x[t/chip, h, z]", 1 => 0; "along no axis")]
    fn steps_of_a_line(line: &str, more: usize) -> u64 {
        let out = if line.starts_with("sumsq") { format!("{{t:6/chip, z:{}}} f64", more + 1) } else { format!("{{t:6/chip, h:4, z:{}}} f64", more + 1) };
        let text = format!("  chip:ld1: load x ← ext → x : {{t:6/chip, h:4, z:{}}} f64\n  chip:e1: {line} → y : {out}  after(chip:ld1)", more + 1);
        let Work::Compute(c) = last_work("  level node = chip × 2  pcie bw=64\n", &text) else { panic!("{text}") };
        c.steps
    }

    /// A sum over 6 chips in a ring, 3 × 2 of them. Only what goes around all of it takes the time of a ring. The 6 links count as 12, 6 in
    /// each direction. Chips that differ in the first digit are two apart, so both groups go around.
    #[test_case("/chip", "+chip", "", "^" => (Some(Shape::Ring), 1, 6, 1, 12); "the whole level")]
    #[test_case("/(chip.a·chip.b)", "+chip.a +chip.b", "", "^" => (Some(Shape::Ring), 1, 6, 1, 12); "all digits")]
    #[test_case("/chip.a", "+chip.a ^chip.b", " ^chip.b", "^" => (None, 2, 3, 2, 12); "the first digit")]
    #[test_case("/chip.b", "+chip.b ^chip.a", " ^chip.a", "^" => (None, 3, 2, 1, 6); "the second digit")]
    fn groups_over(split: &str, sum: &str, rest: &str, out: &str) -> (Option<Shape>, usize, usize, usize, usize) {
        let devices = match sum {
            "+chip.a ^chip.b" => 3,
            "+chip.b ^chip.a" => 2,
            _ => 6,
        };
        let c = last(
            "  level node = chip × 6  nvlink bw=900  ring\n",
            &format!(
                "  split chip = chip.a:3 × chip.b:2
  chip:ld1: load x ← ext → x : {{t:12{split}}} f64{rest}
  chip:e1: sumsq x[t{split}] over=t → s.p : {{}} f64 {sum}  after(chip:ld1)
  nvlink:ar1: all_reduce s.p group={} op=sum order={} → s : {{}} f64 {out}  after(chip:e1)",
                if sum.contains('^') { &sum[1..7] } else { "chip" },
                moonlet::ReduceOrder::up(devices)
            ),
        );
        let [(_, sharing, count)] = links(&c)[..] else { panic!("{c:?}") };
        (c.shape, c.groups, c.group_size, sharing, count)
    }

    const NODES: &str = "  level node = chip × 3  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n";

    /// Up from chip 1, and down to the two others, in both nodes.
    #[test]
    fn a_broadcast_only_leaves_its_root() {
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:4} f64 ^node @chip:1\n  nvswitch:b1: broadcast x group=chip root=1 → y : {t:4} f64 ^  after(chip:ld1)");
        assert_eq!((c.groups, c.group_size, links(&c)), (2, 3, vec![("nvswitch", 1, 6)]));
    }

    /// A line says which links it uses, so its time is not that of the faster ones around. The sums are the same.
    #[test_case("pcie", "chip" => (64, 8); "the link of the level")]
    #[test_case("nvlink", "chip[{0 1 2 3}]" => (900, 8); "the faster links")]
    fn only_the_links_of_the_line(link: &str, group: &str) -> (u64, usize) {
        let cycle: String = (0..4).map(|k| format!("  edge chip[{k}] — chip[{}]  nvlink bw=900\n", (k + 1) % 4)).collect();
        let c = last(
            &format!("  level node = chip × 4  pcie bw=64\n{cycle}"),
            &format!("  chip:ld1: load x ← ext → x : {{t:4/chip}} f64
  chip:e1: sumsq x[t/chip] over=t → s.p : {{}} f64 +chip  after(chip:ld1)
  {link}:ar1: all_reduce s.p group={group} op=sum order=[0 1 2 3] → s : {{}} f64 ^  after(chip:e1)"),
        );
        let [l] = &c.links[..] else { panic!("{c:?}") };
        (l.bw.unwrap().to_string().parse().unwrap(), l.count)
    }

    /// With `full`, a chip gets three pieces of 64 bytes over three links. A line over the cycle does not have the shape of the level: half of each
    /// piece goes round either way.
    #[test_case("pcie:ag1: all_gather x group=chip axis=t order=[0 1 2 3]" => (Some(Shape::Full), 1.0); "over the links of the level")]
    #[test_case("nvlink:ag1: all_gather x group=chip axis=t order=[0 1 2 3]" => (Some(Shape::Ring), 0.15); "over others")]
    fn a_shape_is_that_of_the_level(line: &str) -> (Option<Shape>, f64) {
        let cycle: String = (0..4).map(|k| format!("  edge chip[{k}] — chip[{}]  nvlink bw=640\n", (k + 1) % 4)).collect();
        let c = last(
            &format!("  level node = chip × 4  pcie bw=64  full\n{cycle}"),
            &format!("  chip:ld1: load x ← ext → x : {{t:32/chip}} f64\n  {line} → y : {{t:32}} f64 ^  after(chip:ld1)"),
        );
        (c.shape, (crate::CostModel::communication_time(&crate::models::Ring, &c).unwrap() * 1e12).round() / 1e3)
    }

    /// The same machine as a level line and as `edge` lines, and a sum and an `all_gather` on it. The times are compared in fs.
    #[test_case(3, "ring" => vec![Some(Shape::Ring); 2]; "three in a ring")]
    #[test_case(4, "ring" => vec![Some(Shape::Ring); 2]; "four in a ring")]
    #[test_case(5, "ring" => vec![Some(Shape::Ring); 2]; "five in a ring")]
    #[test_case(5, "full" => vec![Some(Shape::Full); 2]; "each with each")]
    #[test_case(4, "line" => vec![None; 2]; "a line")]
    #[test_case(2, "full" => vec![None; 2]; "two")]
    fn as_a_level_and_as_edges(n: usize, word: &str) -> Vec<Option<Shape>> {
        let shape = [Shape::Ring, Shape::Full, Shape::Line].into_iter().find(|s| s.word() == Some(word)).unwrap();
        let edges: String = shape.pairs(n).iter().map(|(a, b)| format!("  edge chip[{a}] — chip[{b}]  nvlink bw=900\n")).collect();
        let all: Vec<usize> = (0..n).collect();
        let order = format!("[{}]", all.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" "));
        let of = |levels: String, group: &str| {
            let gather = format!("  chip:ld1: load x ← ext → x : {{t:{}/chip}} f64\n  nvlink:ag1: all_gather x group=chip axis=t order={order} → y : {{t:{}}} f64 ^  after(chip:ld1)", 60 * n, 60 * n);
            let sum = format!("  chip:ld1: load x ← ext → x : {{t:{n}/chip}} f64\n  chip:e1: sumsq x[t/chip] over=t → s.p : {{}} f64 +chip  after(chip:ld1)\n  nvlink:ar1: all_reduce s.p group={group} op=sum order={order} → s : {{}} f64 ^  after(chip:e1)");
            [gather, sum].map(|l| last(&levels, &l))
        };
        let level = of(format!("  level node = chip × {n}  nvlink bw=900  {word}\n"), "chip");
        let edges = of(format!("  level node = chip × {n}  pcie bw=64\n{edges}"), &format!("chip[{{{}}}]", order.trim_matches(['[', ']'])));
        let time = |c: &CommFacts| (c.without_latency().unwrap() * 1e15).round();
        assert!(level.iter().zip(&edges).all(|(a, b)| time(a) == time(b) && a.links == b.links), "{level:?} {edges:?}");
        edges.map(|c| c.shape).to_vec()
    }

    const FOUR: &str = "0—1 1—2 2—3 0—3";

    /// The `nvlink` links between the four chips of node 0 and of node 1. `0—3/10` has a bandwidth of 10 and not of 900, and `b` is a box.
    #[test_case(FOUR, FOUR => Some(Shape::Ring); "a ring in both")]
    #[test_case("0—2 1—2 1—3 0—3", FOUR => Some(Shape::Ring); "in another order")]
    #[test_case("0—1 1—2 2—3 0—3 0—2 1—3", "0—1 1—2 2—3 0—3 0—2 1—3" => Some(Shape::Full); "each with each in both")]
    #[test_case(FOUR, "0—1 1—2 2—3 0—3 0—2 1—3" => None; "not the same in both")]
    #[test_case(FOUR, "0—1 1—2 2—3" => None; "a line in one")]
    #[test_case("0—1 1—2 2—3 0—3 0—2", "0—1 1—2 2—3 0—3 0—2" => None; "a ring with one link more")]
    #[test_case("0—1 1—2 2—3 0—3 0—2/10", FOUR => Some(Shape::Ring); "one more that is too slow for any path")]
    #[test_case("0—1 1—2 2—3 0—3/10", FOUR => None; "one link of the ring is slow, so nothing goes over it")]
    #[test_case("0—1 1—2/300 2—3 0—3/300", FOUR => Some(Shape::Ring); "two are slow, so there is no way without them")]
    #[test_case("0—b 1—b 2—b 3—b", FOUR => None; "a switch in one")]
    #[test_case("0—1 1—2 2—3 0—b 3—b", FOUR => None; "a ring through something else")]
    fn what_edges_make(first: &str, second: &str) -> Option<Shape> {
        let mut edges = "  element b[0..1] box\n".to_string();
        for (n, pairs) in [first, second].into_iter().enumerate() {
            for pair in pairs.split(' ') {
                let (pair, bw) = pair.split_once('/').unwrap_or((pair, "900"));
                let [a, b] = pair.split_once('—').map(|(a, b)| [a, b].map(|x| if x == "b" { format!("b[{n}]") } else { format!("chip[{n}, {x}]") })).unwrap();
                edges += &format!("  edge {a} — {b}  nvlink bw={bw}\n");
            }
        }
        last(
            &format!("  level node = chip × 4  pcie bw=64\n  level pod = node × 2  ib bw=50\n{edges}"),
            "  chip:ld1: load x ← ext → x : {t:8/chip} f64 ^node\n  nvlink:ag1: all_gather x group=chip axis=t order=[0 1 2 3] → y : {t:8} f64 ^  after(chip:ld1)",
        )
        .shape
    }

    /// The links between the nodes are faster, so from chip 0 to 1 the path is over node 1, whose chips are not in the group.
    #[test]
    fn a_path_over_other_devices() {
        let edges = "  edge chip[0, 0] — chip[0, 1]  nvlink bw=300\n  edge chip[0, 1] — chip[0, 2]  nvlink bw=300\n  edge chip[0, 2] — chip[0, 3]  nvlink bw=300\n  edge chip[0, 3] — chip[0, 0]  nvlink bw=300\n  edge chip[0, c] — chip[1, c]  nvlink bw=900\n  edge chip[1, 0] — chip[1, 1]  nvlink bw=900\n";
        let c = last(
            &format!("  level node = chip × 4  pcie bw=64\n  level pod = node × 2  ib bw=50\n{edges}"),
            "  chip:ld1: load x ← ext → x : {t:8/chip} f64 @node:0\n  nvlink:ag1: all_gather x group=chip axis=t order=[0 1 2 3] → y : {t:8} f64 ^chip @node:0  after(chip:ld1)",
        );
        assert_eq!(c.shape, None, "{c:?}");
    }

    /// A switch that adds is an element and no link, and it joins the devices as the level says.
    #[test]
    fn a_switch_that_adds_has_the_shape_of_its_level() {
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:6/chip} f64 ^node\n  chip:e1: sumsq x[t/chip] over=t → s.p : {} f64 ^node +chip  after(chip:ld1)\n  sw.node:nr1: switch_reduce s.p group=chip op=sum order=[0 1 2] → s : {} f64 ^  after(chip:e1)");
        assert_eq!(c.shape, Some(Shape::Switch));
    }

    /// The switch of the pod joins the chips of a node too, but the line says `wire`.
    #[test_case("wire  ring", None; "a ring")]
    #[test_case("wire  line", None; "a line")]
    #[test_case("wire  full", None; "each with each")]
    #[test_case("wire bw=20  ring", Some("20"); "a slower ring")]
    fn a_shape_below_a_switch(link: &str, bw: Option<&str>) {
        let c = last(
            &format!("  level node = chip × 3  {link}\n  level pod = node × 2  ib bw=50\n"),
            "  chip:ld1: load x ← ext → x : {t:6/chip} f64 ^node\n  wire:ag1: all_gather x group=chip axis=t order=[0 1 2] → y : {t:6} f64 ^  after(chip:ld1)",
        );
        assert!(c.links.iter().all(|l| l.kind == "wire" && l.bw.map(|bw| bw.to_string()).as_deref() == bw), "{c:?}");
        let why = crate::CostModel::communication_time(&crate::models::Ring, &c).err().map(|e| e.to_string());
        assert_eq!(why.as_deref(), bw.is_none().then_some("bandwidth of `wire` is unknown"));
    }

    /// Every chip of node 1 sends to the one with the same number in node 0. They share the links between the switches.
    #[test]
    fn a_send_goes_back_too() {
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:4} f64 ^chip @node:1\n  ib:sd1: send x group=node from=1 to=0 → y : {t:4} f64 ^chip @node:0  after(chip:ld1)");
        assert_eq!((c.groups, c.group_size, links(&c)), (3, 2, vec![("ib", 3, 2), ("nvswitch", 1, 6)]));
    }
}
