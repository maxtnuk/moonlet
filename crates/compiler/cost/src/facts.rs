//! System IR → the facts of every instruction.

use crate::lines::Lines;
use crate::{CommFacts, ComputeFacts, Error, Fact, LinkUse, Work};
use moonlet::{Digit, Instr, Name, Operand, Size, System, SystemFile, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use moonlet::topology::route::{Hop, Net};
use moonlet::verify::Levels;
use moonlet::ops::{Kind, Muls, Party};

/// Loops over layers are written out first ([`moonlet::unroll`]). Of a loop over pieces, every round has facts, in the order of its [turns](moonlet::Turns), so
/// with `ahead` the rounds are mixed. What a loop waits for, and what waits for it, is as `moonlet run --overlap` does it.
///
/// Bytes are those of the element type that each value has in the text ([`DType::bytes`](moonlet::DType::bytes)).
///
/// `Err` if the verifier finds a violation, an axis has no size, groups of the topology differ in size, or a value is in another memory than the default one.
pub fn facts(s: &System) -> Result<Vec<Fact>, Error> {
    if let Some(f) = s.verify()?.violations.first() {
        return Err(Error::Violation(f.clone().into()));
    }
    let flat = SystemFile::from(s.clone()).unroll_layers()?;
    let sections = flat.sections.into_iter().map(|x| System::new(flat.topology.clone(), x.program, x.returns)).collect::<Vec<_>>();
    let [s] = &sections[..] else { return Err(Error::NamedPrograms) };
    let all = s.program.every();
    if let Some((value, memory)) = all.iter().flat_map(|p| p.instr.outs()).find_map(|o| Some((&o.name, o.ty.memory.as_ref()?))) {
        return Err(Error::Memory { value: value.clone().into(), memory: memory.clone() });
    }
    let graph = s.topology.graph()?;
    let device = s.topology.device.as_str();
    let c = Ctx {
        devices: graph.elements.iter().filter(|(e, _)| e.base.as_str() == device).count(),
        levels: s.levels()?,
        net: Net::new(&graph),
        made: all.iter().flat_map(|p| p.instr.outs().cloned().chain(p.instr.carried())).map(|o| (o.name, o.ty)).collect(),
        loops: vec![],
        shapes: graph.levels.iter().map(|l| (l.sub.clone(), l.shape)).collect(),
    };
    if c.levels.levels.iter().map(|l| l.count).product::<usize>() != c.devices {
        return Err(Error::UnevenTopology);
    }
    Lines::new(c).all(&s.program.instrs)
}

/// One group: its devices, and the pairs (sending device, receiving device) between which data moves.
struct Group {
    devices: Vec<usize>,
    pairs: Vec<(usize, usize)>,
}

impl Group {
    /// Data moves between all of these devices.
    fn of(g: &[usize]) -> Group {
        let pairs = g.iter().flat_map(|a| g.iter().filter(move |b| *b != a).map(move |b| (*a, *b))).collect();
        Group { devices: g.to_vec(), pairs }
    }
}

pub(crate) struct Ctx {
    /// A device number is the numbers of its levels combined, outermost most significant.
    devices: usize,
    levels: Levels,
    net: Net,
    made: HashMap<ValueName, Type>,
    /// The loops around the line, and how many rounds each has.
    pub(crate) loops: Vec<(Name, usize)>,
    /// Per level, as the IR names it (the inner name of a level line): how its devices are joined.
    shapes: HashMap<Name, moonlet::topology::Shape>,
}

impl Ctx {
    /// What an instruction does, and the devices that do it.
    pub(crate) fn work(&self, i: &Instr) -> Result<(Work, Vec<usize>), Error> {
        let read = |o: &Operand| self.read(o);
        let cells = |o: &Operand| if o.axes.is_empty() { self.elements(&self.made[&o.value]) } else { read(o) };
        let (bytes_read, muls) = match i.op.kind() {
            Kind::Collective(c) => {
                let inputs: Vec<&Type> = i.op.inputs().iter().map(|v| &self.made[*v]).collect();
                let party = c.party(&i.op, &inputs, &i.out.ty);
                let shape = self.shape(&party);
                return self.comm(i, &inputs, self.groups(inputs[0], party, i.op.level(), c.root(&i.op)), shape);
            }
            Kind::Send { x, hops } => return self.comm(i, &[&self.made[x]], self.sends(&self.made[x], hops), None),
            Kind::Move { .. } => return Err(Error::NamedPrograms),
            Kind::Loop { .. } => return Err(Error::Loop),
            Kind::Load { .. } => (0, Some(0)),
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
                (each.iter().enumerate().map(bytes).sum(), muls)
            }
        };
        let bytes_written = i.outs().map(|o| self.bytes(&o.ty)).sum::<Result<_, _>>()?;
        Ok((Work::Compute(ComputeFacts { kind: i.op.mnemonic(), bytes_read, bytes_written, muls }), self.owners(&i.out.ty, None)?))
    }

    /// The shape of the level whose devices are a group, if a group is all of one level.
    fn shape(&self, party: &Party) -> Option<moonlet::topology::Shape> {
        let (Party::Digits(digits) | Party::Pieces(digits)) = party else { return None };
        let level = &digits.first()?.level;
        let parts = &self.levels.level(level)?.parts;
        let whole = digits.iter().all(|d| d.level == *level) && (digits.iter().any(|d| d.part.is_none()) || parts.iter().all(|n| digits.iter().any(|d| d.part == Some(*n))));
        whole.then(|| self.shapes.get(level).copied()).flatten()
    }

    fn comm(&self, i: &Instr, inputs: &[&Type], groups: Result<Vec<Group>, Error>, shape: Option<moonlet::topology::Shape>) -> Result<(Work, Vec<usize>), Error> {
        let groups = groups?;
        let size = groups.first().ok_or(Error::NoDevice)?.devices.len();
        if groups.iter().any(|g| g.devices.len() != size) {
            return Err(Error::UnevenGroups);
        }
        // a group that crosses the same link several times counts as one flow
        let mut sharing: BTreeMap<Hop, usize> = BTreeMap::new();
        for g in &groups {
            let mut used = BTreeSet::new();
            for &(a, b) in &g.pairs {
                used.extend(self.net.path(a, b)?);
            }
            used.into_iter().for_each(|h| *sharing.entry(h).or_default() += 1);
        }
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

    /// Number of cells one device holds along an axis.
    fn local(&self, size: Size, split: &[Digit]) -> Result<u64, Error> {
        // of a bound, the most that it can be
        let n = size.most().ok_or(if size == Size::Unknown { Error::NoSize } else { Error::TooLarge })?;
        let parts = split.iter().try_fold(1, |a, d| Ok::<_, Error>(a * self.count(d)?))?;
        if n % parts != 0 {
            return Err(Error::Pieces { size: n, parts });
        }
        Ok((n / parts) as u64)
    }

    /// How many pieces a digit makes, also that of a loop.
    fn count(&self, d: &Digit) -> Result<usize, Error> {
        let of_loop = self.loops.iter().find(|(name, _)| *name == d.level);
        of_loop.map_or_else(|| Ok(self.place(d)?.1), |(_, count)| Ok(*count))
    }

    fn elements(&self, t: &Type) -> Result<u64, Error> {
        t.axes.iter().try_fold(1, |a, x| Ok(a * self.local(x.size, &x.split)?))
    }

    /// What one device holds of a value. The verifier has seen that these are whole groups of the cells that share a scale (DT3).
    fn bytes(&self, t: &Type) -> Result<u64, Error> {
        Ok(t.elem.dtype.bytes(self.elements(t)?))
    }

    /// For each axis of an operand: (name, number of cells this device reads).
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

    /// The number of cells of an array with the axes of all operands.
    fn combinations(&self, all: &[Operand]) -> Result<u64, Error> {
        let axes = all.iter().map(|o| self.operand(o)).collect::<Result<Vec<_>, _>>()?;
        Ok(axes.into_iter().flatten().collect::<BTreeMap<_, _>>().values().product())
    }

    /// (Stride within the device number, count) of a digit.
    fn place(&self, d: &Digit) -> Result<(usize, usize), Error> {
        self.levels.place(d).ok_or_else(|| Error::NoDigit { digit: d.clone() })
    }

    /// The devices that hold a value. Owners on `level` are ignored.
    fn owners(&self, t: &Type, level: Option<&Name>) -> Result<Vec<usize>, Error> {
        let mut all: Vec<usize> = (0..self.devices).collect();
        for c in t.owner.iter().filter(|c| Some(&c.digit.level) != level) {
            let (stride, count) = self.place(&c.digit)?;
            all.retain(|d| d / stride % count == c.index);
        }
        Ok(all)
    }

    /// The groups that do a line. With `root`, data only leaves the device with that number.
    fn groups(&self, x: &Type, party: Party, named: Option<&Name>, root: Option<usize>) -> Result<Vec<Group>, Error> {
        let digits = match party {
            Party::Digits(digits) | Party::Pieces(digits) => digits,
            Party::Stage { level, sets, .. } => {
                let (stride, count) = self.place(&Digit { level: level.clone(), part: None })?;
                let firsts = self.owners(x, Some(level))?.into_iter().filter(|d| d / stride % count == 0);
                let each = firsts.flat_map(|f| sets.iter().map(move |s| s.iter().map(|n| f + n * stride).collect::<Vec<_>>()));
                return Ok(each.map(|g| Group::of(&g)).collect());
            }
        };
        let places = digits.iter().map(|d| self.place(d)).collect::<Result<Vec<_>, _>>()?;
        let mut by_first: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for d in self.owners(x, named)? {
            let first = d - places.iter().map(|(stride, count)| d / stride % count * stride).sum::<usize>();
            by_first.entry(first).or_default().push(d);
        }
        by_first
            .into_values()
            .map(|g| {
                let Some(root) = root else { return Ok(Group::of(&g)) };
                let r = *g.get(root).ok_or(Error::NoRoot { root })?;
                Ok(Group { devices: g.clone(), pairs: g.iter().filter(|d| **d != r).map(|d| (r, *d)).collect() })
            })
            .collect()
    }

    fn sends(&self, x: &Type, hops: &[moonlet::Hop]) -> Result<Vec<Group>, Error> {
        let from = self.owners(x, None)?;
        let each = from.into_iter().map(|d| {
            let to = hops.iter().try_fold(d, |d, h| {
                let (stride, _) = self.place(&h.digit)?;
                Ok::<_, Error>(d + h.to * stride - h.from * stride)
            })?;
            Ok(Group { devices: vec![d, to], pairs: vec![(d, to)] })
        });
        each.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::topology::Shape;
    use test_case::test_case;

    /// The facts of the last line of a program.
    fn last(levels: &str, lines: &str) -> CommFacts {
        let result = lines.rsplit_once(" → ").unwrap().1.split_once(" : ").unwrap().0;
        let text = format!("topology\n  level chip device\n{levels}\nprogram\n{lines}\n  return {result}\n");
        let all = facts(&System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))).unwrap();
        let Work::Comm(c) = all.last().unwrap().work.clone() else { panic!("{all:?}") };
        c
    }

    fn links(c: &CommFacts) -> Vec<(&str, usize, usize)> {
        c.links.iter().map(|l| (l.kind.as_str(), l.sharing, l.count)).collect()
    }

    /// A sum over 6 chips in a ring, 3 × 2 of them. Only what goes around all of it takes the time of a ring. There are 12 links, 6 in
    /// each direction. Chips that differ in the first digit are two apart, so both groups go around.
    #[test_case("/chip", "+chip", "", "^" => (Some(Shape::Ring), 1, 6, 1, 12); "the whole level")]
    #[test_case("/(chip⟨3⟩·chip⟨2⟩)", "+chip⟨3⟩ +chip⟨2⟩", "", "^" => (Some(Shape::Ring), 1, 6, 1, 12); "all digits")]
    #[test_case("/chip⟨3⟩", "+chip⟨3⟩ ^chip⟨2⟩", " ^chip⟨2⟩", "^" => (None, 2, 3, 2, 12); "the first digit")]
    #[test_case("/chip⟨2⟩", "+chip⟨2⟩ ^chip⟨3⟩", " ^chip⟨3⟩", "^" => (None, 3, 2, 1, 6); "the second digit")]
    fn groups_over(split: &str, sum: &str, rest: &str, out: &str) -> (Option<Shape>, usize, usize, usize, usize) {
        let devices = match sum {
            "+chip⟨3⟩ ^chip⟨2⟩" => 3,
            "+chip⟨2⟩ ^chip⟨3⟩" => 2,
            _ => 6,
        };
        let c = last(
            "  level node = chip × 6  nvlink bw=900  ring\n",
            &format!(
                "  split chip = chip⟨3⟩ × chip⟨2⟩
  chip:ld1: load x ← ext → x : {{t:12{split}}} f64{rest}
  chip:e1: sumsq x[t{split}] over=t → s.p : {{}} f64 {sum}  after(chip:ld1)
  nvlink:ar1: all_reduce s.p group=chip op=sum order={} → s : {{}} f64 {out}  after(chip:e1)",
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
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:4} f64 @chip:1\n  nvswitch:b1: broadcast x group=chip root=1 → y : {t:4} f64 ^  after(chip:ld1)");
        assert_eq!((c.groups, c.group_size, links(&c)), (2, 3, vec![("nvswitch", 1, 6)]));
    }

    /// Every chip of node 1 sends to the one with the same number in node 0. They share the links between the switches.
    #[test]
    fn a_send_goes_back_too() {
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:4} f64 @node:1\n  ib:sd1: send x group=node from=1 to=0 → y : {t:4} f64 @node:0  after(chip:ld1)");
        assert_eq!((c.groups, c.group_size, links(&c)), (3, 2, vec![("ib", 3, 2), ("nvswitch", 1, 6)]));
    }
}
