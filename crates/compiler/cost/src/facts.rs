use crate::lines::Lines;
use crate::{CommFacts, ComputeFacts, Error, Fact, LinkUse, Work};
use moonlet::{BinaryName, Digit, Instr, Name, Operand, Placed, Section, Size, System, SystemFile, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use moonlet::topology::route::{Hop, Net};
use moonlet::verify::Levels;
use moonlet::ops::{Kind, Muls, Participants};

/// Loops over layers are written out first ([`moonlet::unroll`]). Of a loop over pieces, every round has facts, in the order of its [turns](moonlet::Turns), so
/// with `ahead` the rounds are mixed. What a loop waits for, and what waits for it, is as `moonlet run --overlap` does it.
///
/// Bytes are those of the element type that each value has in the text ([`DType::bytes`](moonlet::DType::bytes)).
pub fn facts(s: &System) -> Result<Vec<Fact>, Error> {
    counted(s, in_one_memory)
}

/// [`facts`], also if values are in several memories. They do not say in which, so a [`CostModel`](crate::CostModel) would give wrong times.
pub fn facts_in_memories(s: &System) -> Result<Vec<Fact>, Error> {
    counted(s, |_| Ok(()))
}

/// Whether times can be told: `Err` names a value that is not in the default memory.
pub fn in_one_memory(s: &System) -> Result<(), Error> {
    let elsewhere = s.program.every().into_iter().flat_map(|p| p.instr.outs()).find_map(|o| Some((&o.name, o.ty.memory.as_ref()?)));
    elsewhere.map_or(Ok(()), |(value, memory)| Err(Error::Memory { value: value.clone().into(), memory: memory.clone() }))
}

/// `allowed` sees the program without loops over layers.
fn counted(s: &System, allowed: impl Fn(&System) -> Result<(), Error>) -> Result<Vec<Fact>, Error> {
    if let Some(f) = s.verify()?.violations.first() {
        return Err(Error::Violation(f.clone().into()));
    }
    let flat = SystemFile::from(s.clone()).unroll_layers()?;
    let [only] = &flat.sections[..] else { return Err(Error::NamedPrograms) };
    allowed(&System::new(flat.topology.clone(), only.program.clone(), only.returns.clone()))?;
    Ok(Lines::new(Ctx::new(&flat, 0)?).all(&only.program.instrs)?.facts)
}

struct Group {
    devices: Vec<usize>,
    /// (sending device, receiving device)
    pairs: Vec<(usize, usize)>,
}

impl Group {
    fn of(g: &[usize]) -> Group {
        let pairs = g.iter().flat_map(|a| g.iter().filter(move |b| *b != a).map(move |b| (*a, *b))).collect();
        Group { devices: g.to_vec(), pairs }
    }
}

pub(crate) struct Ctx {
    /// A device number is the numbers of its levels combined, outermost most significant.
    pub(crate) devices: usize,
    /// Where each device is in the topology, and after them the first device of every program of the file: a `move` comes from one of these.
    elements: Vec<usize>,
    programs: Vec<Option<Name>>,
    levels: Levels,
    net: Net,
    made: HashMap<ValueName, Type>,
    /// How many rounds each has, the outermost first.
    pub(crate) loops: Vec<(Name, usize)>,
    /// Per level, as the IR names it (the inner name of a level line): how its devices are joined.
    shapes: HashMap<Name, moonlet::topology::Shape>,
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
            loops: vec![],
            shapes: graph.levels.iter().map(|l| (l.sub.clone(), l.shape)).collect(),
        })
    }

    pub(crate) fn work(&self, p: &Placed) -> Result<(Work, Vec<usize>), Error> {
        let (i, binary) = (&p.instr, Some(&p.binary));
        let read = |o: &Operand| self.read(o);
        let cells = |o: &Operand| if o.axes.is_empty() { self.elements(&self.made[&o.value]) } else { read(o) };
        let (bytes_read, muls) = match i.op.kind() {
            Kind::Collective(c) => {
                let inputs: Vec<&Type> = i.op.inputs().iter().map(|v| &self.made[*v]).collect();
                let participants = c.participants(&i.op, &inputs, &i.out.ty);
                let shape = self.shape(&participants);
                return self.comm(i, binary, &inputs, self.groups(inputs[0], participants, i.op.level(), c.root(&i.op)), shape);
            }
            Kind::Send { x, hops } => return self.comm(i, binary, &[&self.made[x]], self.sends(&self.made[x], hops), None),
            Kind::Move { from, .. } => {
                let sender = self.devices + self.programs.iter().position(|p| p.as_ref() == Some(from)).ok_or(Error::NamedPrograms)?;
                // the sender has all of it, with the same sizes (MV2)
                let mut whole = i.out.ty.clone();
                whole.axes.iter_mut().for_each(|a| a.split.clear());
                let to = self.owners(&i.out.ty, None)?;
                let pairs = to.iter().map(|d| (sender, *d)).collect();
                // its binary follows from the widest path (MV4), and not the path from the binary
                return self.comm(i, None, &[&whole], Ok(vec![Group { devices: [&[sender], &to[..]].concat(), pairs }]), None);
            }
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

    fn shape(&self, participants: &Participants) -> Option<moonlet::topology::Shape> {
        let (Participants::Digits(digits) | Participants::Pieces(digits)) = participants else { return None };
        let level = &digits.first()?.level;
        let parts = &self.levels.level(level)?.parts;
        let whole = digits.iter().all(|d| d.level == *level) && (digits.iter().any(|d| d.part.is_none()) || parts.iter().all(|n| digits.iter().any(|d| d.part == Some(*n))));
        whole.then(|| self.shapes.get(level).copied()).flatten()
    }

    /// `over`: the binary that says which links are used.
    fn comm(&self, i: &Instr, over: Option<&BinaryName>, inputs: &[&Type], groups: Result<Vec<Group>, Error>, shape: Option<moonlet::topology::Shape>) -> Result<(Work, Vec<usize>), Error> {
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
                let (a, b) = (self.elements[a], self.elements[b]);
                used.extend(over.map_or_else(|| self.net.path(a, b), |o| self.net.path_over(o, a, b))?);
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

    /// On one device.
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

    /// On one device, along each axis.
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

    /// Of `x[t, h]` and `W[h, f]`, t · h · f.
    fn combinations(&self, all: &[Operand]) -> Result<u64, Error> {
        let axes = all.iter().map(|o| self.operand(o)).collect::<Result<Vec<_>, _>>()?;
        Ok(axes.into_iter().flatten().collect::<BTreeMap<_, _>>().values().product())
    }

    /// (stride within the device number, count)
    fn place(&self, d: &Digit) -> Result<(usize, usize), Error> {
        self.levels.place(d).ok_or_else(|| Error::NoDigit { digit: d.clone() })
    }

    /// Owners on `level` are ignored.
    fn owners(&self, t: &Type, level: Option<&Name>) -> Result<Vec<usize>, Error> {
        let mut all: Vec<usize> = (0..self.devices).collect();
        for c in t.owner.iter().filter(|c| Some(&c.digit.level) != level) {
            let (stride, count) = self.place(&c.digit)?;
            all.retain(|d| d / stride % count == c.index);
        }
        Ok(all)
    }

    /// With `root`, data only leaves the device with that number.
    fn groups(&self, x: &Type, participants: Participants, named: Option<&Name>, root: Option<usize>) -> Result<Vec<Group>, Error> {
        let digits = match participants {
            Participants::Digits(digits) | Participants::Pieces(digits) => digits,
            Participants::Stage { level, sets, .. } => {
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
        assert_eq!(why.as_deref(), bw.is_none().then_some("bandwidth of wire is unknown"));
    }

    /// Every chip of node 1 sends to the one with the same number in node 0. They share the links between the switches.
    #[test]
    fn a_send_goes_back_too() {
        let c = last(NODES, "  chip:ld1: load x ← ext → x : {t:4} f64 @node:1\n  ib:sd1: send x group=node from=1 to=0 → y : {t:4} f64 @node:0  after(chip:ld1)");
        assert_eq!((c.groups, c.group_size, links(&c)), (3, 2, vec![("ib", 3, 2), ("nvswitch", 1, 6)]));
    }
}
