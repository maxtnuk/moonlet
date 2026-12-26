use crate::MachineError;
use moonlet::{Coord, Digit, Hop, Name, Part, Split, System, Type};

/// The levels of a system, all groups of a level being equally large.
///
/// A device is a number. Its coordinates are the digits of that number, outermost level first: with
/// `node × 2, chip × 4`, device 6 is chip 2 of node 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Machine {
    /// Outermost first.
    levels: Vec<(Name, usize)>,
    splits: Vec<Split>,
    /// (name of a loop, its number of rounds, the round that it is in)
    rounds: Vec<(Name, usize, usize)>,
}

impl Machine {
    /// `levels` are (name, count), outermost first.
    pub fn new(levels: Vec<(Name, usize)>, splits: Vec<Split>) -> Result<Machine, MachineError> {
        if let Some((name, _)) = levels.iter().find(|(_, n)| *n == 0) {
            return Err(MachineError::Empty { level: name.clone() });
        }
        let product = |ns: &[usize]| ns.iter().try_fold(1usize, |a, n| a.checked_mul(*n));
        if product(&levels.iter().map(|l| l.1).collect::<Vec<_>>()).is_none() {
            return Err(MachineError::TooManyDevices);
        }
        for (i, (name, _)) in levels.iter().enumerate() {
            if levels[..i].iter().any(|l| l.0 == *name) {
                return Err(MachineError::LevelTwice { level: name.clone() });
            }
        }
        for (i, s) in splits.iter().enumerate() {
            let count = levels.iter().find(|l| l.0 == s.level).map(|l| l.1);
            let twice = splits[..i].iter().any(|t| t.level == s.level);
            if count.is_none() || product(&s.parts) != count || twice {
                return Err(MachineError::Split { split: s.clone() });
            }
        }
        Ok(Machine { levels, splits, rounds: vec![] })
    }

    /// This machine in round `at` of the loop `name`: the digit of the loop is `at` on every device.
    pub fn in_round(&self, name: &Name, count: usize, at: usize) -> Machine {
        let mut m = self.clone();
        m.rounds.push((name.clone(), count, at));
        m
    }

    /// (number of rounds, round). `None` if it is no digit of a loop.
    pub fn round(&self, d: &Digit) -> Option<(usize, usize)> {
        self.rounds.iter().find(|r| d.part.is_none() && r.0 == d.level).map(|r| (r.1, r.2))
    }

    fn count(&self, d: &Digit) -> Result<usize, MachineError> {
        self.round(d).map_or_else(|| Ok(self.place(d)?.1), |r| Ok(r.0))
    }

    /// An error if the groups of a level differ in size.
    pub fn of(system: &System) -> Result<Machine, MachineError> {
        let t = &system.topology;
        if let Some(o) = t.overrides.iter().find(|o| t.levels.iter().any(|l| l.name == o.name && l.count != o.count)) {
            return Err(MachineError::Sizes { line: o.to_string() });
        }
        let levels = system.levels()?.levels.into_iter().map(|l| (l.name, l.count)).collect();
        Machine::new(levels, system.program.splits.clone())
    }

    /// `node × 2, chip × 4`.
    pub(crate) fn levels(&self) -> String {
        let levels: Vec<_> = self.levels.iter().map(|(l, n)| format!("{l} × {n}")).collect();
        levels.join(", ")
    }

    pub fn devices(&self) -> usize {
        self.levels.iter().map(|l| l.1).product()
    }

    /// Devices for one memory `of` this level. A name that is not among the levels is that of the outermost group, which holds all devices.
    pub fn sharing(&self, of: &Name) -> usize {
        let inside = self.levels.iter().position(|l| l.0 == *of).map_or(0, |at| at + 1);
        self.levels[inside..].iter().map(|l| l.1).product()
    }

    pub(crate) fn has(&self, level: &Name) -> bool {
        self.levels.iter().any(|l| l.0 == *level)
    }

    pub(crate) fn splits(&self) -> &[Split] {
        &self.splits
    }

    /// Outermost level first.
    pub fn coords(&self, device: usize) -> Vec<Coord> {
        let mut rest = device;
        let mut out: Vec<_> = self
            .levels
            .iter()
            .rev()
            .map(|(level, n)| {
                let index = rest % n;
                rest /= n;
                Coord { digit: Digit { level: level.clone(), part: None }, index }
            })
            .collect();
        out.reverse();
        out
    }

    /// (how far apart neighbours are in device numbers, count)
    fn place(&self, d: &Digit) -> Result<(usize, usize), MachineError> {
        let unknown = || MachineError::NoDigit { digit: d.clone() };
        let at = self.levels.iter().position(|l| l.0 == d.level).ok_or_else(unknown)?;
        let inner: usize = self.levels[at + 1..].iter().map(|l| l.1).product();
        let Some(k) = d.part.map(Part::place) else { return Ok((inner, self.levels[at].1)) };
        let parts = &self.splits.iter().find(|s| s.level == d.level).ok_or_else(unknown)?.parts;
        let n = *parts.get(k).ok_or_else(unknown)?;
        Ok((inner * parts[k + 1..].iter().product::<usize>(), n))
    }

    /// The coordinate of `device` for `d`. For the digit of a loop, it is the number of the round.
    pub fn index(&self, device: usize, d: &Digit) -> Result<usize, MachineError> {
        if let Some((_, at)) = self.round(d) {
            return Ok(at);
        }
        let (step, n) = self.place(d)?;
        Ok(device / step % n)
    }

    /// The device with `k` along `d`, and otherwise the same coordinates.
    fn moved(&self, device: usize, d: &Digit, k: usize) -> Result<usize, MachineError> {
        let (step, n) = self.place(d)?;
        if k >= n {
            return Err(MachineError::NoIndex { digit: d.clone(), index: k, count: n });
        }
        Ok(device - device / step % n * step + k * step)
    }

    /// Without coordinates in `owner`, every device holds the value.
    pub fn holds(&self, owner: &[Coord], device: usize) -> Result<bool, MachineError> {
        for c in owner {
            if self.index(device, &c.digit)? != c.index {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The number of the piece that `device` has (SPEC 2). 0 if the axis is not split. Also for the splits written in an operand, `x[hidden/chip]`.
    pub fn piece(&self, split: &[Digit], device: usize) -> Result<usize, MachineError> {
        split.iter().try_fold(0, |k, d| Ok(k * self.count(d)? + self.index(device, d)?))
    }

    /// 1 if the axis is not split.
    pub fn pieces(&self, split: &[Digit]) -> Result<usize, MachineError> {
        split.iter().try_fold(1usize, |n, d| n.checked_mul(self.count(d)?).ok_or(MachineError::TooManyPieces))
    }

    /// The sizes of the part on one device, with padding. They are the same on every device that holds the value.
    pub fn local_shape(&self, ty: &Type) -> Result<Vec<usize>, MachineError> {
        let each = ty.axes.iter().map(|a| {
            let none = || if a.size.bound().is_some() { MachineError::SizeAtStart { axis: a.to_string() } } else { MachineError::NoSize { axis: a.name.clone() } };
            let size = a.size.cells().ok_or_else(none)?;
            let pieces = self.pieces(&a.split).map_err(|e| MachineError::Axis { axis: a.to_string(), reason: e.into() })?;
            if size % pieces != 0 {
                return Err(MachineError::Pieces { axis: a.to_string(), pieces });
            }
            Ok(size / pieces)
        });
        each.collect()
    }

    /// The devices that differ from `device` in these digits only, itself included, in the order of their numbers.
    pub fn group(&self, digits: &[Digit], device: usize) -> Result<Vec<usize>, MachineError> {
        let mut all = vec![device];
        for d in digits {
            let mut next = vec![];
            for k in 0..self.place(d)?.1 {
                for &x in &all {
                    next.push(self.moved(x, d, k)?);
                }
            }
            all = next;
        }
        all.sort_unstable();
        all.dedup();
        Ok(all)
    }

    /// (sender, receiver). `None` if `device` is at neither `from` nor `to`.
    pub fn ends(&self, hops: &[Hop], device: usize) -> Result<Option<(usize, usize)>, MachineError> {
        let (mut sends, mut receives, mut sender, mut receiver) = (true, true, device, device);
        for h in hops {
            let k = self.index(device, &h.digit)?;
            sends &= k == h.from;
            receives &= k == h.to;
            sender = self.moved(sender, &h.digit, h.from)?;
            receiver = self.moved(receiver, &h.digit, h.to)?;
        }
        Ok((sends != receives).then_some((sender, receiver)))
    }

    /// The group of `device` in a stage `level[{…}{…}]`. A device that is not listed keeps its value: it is alone.
    pub(crate) fn stage(&self, level: &Name, sets: &[Vec<usize>], device: usize) -> Result<Vec<usize>, MachineError> {
        let mut listed: Vec<_> = sets.iter().flatten().collect();
        listed.sort_unstable();
        if listed.windows(2).any(|w| w[0] == w[1]) {
            return Err(MachineError::StageTwice { level: level.clone() });
        }
        let d = Digit { level: level.clone(), part: None };
        let k = self.index(device, &d)?;
        match sets.iter().find(|s| s.contains(&k)) {
            Some(s) => s.iter().map(|k| self.moved(device, &d, *k)).collect(),
            None => Ok(vec![device]),
        }
    }

    pub(crate) fn covers(&self, digits: &[Digit], level: &Name) -> bool {
        let whole = Digit { level: level.clone(), part: None };
        matches!((self.group(digits, 0), self.group(&[whole], 0)), (Ok(a), Ok(b)) if a == b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// 2 nodes of 4 chips of 3 cores.
    #[test_case("core" => 1; "the device has it alone")]
    #[test_case("chip" => 3; "the devices of an inner group")]
    #[test_case("node" => 12; "the devices of an outer group")]
    #[test_case("pod" => 24; "all devices, under the name of the outermost group")]
    fn devices_that_share(of: &str) -> usize {
        let levels = [("node", 2), ("chip", 4), ("core", 3)].map(|(l, n)| (Name::new(l).unwrap(), n));
        Machine::new(levels.to_vec(), vec![]).unwrap().sharing(&Name::new(of).unwrap())
    }

    /// On 2 nodes of 3 chips. A message goes from node 0 to node 1, also to another chip there if the line says so.
    #[test_case(&[("node", 0, 1)], 1 => Some((1, 4)); "the sender")]
    #[test_case(&[("node", 0, 1)], 4 => Some((1, 4)); "the receiver")]
    #[test_case(&[("node", 0, 1), ("chip", 2, 0)], 2 => Some((2, 3)); "the sender on another chip")]
    #[test_case(&[("node", 0, 1), ("chip", 2, 0)], 3 => Some((2, 3)); "the receiver on another chip")]
    #[test_case(&[("node", 0, 1), ("chip", 2, 0)], 5 => None; "its node receives, but not this chip")]
    fn both_ends_of_a_message(hops: &[(&str, usize, usize)], device: usize) -> Option<(usize, usize)> {
        let level = |l: &str| Name::new(l).unwrap();
        let hops: Vec<Hop> = hops.iter().map(|(l, from, to)| Hop { digit: Digit { level: level(l), part: None }, from: *from, to: *to }).collect();
        Machine::new(vec![(level("node"), 2), (level("chip"), 3)], vec![]).unwrap().ends(&hops, device).unwrap()
    }

    /// 12 cells over 2 chips and the 3 rounds of i: the first digit counts most.
    #[test_case("{a:12/(chip·i)}", 1 => (vec![2], 5); "pieces of what a device holds")]
    #[test_case("{a:12/(i·chip)}", 1 => (vec![2], 5); "pieces of a piece")]
    #[test_case("{a:12/i, b:4/chip}", 0 => (vec![4, 2], 2); "pieces of one axis")]
    fn a_round(ty: &str, device: usize) -> (Vec<usize>, usize) {
        let chip = Machine::new(vec![(Name::new("chip").unwrap(), 2)], vec![]).unwrap();
        let ty: Type = format!("{ty} f64").parse().unwrap();
        assert!(chip.local_shape(&ty).is_err());
        let m = chip.in_round(&Name::new("i").unwrap(), 3, 2);
        assert_eq!((m.levels(), m.devices()), (chip.levels(), 2));
        (m.local_shape(&ty).unwrap(), m.piece(&ty.axes[0].split, device).unwrap())
    }

    /// On 2 nodes of 3 chips. A group can have another link, but not another size.
    #[test_case("" => "node × 2, chip × 3"; "no group is different")]
    #[test_case("  level node[1] = chip × 3  ib bw=50\n" => "node × 2, chip × 3"; "another link")]
    #[test_case("  level node[1] = chip × 2  nvswitch bw=900\n" => "a group of another size: level node[1] = chip × 2  nvswitch bw=900"; "another size, which another level has")]
    fn groups_are_equally_large(line: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 3  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n{line}\nprogram\n  chip:ld1: load x ← ext → x : {{t:4}} f64 ^\n  return x\n");
        match Machine::of(&System::parse("t", &text).unwrap()) {
            Ok(m) => m.levels(),
            Err(MachineError::Sizes { line }) => format!("a group of another size: {line}"),
            Err(e) => panic!("{e}"),
        }
    }
}
