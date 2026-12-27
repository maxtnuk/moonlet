//! Which devices communicate with each other in a line.

use super::Levels;
use crate::error::PeersError;
use crate::ops::{Collective, Kind, Op, Participants};
use crate::types::{Digit, Hop, Name, Type};
use std::collections::BTreeMap;

/// Devices that communicate among themselves, by their numbers in the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peers {
    pub devices: Vec<usize>,
    /// (sending device, receiving device)
    pub pairs: Vec<(usize, usize)>,
}

impl Peers {
    /// Each with every other one.
    fn all(devices: Vec<usize>) -> Peers {
        let pairs = devices.iter().flat_map(|a| devices.iter().filter(move |b| *b != a).map(move |b| (*a, *b))).collect();
        Peers { devices, pairs }
    }
}

impl Levels {
    /// The groups of devices that communicate in this line at the same time. Only those with a value to send: for `@node:1`, no chips of node 0. For
    /// a stage, first all its sets in the first group of the level, then all in the second one. None for a line without communication, and for a
    /// `move`, whose sender is in another program.
    ///
    /// The line can break rules. `inputs` are the types of the values read.
    pub fn peers(&self, op: &Op, inputs: &[&Type], out: &Type) -> Result<Vec<Peers>, PeersError> {
        let Some(x) = inputs.first() else { return Ok(vec![]) };
        match op.kind() {
            Kind::Collective(c) => self.together(op, c, inputs, out),
            Kind::Send { hops, .. } => self.sends(x, hops),
            Kind::Load { .. } | Kind::Compute | Kind::Move { .. } | Kind::Loop { .. } => Ok(vec![]),
        }
    }

    /// The numbers of the devices that have a value of this type. Owners on `ignored` do not count.
    pub fn owners(&self, t: &Type, ignored: Option<&Name>) -> Result<Vec<usize>, PeersError> {
        let mut all: Vec<usize> = (0..self.levels.iter().map(|l| l.count).product()).collect();
        for c in t.owner.iter().filter(|c| Some(&c.digit.level) != ignored) {
            let (step, count) = self.known(&c.digit)?;
            all.retain(|d| d / step % count == c.index);
        }
        Ok(all)
    }

    /// [`Levels::place`], or an error if no device has this digit.
    fn known(&self, d: &Digit) -> Result<(usize, usize), PeersError> {
        self.place(d).filter(|(step, count)| step * count > 0).ok_or_else(|| PeersError::NoDigit { digit: d.clone() })
    }

    fn together(&self, op: &Op, c: &dyn Collective, inputs: &[&Type], out: &Type) -> Result<Vec<Peers>, PeersError> {
        let digits = match c.participants(op, inputs, out) {
            Participants::Digits(digits) | Participants::Pieces(digits) => digits,
            Participants::Stage { level, sets, .. } => {
                let (step, count) = self.known(&Digit::whole(level))?;
                if let Some(k) = sets.iter().flatten().find(|k| **k >= count) {
                    return Err(PeersError::NoDevice { digit: Digit::whole(level), index: *k });
                }
                let firsts = self.owners(inputs[0], Some(level))?.into_iter().filter(|d| d / step % count == 0);
                return Ok(firsts.flat_map(|f| sets.iter().map(move |s| Peers::all(s.iter().map(|k| f + k * step).collect()))).collect());
            }
        };
        let places = digits.iter().map(|d| self.known(d)).collect::<Result<Vec<_>, _>>()?;
        let mut by_rest: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for d in self.owners(inputs[0], op.level())? {
            // the number of the device with 0 in each of these digits
            let rest = places.iter().fold(d, |n, (step, count)| n - n / step % count * step);
            by_rest.entry(rest).or_default().push(d);
        }
        let root = c.root(op);
        let one = |g: Vec<usize>| {
            let Some(root) = root else { return Ok(Peers::all(g)) };
            let r = *g.get(root).ok_or(PeersError::NoRoot { root })?;
            Ok(Peers { pairs: g.iter().filter(|d| **d != r).map(|d| (r, *d)).collect(), devices: g })
        };
        by_rest.into_values().map(one).collect()
    }

    fn sends(&self, x: &Type, hops: &[Hop]) -> Result<Vec<Peers>, PeersError> {
        let mut all: Vec<(usize, usize)> = self.owners(x, None)?.into_iter().map(|d| (d, d)).collect();
        for h in hops {
            let (step, count) = self.known(&h.digit)?;
            if h.to >= count {
                return Err(PeersError::NoDevice { digit: h.digit.clone(), index: h.to });
            }
            all.retain(|(from, _)| from / step % count == h.from);
            all.iter_mut().for_each(|(_, to)| *to = *to - *to / step % count * step + h.to * step);
        }
        Ok(all.into_iter().map(|(from, to)| Peers { devices: vec![from, to], pairs: vec![(from, to)] }).collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::Topology;
    use crate::types::Instr;
    use test_case::test_case;

    /// Of a line that reads `x`, on 2 nodes of 4 chips: the devices of each group.
    fn groups(x: &str, line: &str, out: &str) -> Result<Vec<Vec<usize>>, String> {
        let mut levels = Topology::parse("t", "level chip device\nlevel node = chip × 4  nvswitch\nlevel pod = node × 2  ib").unwrap().levels().unwrap();
        levels.levels[1].parts = vec![0, 2, 2];
        let i: Instr = format!("l1: {line} → y : {out}").parse().unwrap();
        levels.peers(&i.op, &[&x.parse().unwrap()], &i.out.ty).map(|all| all.into_iter().map(|g| g.devices).collect()).map_err(|e| e.to_string())
    }

    const GATHER: &str = "all_gather x group=chip axis=t order=[0 1 2 3]";

    #[test_case("{t:8/chip} f64", GATHER => Ok(vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]); "the chips of each node")]
    #[test_case("{t:8/chip} f64 @node:1", GATHER => Ok(vec![vec![4, 5, 6, 7]]); "of one node")]
    #[test_case("{t:8/node} f64", "all_gather x group=node axis=t order=[0 1]" => Ok(vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]]); "the nodes")]
    #[test_case("{t:8/(node·chip)} f64", GATHER => Ok(vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]); "only the level of the line")]
    #[test_case("{t:8/chip.a} f64", GATHER => Err("digit `chip.a` is not in the topology".to_string()); "a digit without devices")]
    #[test_case("{t:8} f64 @chip:1", "broadcast x group=chip root=1" => Ok(vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]); "the owner within the level is the root")]
    #[test_case("{t:8} f64 @chip:1", "broadcast x group=chip root=4" => Err("root `4` is outside the group".to_string()); "a root that is not there")]
    #[test_case("{t:8} f64 +chip", "all_reduce x group=chip[{0 1}{2 3}] op=sum order=[0 1]" => Ok(vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6, 7]]); "the sets of a stage")]
    #[test_case("{t:8} f64 +chip", "all_reduce x group=chip[{0 9}] op=sum order=[0 1]" => Err("`chip` has no device 9".to_string()); "a set with a number that is too large")]
    #[test_case("{t:8} f64 @chip:3", "send x group=chip from=3 to=0" => Ok(vec![vec![3, 0], vec![7, 4]]); "back to the first")]
    #[test_case("{t:8} f64 @node:0 @chip:3", "send x group=node·chip from=0·3 to=1·1" => Ok(vec![vec![3, 5]]); "over two levels")]
    #[test_case("{t:8} f64 @chip:0", "send x group=chip from=1 to=0" => Ok(vec![]); "from a device without the value")]
    #[test_case("{t:8} f64 @chip:0", "send x group=chip from=0 to=4" => Err("`chip` has no device 4".to_string()); "to a device that is not there")]
    #[test_case("{t:8} f64", "silu x[t]" => Ok(vec![]); "no communication")]
    fn who_communicates(x: &str, line: &str) -> Result<Vec<Vec<usize>>, String> {
        groups(x, line, "{t:8} f64")
    }

    /// A line with a mistake can name a level and a digit of it.
    #[test]
    fn a_digit_that_is_there_twice() {
        assert_eq!(groups("{t:8/(chip·chip.b)} f64", GATHER, "{t:8} f64"), Ok(vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]));
    }
}
