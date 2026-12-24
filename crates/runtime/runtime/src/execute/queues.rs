//! Which lines of a program wait for which, if it overlaps computing and communication.

use moonlet::BinaryName;
use moonlet_split::DeviceProgram;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The lines of a device program in queues: one for all that it computes and loads, and one for the communication of every binary.
///
/// ```text
/// chip:ld1: load … → x
/// chip:e1: silu x → y                 time       0    1    2    3    4
/// nvswitch:ar1: all_reduce x → z      chip       ld1  e1   e2   e3
/// chip:e2: silu y → w             →   ib                        ar2  ar2
/// ib:ar2: all_reduce z → u            nvswitch        ar1  ar1
/// chip:e3: silu w → q
/// ```
///
/// A queue has its lines in the order of the program. A line begins when the line before it in its queue has ended, and so have those that `after` names and
/// those that make what it reads. Lines of other devices do not count: the communication waits for them.
///
/// **A loop with communication is in several queues**, that of the computing and those of all binaries in it, and has them for itself until it
/// ends. Otherwise two devices could disagree whether a line of the loop or one after it comes first in a lane.
///
/// **Why no device waits for ever.** Every queue of every device is a part of one order, that of the system (see [`moonlet_split`]). Of all lines that never end, take
/// the one that comes first in it. All that it waits for is earlier in that order, so it has ended, on every device that takes part in the line. So all
/// of them begin it, and nothing else is in its lane: it ends.
pub(super) struct Queues<'a> {
    /// The lines that have to end before a line begins, for every line. All have smaller numbers.
    pub before: Vec<Vec<usize>>,
    /// What the device computes and loads, and all loops.
    pub compute: Vec<usize>,
    /// The other lines by binary, and nothing for a binary that is only in loops.
    pub lanes: BTreeMap<&'a BinaryName, Vec<usize>>,
}

impl<'a> Queues<'a> {
    pub fn of(program: &'a DeviceProgram) -> Queues<'a> {
        let (mut compute, mut lanes) = (vec![], BTreeMap::<_, Vec<_>>::new());
        let mut last: HashMap<Option<&BinaryName>, usize> = HashMap::new();
        let mut makes = HashMap::new();
        let numbers: HashMap<_, _> = program.steps.iter().enumerate().map(|(k, s)| (s.id(), k)).collect();
        let mut before = vec![];
        for (k, s) in program.steps.iter().enumerate() {
            let mut needs: BTreeSet<usize> = s.placed.lanes().into_iter().filter_map(|queue| last.insert(queue, k)).collect();
            needs.extend(s.placed.instr.after.iter().filter_map(|a| {
                let section = a.section.clone().or_else(|| s.section.clone());
                numbers.get(&moonlet::InstrRef { section, ..a.clone() })
            }));
            // `after` can lead to the line that makes a value through one of another device
            needs.extend(s.reads().into_iter().filter_map(|v| makes.get(v)));
            before.push(needs.into_iter().filter(|n| *n < k).collect());
            if s.section == program.section {
                makes.extend(s.placed.instr.outs().map(|o| (&o.name, k)));
            }
            if s.placed.lanes().contains(&None) { compute.push(k) } else { lanes.entry(&s.placed.binary).or_default().push(k) }
        }
        Queues { before, compute, lanes }
    }
}

/// A row for each queue, and a column for each unit of time, if every line begins as soon as it can. `lines` are the name, the queues, how long it takes and
/// the lines before it.
#[cfg(test)]
pub(super) fn drawn(lines: &[(String, Vec<String>, usize, Vec<usize>)]) -> String {
    let mut ends: Vec<usize> = vec![];
    let mut rows: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (name, queues, long, before) in lines {
        let begin = before.iter().map(|b| ends[*b]).max().unwrap_or(0);
        ends.push(begin + long);
        for q in queues {
            let row = rows.entry(q).or_default();
            assert!(row.len() <= begin, "{name} begins while its queue {q} is in use");
            row.resize(begin, "");
            row.resize(begin + long, name);
        }
    }
    let wide = 1 + lines.iter().map(|l| l.0.len()).max().unwrap_or(0);
    rows.iter().map(|(q, row)| format!("{q:9}{}", row.iter().map(|n| format!("{n:wide$}")).collect::<String>()).trim_end().to_string() + "\n").collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const LINES: &str = "  chip:ld1: load x ← ext → x : {a:4} f64 +node +chip
  chip:e1: silu x[a] → y : {a:4} f64 ^
  nvswitch:ar1: all_reduce x group=chip op=sum order=[0 1] → z : {a:4} f64 +node ^chip
  chip:e2: silu y[a] → w : {a:4} f64 ^
  ib:ar2: all_reduce z group=node op=sum order=[0 1] → u : {a:4} f64 ^
  chip:e3: silu w[a] → q : {a:4} f64 ^";

    /// The picture at [`Queues`]. One line after the other, this takes 8.
    #[test]
    fn a_device_computes_while_others_wait_for_messages() {
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels node × 2, chip × 2\n\nprogram\n{LINES}\n  return q\n");
        let p = DeviceProgram::parse("t", &text).unwrap();
        let lines: Vec<_> = p.steps.iter().zip(Queues::of(&p).before).map(|(s, before)| {
            let long = if s.placed.lanes().contains(&None) { 1 } else { 2 };
            (s.placed.instr.id.to_string(), vec![s.placed.binary.to_string()], long, before)
        }).collect();
        assert_eq!(drawn(&lines), "\
chip     ld1 e1  e2  e3
ib                   ar2 ar2
nvswitch     ar1 ar1
");
    }

    /// The lines before every line, and then the queues. The lines are not checked, so an `after` can be left out.
    #[test_case("", "" => "0: ; 1: 0; 2: 0; 3: 1; 4: 2; 5: 3 | 0 1 3 5 | ib 4 | nvswitch 2"; "a queue for each binary")]
    #[test_case("silu w[a]", "silu u[a]" => "0: ; 1: 0; 2: 0; 3: 1; 4: 2; 5: 3 4 | 0 1 3 5 | ib 4 | nvswitch 2"; "what makes a value comes first")]
    #[test_case("silu y[a] → w : {a:4} f64 ^", "silu y[a] → w : {a:4} f64 ^  after(nvswitch:ar1, sw:e7)" => "0: ; 1: 0; 2: 0; 3: 1 2; 4: 2; 5: 3 | 0 1 3 5 | ib 4 | nvswitch 2"; "after without a value, and a line of another device")]
    #[test_case("  ib:ar2: all_reduce z group=node", "  nvswitch:ar2: all_reduce x group=node" => "0: ; 1: 0; 2: 0; 3: 1; 4: 0 2; 5: 3 | 0 1 3 5 | nvswitch 2 4"; "one after the other in a lane")]
    #[test_case("silu y[a] → w : {a:4} f64 ^", "loop i:2 carry s=y → w : {a:4} f64 ^\n    nvswitch:ar3: all_gather s group=chip axis=a order=[0 1] → t : {a:4} f64 ^\n    yield t" => "0: ; 1: 0; 2: 0; 3: 1 2; 4: 2; 5: 3 | 0 1 3 5 | ib 4 | nvswitch 2"; "a loop waits for the lane that it uses")]
    #[test_case("silu y[a] → w : {a:4} f64 ^\n  ib:ar2: all_reduce z group=node", "loop i:2 carry s=y → w : {a:4} f64 ^\n    ib:ar3: all_gather s group=chip axis=a order=[0 1] → t : {a:4} f64 ^\n    yield t\n  ib:ar2: all_reduce x group=node" => "0: ; 1: 0; 2: 0; 3: 1; 4: 0 3; 5: 3 | 0 1 3 5 | ib 4 | nvswitch 2"; "and the lane waits for the loop")]
    fn lines_that_wait(old: &str, new: &str) -> String {
        assert!(LINES.contains(old));
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels node × 2, chip × 2\n\nprogram\n{}\n  return q\n", LINES.replacen(old, new, 1));
        let p = DeviceProgram::parse("t", &text).unwrap();
        let q = Queues::of(&p);
        let list = |all: &[usize]| all.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" ");
        let before: Vec<_> = q.before.iter().enumerate().map(|(k, b)| format!("{k}: {}", list(b))).collect();
        let lanes: String = q.lanes.iter().map(|(name, k)| format!(" | {name} {}", list(k))).collect();
        format!("{} | {}{lanes}", before.join("; "), list(&q.compute))
    }
}
