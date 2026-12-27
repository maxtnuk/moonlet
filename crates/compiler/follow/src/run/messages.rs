//! Messages between two ranks, with `send` and `recv`.
//!
//! The first `send` from rank 0 to rank 1 belongs to the first `recv` of rank 1 from rank 0, and so on, within each group:
//!
//! ```text
//! rank 0: isend(g, 1), isend(a, 1)      rank 1: irecv(x, 0), irecv(y, 0)      x is g now, and y is a
//! ```
//!
//! NCCL pairs them so and does not look at the tags. Gloo looks for the same tag. Where the two ways give different pairs, nothing is known.
//!
//! What arrives is what was sent, whether or not the system has this message. So a program that sends more, or on another way, is not
//! `different` for that: only a value that is used in a wrong place is, and a message of the system that nobody sends.

use std::collections::HashMap;
use crate::cells::number::elem;
use crate::compute::{Known, Lost, Proof};
use crate::log::{Event, Tensor};
use crate::piece::Piece;
use crate::replay::Node;
use crate::run::{Rank, Run, Started};
use crate::system::Moves;

impl Started {
    /// Whether it is between two ranks, so that the others of the group do not count it.
    pub(super) fn is_message(&self) -> bool {
        matches!(self.call.op.as_str(), "c10d::send" | "c10d::recv_" | "c10d::recv_any_source_")
    }

    /// For a message: whether this is its sender, the rank at the other end, and the tag.
    pub(super) fn message(&self) -> Option<(bool, usize, i64)> {
        let (sends, other) = match self.call.op.as_str() {
            "c10d::send" => (true, "dst"),
            "c10d::recv_" => (false, "src"),
            _ => return None,
        };
        // the number that the rank has in the group
        let other = usize::try_from(self.call.arg(other).whole()?).ok()?;
        Some((sends, *self.group.ranks.get(other)?, self.call.arg("tag").whole()?))
    }
}

impl Rank {
    /// Whether it sent or got something that is no line of the system.
    pub(super) fn has_other_messages(&self) -> bool {
        self.started.iter().enumerate().any(|(k, s)| s.message().is_some() && !self.did.contains_key(&k))
    }

    fn waited_before(&self, a: usize, b: usize) -> bool {
        let (a, b) = (self.started[a].work, self.started[b].work);
        let waited = self.log.events.iter().position(|e| matches!(e, Event::Waited { work } if *work == a));
        let began = self.log.events.iter().position(|e| matches!(e, Event::Begin { work, .. } if *work == b));
        matches!((waited, began), (Some(w), Some(b)) if w < b)
    }
}

impl Run<'_> {
    /// All messages between the same two ranks in the same direction and group, at one of the ends, in their order.
    fn messages(&self, (r, k): (usize, usize), here: bool) -> Vec<usize> {
        let one = &self.ranks[r].started[k];
        let Some((sends, other, _)) = one.message() else { return vec![] };
        let (rank, want) = if here { (r, (sends, other)) } else { (other, (!sends, r)) };
        let all = self.ranks[rank].started.iter().enumerate();
        all.filter(|(_, s)| s.group == one.group && s.message().is_some_and(|m| (m.0, m.1) == want)).map(|x| x.0).collect()
    }

    /// A rank came to one end of a message. If the other one is there too, it arrives.
    pub(super) fn message(&mut self, r: usize, k: usize) {
        let (own, others) = (self.messages((r, k), true), self.messages((r, k), false));
        let Some(((sends, other, _), n)) = self.ranks[r].started[k].message().zip(own.iter().position(|j| *j == k)) else { return };
        let Some(j) = others.get(n) else { return };
        let tags = |r: usize, all: &[usize]| all[..=n].iter().map(|k| self.ranks[r].started[*k].message().map(|m| m.2)).collect::<Vec<_>>();
        let paired = tags(r, &own) == tags(other, &others);
        let (from, to) = if sends { ((r, k), (other, *j)) } else { ((other, *j), (r, k)) };
        let known = self.arrived(from, to, paired);
        let sent = &self.ranks[from.0].started[from.1];
        let (node, shape) = (sent.node, sent.sent.as_ref().map(|t| t.shape.clone()));
        let target: Option<Tensor> = self.ranks[to.0].started[to.1].sent.as_deref().cloned();
        let node = match (node, target) {
            _ if !paired => None,
            (Some(n), Some(t)) if shape.as_ref() == Some(&t.shape) => Some(n),
            (Some(n), Some(out)) => Some(self.node(Node::Gathered { parts: vec![n], out })),
            _ => None,
        };
        let s = &mut self.ranks[to.0].started[to.1];
        (s.given, s.made, s.nodes) = (known.clone(), Some(vec![known.into()]), vec![node]);
    }

    /// What the receiver has after the message. `paired`: whether it is known that these two belong together.
    fn arrived(&mut self, from: (usize, usize), to: (usize, usize), paired: bool) -> Known {
        let (a, b) = (&self.ranks[from.0].started[from.1], &self.ranks[to.0].started[to.1]);
        let (place, there) = (a.call.place.clone(), b.call.place.clone());
        let told = |sure| Lost { told: true, ..Lost::new(sure, "a message", &there) };
        // an earlier `recv` from any rank may have taken this message
        let taken = self.ranks[to.0].started[..to.1].iter().any(|s| s.group == b.group && s.call.op == "c10d::recv_any_source_");
        let (Some(sent), Some(target)) = (&a.sent, &b.sent) else { return Err(told(false)) };
        if !paired || taken {
            let why = if taken { "another `recv` takes what comes from any rank" } else { "the tags are in another order than the messages, and not every library looks at them" };
            self.say(false, to.0, &there, format!("which message of rank {} this gets is not known: {why}", from.0));
            return Err(told(false));
        }
        let cells = |t: &Tensor| t.shape.iter().product::<usize>();
        if cells(sent) != cells(target) || sent.dtype != target.dtype {
            let shown = |t: &Tensor| format!("`{}{:?}`", elem(&t.dtype), t.shape);
            let text = format!("`recv` of {} from rank {}, which sends {} at {place}", shown(target), from.0, shown(sent));
            self.say(true, to.0, &there, text);
            return Err(told(true));
        }
        let shape = target.shape.clone();
        let given = match a.given.clone() {
            Ok(given) => given,
            Err(e) => {
                // a program can pack its values in another way for the way between the ranks
                if !e.told {
                    self.say_cause(Proof::Open, from.0, e.given_to("send", &place, None), &e);
                }
                return Err(told(false));
            }
        };
        self.line_of(from, to, &given);
        let all: Vec<Piece> = given.iter().filter_map(|p| p.viewed(&shape)).collect();
        if all.is_empty() { Err(Lost::new(false, format!("the shape {shape:?} of what is received"), &there)) } else { Ok(all) }
    }

    /// Looks for the line of the system that sends this, and says so if there is none.
    fn line_of(&mut self, from: (usize, usize), to: (usize, usize), given: &[Piece]) {
        let p = self.program;
        let line = p.exchanges.iter().enumerate().position(|(k, x)| {
            let same = |g: &Piece| g.of == x.of && g.sums.is_empty() && g.fixed == x.pieces[from.0];
            x.moves == Moves::Send && x.groups[from.0] == [from.0, to.0] && given.iter().any(same) && !self.ranks[from.0].done.contains(&k)
        });
        let Some(line) = line else {
            let place = self.ranks[from.0].started[from.1].call.place.clone();
            return self.say_of_value(false, from.0, &place, format!("`send` of {} to rank {}, which the plan does not do, or not so often", p.name(&given[0]), to.0));
        };
        for (r, call) in [from, to] {
            self.ranks[r].done.insert(line);
            self.ranks[r].did.insert(call, line);
        }
    }

    /// Says that a message has only one end, if that is so when no rank can go on.
    pub(super) fn unmet(&mut self, r: usize, k: usize) {
        let (own, others) = (self.messages((r, k), true), self.messages((r, k), false));
        let s = &self.ranks[r].started[k];
        let Some((sends, other, _)) = s.message().filter(|_| own.iter().position(|j| *j == k).is_some_and(|n| n >= others.len())) else { return };
        let finished = self.ranks[other].log.events.last() == Some(&Event::Finished) && self.ranks[other].at == self.ranks[other].log.events.len();
        // the other rank could have sent or received it with a call that is not understood
        let sure = finished && self.ranks[other].started.iter().all(|s| s.moves.is_some() || !s.is_message());
        let text = if sends { format!("{} to rank {other}, which does not receive it", self.describe(s)) } else { format!("waits for a message of rank {other}, which does not send it") };
        let place = s.call.place.clone();
        self.say(sure, r, &place, text);
    }

    /// Whether two ranks do the exchanges `a` and `b` in different orders, and each waits for the first one before it begins the second. If a
    /// `send` waits for its receiver, neither goes on:
    ///
    /// ```text
    /// rank 0   dist.send(a, 1)   dist.send(b, 1)
    /// rank 1   dist.recv(b, 0)   dist.recv(a, 0)
    /// ```
    ///
    /// `at`: the number of the call for each exchange, by rank.
    pub(super) fn waits_for_ever(&self, [a, b]: [usize; 2], at: &[HashMap<usize, usize>]) -> bool {
        let p = &self.program.exchanges;
        let waits = |first: usize, second: usize| -> Vec<usize> {
            let calls = at.iter().enumerate().filter_map(|(r, at)| Some((r, *at.get(&first)?, *at.get(&second)?)));
            calls.filter(|(r, x, y)| x < y && self.ranks[*r].waited_before(*x, *y)).map(|c| c.0).collect()
        };
        let (one, other) = (waits(a, b), waits(b, a));
        one.iter().any(|r| other.iter().any(|o| p[a].groups[*r].contains(o) && p[b].groups[*r].contains(o)))
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, inputs, Answer};
    use test_case::test_case;

    /// Rank 0 has `a` and `b`, and rank 1 needs both.
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 3  nvswitch bw=900

program
  chip:ld1: load a ← ext → a : {t:4} f32 @chip:0
  nvswitch:sd1: send a group=chip from=0 to=1 → a.1 : {t:4} f32 @chip:1  after(chip:ld1)
  chip:ld2: load b ← ext → b : {t:4} f32 @chip:0
  nvswitch:sd2: send b group=chip from=0 to=1 → b.1 : {t:4} f32 @chip:1  after(chip:ld2)
  chip:e1: sub a.1[t], b.1[t] → y : {t:4} f32 @chip:1  after(nvswitch:sd1, nvswitch:sd2)
  return y
";

    const A: &str = "c10d::send(tensors=[%0], dst=1, tag=0)";

    const B: &str = "c10d::send(tensors=[%1], dst=1, tag=0)";

    const X: &str = "c10d::recv_(tensors=[%0:float32[4]&0], src=0, tag=0)";

    const Y: &str = "c10d::recv_(tensors=[%1:float32[4]&1], src=0, tag=0)";

    const SUB: &str = "aten::sub(self=%0, other=%1, alpha=1) -> %2:float32[4]&2 @ f.py:9\nresult %2 @ f.py:9\n";

    /// Each call begins, and is waited for after all have begun.
    fn calls(all: &[&str]) -> String {
        let begin = all.iter().enumerate().map(|(k, c)| format!("begin {k} {c} group 0 [0,1,2] @ f.py:{k}\n"));
        begin.chain((0..all.len()).map(|k| format!("waited {k}\n"))).collect()
    }

    fn said(system: &str, runs: [String; 3]) -> String {
        let log = |(k, run)| (format!("{k}"), format!("moonlet recording 1\nrank {k} of 3\n{run}finished\n"));
        let logs: Vec<_> = runs.into_iter().enumerate().map(log).collect();
        let (name, found) = match follow(&moonlet::System::parse("f", system).unwrap(), &logs, &moonlet::ops::known()) {
            Ok(Answer::Matches(_) | Answer::MatchesIf(..)) => return "matches".into(),
            Ok(Answer::Different(f)) => ("different", f),
            Ok(Answer::LooksEqual(f)) => ("looks equal", f),
            Ok(Answer::Unclear(f)) => ("unclear", f),
            Err(e) => return format!("error: {e}"),
        };
        format!("{name}: {}", found[0])
    }

    const INPUTS: &str = "input a %0:float32[4]&0 at [0]\ninput b %1:float32[4]&1 at [0]\n";

    #[test_case(&[A, B], &[X, Y] => "matches"; "in one order")]
    #[test_case(&[B, A], &[Y, X] => "matches"; "in another order, on both")]
    #[test_case(&[A, B], &[Y, X] => "different: rank 1, f.py:9: the result is not `y`: `scale by=-1.0` of `y`, which the plan does not compute"; "in two orders")]
    #[test_case(&[&A.replace("tag=0", "tag=5"), B], &[&X.replace("tag=0", "tag=5"), Y] => "matches"; "with tags")]
    #[test_case(&[&A.replace("tag=0", "tag=5"), B], &[Y, &X.replace("tag=0", "tag=5")] => "unclear: rank 1, f.py:0: which message of rank 0 this gets is not known: the tags are in another order than the messages, and not every library looks at them\n  note: the same at :1"; "tags in another order")]
    #[test_case(&[A, B], &[&X.replace("[4]", "[1]"), Y] => "different: rank 1, f.py:0: `recv` of `f32[1]` from rank 0, which sends `f32[4]` at f.py:0"; "another size")]
    #[test_case(&[A, B], &[&X.replace("float32", "int32"), Y] => "different: rank 1, f.py:0: `recv` of `i32[4]` from rank 0, which sends `f32[4]` at f.py:0"; "another type")]
    #[test_case(&[A, B, A], &[X, Y] => "different: rank 0, f.py:2: `send` of `a` `f32[4]` to rank 1, which does not receive it"; "nobody receives it")]
    #[test_case(&[A], &[X, Y] => "different: rank 1, f.py:1: waits for a message of rank 0, which does not send it"; "nobody sends it")]
    #[test_case(&[A, B], &["c10d::recv_any_source_(tensors=[%0:float32[4]&0], tag=0)", Y] => "unclear: rank 1, f.py:0: `recv_any_source_` is not understood here"; "from any rank")]
    #[test_case(&[A, B], &["c10d::recv_(tensors=[%0:float32[4]&0, %1:float32[4]&1], src=0, tag=0)"] => "unclear: rank 1, f.py:0: `recv` is not understood here"; "two tensors")]
    fn two_messages(sent: &[&str], received: &[&str]) -> String {
        said(SYSTEM, [INPUTS.to_string() + &calls(sent), calls(received) + SUB, String::new()])
    }

    #[test_case("waited 0\n", "" => "matches"; "after it waited")]
    #[test_case("", "waited 0\n" => "different: rank 0, f.py:2: writes to a tensor of the `send` at f.py:0, for which it has not waited"; "before it waited")]
    fn a_tensor_that_is_sent_is_written(before: &str, after: &str) -> String {
        let begin = |k: usize, c: &str| format!("begin {k} {c} group 0 [0,1,2] @ f.py:{k}\n");
        let run = [INPUTS, &begin(0, A), &begin(1, B), before, "aten::zero_(self=!%0) -> %0 @ f.py:2\n", after, "waited 1\n"].concat();
        said(SYSTEM, [run, calls(&[X, Y]) + SUB, String::new()])
    }

    #[test]
    fn a_message_is_used_before_it_is_waited_for() {
        let early = calls(&[X, Y]).replace("waited 0\nwaited 1\n", "") + SUB + "waited 0\nwaited 1\n";
        let said = said(SYSTEM, [INPUTS.to_string() + &calls(&[A, B]), early, String::new()]);
        assert_eq!(said, "different: rank 1, f.py:9: the result is not `y`: the result of the `recv` at f.py:0 is used before it is waited for");
    }

    /// The system sends both to rank 2. The run gives `a` to rank 1 too, and that is not the line of the system, also if it comes first.
    #[test]
    fn a_message_to_a_rank_that_does_not_need_it() {
        let system = SYSTEM.replace("to=1", "to=2").replace("@chip:1", "@chip:2");
        let to = |c: &str| c.replace("dst=1", "dst=2");
        let runs = [INPUTS.to_string() + &calls(&[A, &to(A), &to(B)]), calls(&[X]), calls(&[X, Y]) + SUB];
        assert_eq!(said(&system, runs), "unclear: rank 0, f.py:0: `send` of `a` to rank 1, which the plan does not do, or not so often");
    }

    /// The numbers of the ranks are those within the group.
    #[test_case("[1,0]", "dst=0", "src=1" => "matches"; "in another order")]
    #[test_case("[0,1]", "dst=1", "src=0" => "matches"; "in the same order")]
    #[test_case("[0,1]", "dst=7", "src=7" => "unclear: rank 0, f.py:0: `send` is not understood here\n  note: the same at :1"; "a number that the group does not have")]
    fn ranks_of_a_group(group: &str, dst: &str, src: &str) -> String {
        let of = |all: &[&str]| calls(all).replace("[0,1,2]", group).replace("dst=1", dst).replace("src=0", src);
        said(SYSTEM, [INPUTS.to_string() + &of(&[A, B]), of(&[X, Y]) + SUB, String::new()])
    }

    /// The system does not say what a rank does with an input that others load.
    #[test]
    fn an_input_of_another_device() {
        let runs = [INPUTS.to_string() + &calls(&[A, B]), calls(&[X, Y]) + SUB, "input a %0:float32[4]&0 at [0]\n".into()];
        assert_eq!(said(SYSTEM, runs), "unclear: rank 2: the run reads `a`, which only other devices load in the plan");
        let log = |k: usize| (String::new(), format!("moonlet recording 1\nrank {k} of 3\ninput a %0:float32[4]&0 at [0]\n"));
        let found = inputs(&moonlet::System::parse("f", SYSTEM).unwrap(), &[0, 1, 2].map(log), &moonlet::ops::known()).unwrap();
        assert_eq!(found.iter().map(|i| i.rank).collect::<Vec<_>>(), [0]);
    }

    /// Ranks 0 and 1 give each other a value. If a `send` waits for its receiver, two that both send first and wait stand still.
    #[test_case(false, true => "matches"; "one sends first")]
    #[test_case(true, false => "matches"; "both send first, and wait later")]
    #[test_case(true, true => "different: rank 1: begins `nvswitch:sd2` before `nvswitch:sd1`, and rank 0 begins them in the other order\n  note: libraries such as NCCL can wait for ever then"; "both send first, and wait")]
    fn both_ways(both: bool, wait: bool) -> String {
        let system = SYSTEM.split_once("  chip:ld2").unwrap().0.to_string() + "  chip:ld2: load b ← ext → b : {t:4} f32 @chip:1
  nvswitch:sd2: send b group=chip from=1 to=0 → b.1 : {t:4} f32 @chip:0  after(chip:ld2)
  return a.1, b.1
";
        let run = |name: &str, other: usize, first: bool| {
            let send = format!("c10d::send(tensors=[%0], dst={other}, tag=0) group 0 [0,1,2] @ f.py:1\n");
            let recv = format!("c10d::recv_(tensors=[%1:float32[4]&1], src={other}, tag=0) group 0 [0,1,2] @ f.py:2\n");
            let (a, b) = if first { (send, recv) } else { (recv, send) };
            let (a, b) = (format!("begin 0 {a}"), format!("begin 1 {b}"));
            let all = if wait { [a, "waited 0\n".into(), b, "waited 1\n".into()].concat() } else { [a, b, "waited 0\nwaited 1\n".into()].concat() };
            format!("input {name} %0:float32[4]&0 at [0]\n{all}result %1 @ f.py:3\n")
        };
        said(&system, [run("a", 1, true), run("b", 0, both), String::new()])
    }

    /// Every rank has another part of the sum, and the one that gets it has none of its own.
    #[test]
    fn a_part_of_a_sum_is_not_sent() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {t:4/chip} f32 @node:0
  chip:e1: sum x[t/chip] over=t → s.p : {} f32 +chip @node:0  after(chip:ld1)
  ib:sd1: send s.p group=node from=0 to=1 → s.q : {} f32 +chip @node:1  after(chip:e1)
  nvswitch:ar1: all_reduce s.q group=chip op=sum order=[0 1] → s : {} f32 ^chip @node:1  after(ib:sd1)
  return s
"#;
        assert_eq!(said(system, Default::default()), "error: ib:sd1: send of a part of the sum s.p, which is not supported here yet");
    }
}
