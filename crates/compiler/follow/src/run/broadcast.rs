//! A `broadcast`, which no system has: one rank hands its value to the others.
//!
//! ```text
//! x = load() if rank == 0 else torch.empty(8, 4)
//! dist.broadcast(x, 0)                             afterwards every rank has the x of rank 0
//! ```
//!
//! What the other ranks had there is gone. If the system gives all of them this value anyway, the broadcast changes nothing, and it is only told
//! in a note. But a program can also do an exchange of the system in this way, so what is missing after one is no mistake for sure.
//!
//! An input can be handed out whole although the system gives each rank only a piece of it. That is told too, with the bytes. What each rank cuts
//! from it is followed as any other tensor, so another piece than that of the system is still a mistake.

use std::collections::BTreeMap;
use std::rc::Rc;
use moonlet::Type;
use crate::compute::Proof;
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::run::{Run, State};
use crate::run::count::width;
use crate::run::end::NAMED;
use crate::run::spread::within;
use crate::system::Program;

/// Who has the value that all get, by its number in the group, and the tensor in which it is.
#[derive(Debug, Clone)]
pub(crate) struct Root {
    pub(crate) number: usize,
    pub(crate) sent: Rc<Tensor>,
}

/// What the ranks of a group have in the system of a value that one of them hands to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Has {
    Loaded,
    Somewhere,
    /// It loads a piece of what it gets.
    Divided,
    /// It loads a piece in the system, and in the run it read all of the input by itself.
    Read,
}

/// The bytes that a rank gets or reads, and those that it loads in the system.
pub(super) type Bytes = Option<[usize; 2]>;

/// A value that the ranks have in the system without this.
pub(super) struct Handed {
    pub(super) how: &'static str,
    pub(super) has: Has,
    /// Whether all ranks of the run were there.
    pub(super) all: bool,
    pub(super) name: String,
    pub(super) bytes: Bytes,
}

impl Call {
    pub(crate) fn root(&self) -> Option<Root> {
        let (root, sent) = match self.op.as_str() {
            "c10d::broadcast_" if *self.arg("config") == Arg::None && *self.arg("root_tensor") == Arg::Number(0.0) => ("root_rank", "tensors"),
            "_c10d_functional::broadcast" => ("src", "input"),
            _ => return None,
        };
        let (Arg::Number(number), [sent]) = (self.arg(root), &self.tensors(sent)[..]) else { return None };
        (*number >= 0.0).then(|| Root { number: *number as usize, sent: sent.clone() })
    }
}

impl Program {
    /// Whether device `r` has all cells of this piece in the system, or loads some of them.
    pub(super) fn there(&self, p: &Piece, r: usize) -> Option<Has> {
        if !p.sums.is_empty() {
            return None;
        }
        let loaded = self.loads.values().flatten().filter(|(id, _)| *id == p.of).map(|(_, ty)| (Has::Loaded, ty));
        let fits = |ty: &Type| !ty.is_partial() && self.holds(ty, r) && self.fixed(ty, r).is_ok_and(|own| within(&p.fixed, &own));
        loaded.chain(self.named(p.of).iter().map(|(_, ty)| (Has::Somewhere, ty))).find(|(_, ty)| fits(ty)).map(|x| x.0).or_else(|| self.own_of(p, r).map(|_| Has::Divided))
    }
}

impl Program {
    /// The name and the type of the input that device `r` loads, if this piece has all cells of it.
    fn own_of(&self, p: &Piece, r: usize) -> Option<(&String, &Type)> {
        let own = |id: usize, ty: &Type| id == p.of && !ty.is_padded() && self.holds(ty, r) && self.fixed(ty, r).is_ok_and(|own| within(&own, &p.fixed));
        let all = self.loads.iter().flat_map(|(name, all)| all.iter().map(move |x| (name, x)));
        all.filter(|_| p.sums.is_empty()).find(|(_, (id, ty))| own(*id, ty)).map(|(name, (_, ty))| (name, ty))
    }
}

impl Run<'_> {
    /// `false` if the tensors of the ranks do not fit each other.
    pub(super) fn meet_broadcast(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let Some(roots) = calls.iter().map(|c| of(c).root.clone()).collect::<Option<Vec<Root>>>() else { return false };
        let (number, sent) = (roots[0].number, &roots[0].sent);
        if number >= calls.len() || roots.iter().any(|x| x.number != number || x.sent.shape != sent.shape || x.sent.dtype != sent.dtype) {
            return false;
        }
        let from = of(&calls[number]);
        let (known, node) = (from.given.clone(), from.node);
        if calls.len() > 1 {
            match &known {
                Ok(all) => self.handed(calls, places, all, &sent.dtype.clone()),
                Err(e) if e.told => {}
                Err(e) => {
                    self.say_cause(Proof::Open, calls[number].0, e.given_to("broadcast", &places[number], None), e);
                }
            }
        }
        for (r, k) in calls {
            let s = &mut self.ranks[*r].started[*k];
            (s.given, s.made, s.nodes) = (known.clone(), Some(vec![State::from(known.clone())]), vec![node]);
        }
        true
    }

    /// The ranks have the value `all` now, which is a piece of each of these.
    fn handed(&mut self, calls: &[(usize, usize)], places: &[String], all: &[Piece], dtype: &str) {
        let program = self.program;
        let mut best: Option<(Has, &Piece)> = None;
        for p in all {
            let each = calls.iter().map(|c| program.there(p, c.0)).collect::<Option<Vec<Has>>>();
            if let Some(has) = each.and_then(|x| x.into_iter().max()) && best.is_none_or(|b| has < b.0) {
                best = Some((has, p));
            }
        }
        // the system can also have all of it later, after an `all_gather`
        let input = |has: Has, p: &Piece| has != Has::Loaded && calls.iter().all(|c| program.own_of(p, c.0).is_some());
        if let Some((has, p)) = best && input(has, p) {
            let ranks: Vec<usize> = calls.iter().map(|c| c.0).collect();
            self.handed_input("broadcast", &ranks, calls.len() == self.ranks.len(), p, dtype);
        } else if let Some((has, p)) = best {
            // the system can have one name for the whole value and another one for a piece of it
            let same = |ty: &Type| !ty.is_partial() && program.fixed(ty, calls[0].0).is_ok_and(|own| own == p.fixed);
            let name = program.named(p.of).iter().find(|(_, ty)| same(ty)).map_or_else(|| program.name(p), |x| x.0.to_string());
            self.handed.push(Handed { how: "broadcast", has, all: calls.len() == self.ranks.len(), name, bytes: None });
        } else {
            let text = format!("broadcast of {}, which not all of these ranks have in the plan", program.name(&all[0]));
            calls.iter().zip(places).for_each(|(c, place)| self.say_of_value(false, c.0, place, text.clone()));
        }
        for (r, _) in calls {
            // an input that this rank did not have to read
            for (name, loads) in &program.loads {
                let own = |id: usize, ty: &Type| program.holds(ty, *r) && all.iter().any(|p| p.of == id && program.fixed(ty, *r).is_ok_and(|own| p.fixed == own));
                if loads.iter().any(|(id, ty)| own(*id, ty)) {
                    self.ranks[*r].received.insert(name.clone());
                }
            }
            self.ranks[*r].handed |= best.is_none_or(|b| b.0 != Has::Loaded);
        }
    }

    /// Each of these ranks got the cells that it loads in the system, and perhaps more.
    pub(super) fn handed_input(&mut self, how: &'static str, ranks: &[usize], all: bool, p: &Piece, dtype: &str) {
        let program = self.program;
        let mut handed: Vec<Handed> = vec![];
        for r in ranks {
            let Some((name, ty)) = program.own_of(p, *r) else { continue };
            let own = program.machine.local_shape(ty).ok().map(|n| n.iter().product::<usize>());
            let bytes = own.zip(width(dtype)).map(|(own, width)| [p.shape().iter().product::<usize>() * width, own * width]);
            handed.push(Handed { how, has: Has::Divided, all, name: name.clone(), bytes });
            self.ranks[*r].received.insert(name.clone());
            self.got_whole(*r, name, p.of);
        }
        self.handed.extend(handed);
    }

    /// One line for each kind, since a model has as many inputs as weights.
    pub(super) fn broadcasts(&self) -> Vec<String> {
        // of the bytes and the ranks of an input the largest numbers count
        let mut kinds: BTreeMap<_, Vec<(&str, Bytes)>> = BTreeMap::new();
        for x in &self.handed {
            let names = kinds.entry((x.how, x.has, x.all)).or_default();
            match names.iter_mut().find(|(name, _)| *name == x.name) {
                Some((_, bytes)) => *bytes = bytes.zip(x.bytes).map(|(a, b)| if b[0] > a[0] { b } else { a }),
                None => names.push((&x.name, x.bytes)),
            }
        }
        kinds.into_iter().map(|((how, has, all), names)| {
            let more = if names.len() > NAMED { format!(" and {} more", names.len() - NAMED) } else { String::new() };
            let named = names.iter().take(NAMED).map(|x| x.0).collect::<Vec<_>>().join(", ");
            let who = if all { "every device" } else { "every device that takes part" };
            let bytes = names.iter().try_fold([0; 2], |n, x| Some([n[0] + x.1?[0], n[1] + x.1?[1]]));
            let bytes = bytes.filter(|[gets, own]| gets != own);
            let read = bytes.map_or(String::new(), |[reads, own]| format!(". A rank reads {reads} bytes, and in the plan it loads {own}"));
            let bytes = bytes.map_or(String::new(), |[gets, own]| format!(". A rank gets {gets} bytes, and in the plan it loads {own}"));
            match has {
                Has::Loaded => format!("{how} of {named}{more}, which {who} loads in the plan"),
                Has::Somewhere => format!("{how} of {named}{more}, which {who} has in the plan"),
                Has::Read if all => format!("every device reads all of {named}{more}, and only its piece in the plan{read}"),
                Has::Read => format!("some devices read all of {named}{more}, and only their pieces in the plan{read}"),
                Has::Divided => format!("{how} of {named}{more}, of which {who} loads its piece in the plan{bytes}"),
            }
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, h:2} f32 ^
  chip:ld2: load w ← ext → w : {tok:4/chip, h:2} f32
  chip:e1: mul x[tok/chip, h], w[tok/chip, h] → y.s : {tok:4/chip, h:2} f32  after(chip:ld1, chip:ld2)
  nvswitch:ag1: all_gather y.s group=chip axis=tok order=[0 1] → y : {tok:4, h:2} f32 ^  after(chip:e1)
  return y
";

    /// Rank 0 has x and rank 1 has zeros. `more` stands before the wait.
    fn run(calls: [&str; 2], shapes: [&str; 2], more: &str) -> String {
        let log = |k: usize| {
            let x = if k == 0 { format!("input x %0:{}&0 at [0,0]", shapes[0]) } else { format!("aten::zeros(size={}, dtype=none) -> %0:{}&0 @ f.py:1", shapes[1].trim_start_matches(char::is_alphanumeric).replace(',', ", "), shapes[1]) };
            let (whole, view) = if shapes[k].ends_with("[4,2]") { ("%0", "") } else { ("%5", "aten::view(self=%0, size=[4, 2]) -> %5:float32[4,2]&0 @ f.py:3\n") };
            let own = format!("{view}aten::slice(self={whole}, dim=0, start={}, end={}, step=1) -> %2:float32[2,2]&0 @ f.py:3", 2 * k, 2 * k + 2);
            let text = format!("moonlet recording 1\nrank {k} of 2\n{x}\ninput w %1:float32[2,2]&1 at [{},0]
begin 0 {} group 0 [0,1] @ f.py:2\n{more}waited 0\n{own}
aten::mul(self=%2, other=%1) -> %3:float32[2,2]&2 @ f.py:4
begin 1 c10d::_allgather_base_(output_tensor=%4:float32[4,2]&3, input_tensor=%3) group 0 [0,1] @ f.py:5\nwaited 1\nresult %4\nfinished\n", 2 * k, calls[k]);
            (k.to_string(), text)
        };
        told(SYSTEM, &[log(0), log(1)])
    }

    const RIGHT: &str = "c10d::broadcast_(tensors=[%0], root_rank=0, root_tensor=0, config=none)";
    const SHAPE: &str = "float32[4,2]";

    #[test_case([RIGHT; 2] => "matches"; "right")]
    #[test_case(["c10d::broadcast_(tensors=[%0], root_rank=1, root_tensor=0, config=none)"; 2] => "different"; "from the other rank")]
    #[test_case([RIGHT, "c10d::broadcast_(tensors=[%0], root_rank=1, root_tensor=0, config=none)"] => "unclear"; "each from another rank")]
    #[test_case(["c10d::broadcast_(tensors=[%0], root_rank=2, root_tensor=0, config=none)"; 2] => "unclear"; "a rank that is not there")]
    #[test_case(["c10d::broadcast_(tensors=[%0], root_rank=0, root_tensor=1, config=none)"; 2] => "unclear"; "another tensor of a list")]
    #[test_case(["c10d::broadcast_(tensors=[%0], root_rank=0, root_tensor=0, config=?Options)"; 2] => "unclear"; "an option that is not known")]
    fn who_has_it(calls: [&str; 2]) -> String {
        let said = run(calls, [SHAPE; 2], "");
        if said == "matchesbroadcast of x, which every device loads in the plan" { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    #[test_case([SHAPE, "float32[2,4]"], "" => "unclear"; "another shape on one rank")]
    #[test_case([SHAPE, "float64[4,2]"], "" => "unclear"; "another type on one rank")]
    #[test_case([SHAPE; 2], "aten::zero_(self=!%0) -> %0 @ g.py:1\n" => "different"; "written before the wait")]
    fn what_does_not_fit(shapes: [&str; 2], more: &str) -> String {
        run([RIGHT; 2], shapes, more).split(':').next().unwrap().to_string()
    }

    const SUM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, hidden:4/chip} f32
  chip:ld2: load w ← ext → w : {hidden:4/chip, out:3} f32
  chip:m1: matmul x[tok, hidden/chip], w[hidden/chip, out] contract=hidden → y.p : {tok:4, out:3} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, out:3} f32 ^  after(chip:m1)
  return y
";

    /// Rank 0 hands out a copy of a tensor, and nothing reads what the others get.
    #[test_case("%1:float32[2,3]", true => false; "a piece that the other rank does not have")]
    #[test_case("%2:float32[4,3]", true => false; "a part of a sum")]
    #[test_case("%4:float32[4,3]", true => true; "the sum")]
    #[test_case("%4:float32[4,3]", false => false; "the sum, and an input without a name")]
    #[test_case("%1:float32[2,3]", false => false; "another piece of an input without a name")]
    fn what_all_have(tensor: &str, named: bool) -> bool {
        let (id, shape) = tensor.split_once(':').unwrap();
        let log = |k: usize| {
            let w = if named || k == 0 { format!("input w %1:float32[2,3]&1 at [{},0]", 2 * k) } else { "aten::zeros(size=[2, 3], dtype=none) -> %1:float32[2,3]&1 @ f.py:1".into() };
            let text = format!("moonlet recording 1\nrank {k} of 2\ninput x %0:float32[4,2]&0 at [0,{}]\n{w}
aten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1
aten::clone(self=%2, memory_format=none) -> %4:float32[4,3]&4 @ f.py:2
begin 0 c10d::allreduce_(tensors=[%4], config=none) group 0 [0,1] reduce sum @ f.py:2\nwaited 0
aten::clone(self={id}, memory_format=none) -> %5:{shape}&5 @ f.py:3
begin 1 c10d::broadcast_(tensors=[%5], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:3\nwaited 1\nresult %4\nfinished\n", 2 * k);
            (k.to_string(), text)
        };
        told(SUM, &[log(0), log(1)]).starts_with("matches")
    }

    /// An input that a rank does not name has to come whole.
    #[test_case("[4,2]", 0 => true; "all of it")]
    #[test_case("[2,2]", 2 => false; "only its rows")]
    fn an_input_from_another_rank(shape: &str, start: usize) -> bool {
        let log = |k: usize| {
            let x = if k == 0 { "input x %0:float32[4,2]&0 at [0,0]\n".into() } else { String::new() };
            let given = match (k, start) {
                (0, 0) => "aten::clone(self=%0, memory_format=none) -> %5:float32[4,2]&5 @ f.py:1".into(),
                (0, _) => "aten::slice(self=%0, dim=0, start=2, end=4, step=1) -> %6:float32[2,2]&0 @ f.py:1\naten::clone(self=%6, memory_format=none) -> %5:float32[2,2]&5 @ f.py:1".into(),
                _ => format!("aten::zeros(size={}, dtype=none) -> %5:float32{shape}&5 @ f.py:1", shape.replace(',', ", ")),
            };
            let own = match (k, start) {
                (0, _) => "aten::slice(self=%0, dim=0, start=0, end=2, step=1) -> %2:float32[2,2]&0 @ f.py:3",
                (_, 0) => "aten::slice(self=%5, dim=0, start=2, end=4, step=1) -> %2:float32[2,2]&5 @ f.py:3",
                _ => "aten::view(self=%5, size=[2, 2]) -> %2:float32[2,2]&5 @ f.py:3",
            };
            let text = format!("moonlet recording 1\nrank {k} of 2\n{x}input w %1:float32[2,2]&1 at [{},0]\n{given}
begin 0 {RIGHT_COPY} group 0 [0,1] @ f.py:2\nwaited 0\n{own}
aten::mul(self=%2, other=%1) -> %3:float32[2,2]&2 @ f.py:4
begin 1 c10d::_allgather_base_(output_tensor=%4:float32[4,2]&3, input_tensor=%3) group 0 [0,1] @ f.py:5\nwaited 1\nresult %4\nfinished\n", 2 * k);
            (k.to_string(), text)
        };
        told(SYSTEM, &[log(0), log(1)]).starts_with("matches")
    }

    /// Rank 0 reads all of `w`, of which each rank loads two rows in the system. The end of the note says how many bytes that are.
    #[test_case("%1", ["0, start=0, end=2", "0, start=2, end=4"], "" => "matches, 32 and 16 bytes"; "each its rows")]
    #[test_case("%1", ["0, start=2, end=4", "0, start=0, end=2"], "" => "different"; "the rows of the other")]
    #[test_case("%1", ["0, start=0, end=2", "0, start=0, end=2"], "" => "different"; "one rank the wrong rows")]
    #[test_case("%5", ["0, start=0, end=2", "0, start=2, end=4"], "" => "different"; "a buffer from before")]
    #[test_case("%1", ["0, start=0, end=2", "0, start=2, end=4"], "aten::mul_(self=!%1, other=2.0) -> %1 @ g.py:1\n" => "different"; "another value")]
    fn a_whole_input(cut: &str, own: [&str; 2], before: &str) -> String {
        let log = |k: usize| {
            let w = if k == 0 { format!("input w %1:float32[4,2]&1 at [0,0]\n{before}") } else { "aten::zeros(size=[4, 2], dtype=none) -> %1:float32[4,2]&1 @ f.py:1\n".into() };
            // rank 0 has the right cells in both
            let cut = if k == 0 { "%1" } else { cut };
            let text = format!("moonlet recording 1\nrank {k} of 2\ninput x %0:float32[4,2]&0 at [0,0]\n{w}aten::clone(self=%1, memory_format=none) -> %5:float32[4,2]&5 @ f.py:1
begin 0 c10d::broadcast_(tensors=[%1], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:2\nwaited 0
aten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %2:float32[2,2]&0 @ f.py:3
aten::slice(self={cut}, dim={}, step=1) -> %6:float32[2,2]&{} @ f.py:3
aten::mul(self=%2, other=%6) -> %3:float32[2,2]&2 @ f.py:4
begin 1 c10d::_allgather_base_(output_tensor=%4:float32[4,2]&3, input_tensor=%3) group 0 [0,1] @ f.py:5\nwaited 1\nresult %4\nfinished\n", 2 * k, 2 * k + 2, own[k], &cut[1..]);
            (k.to_string(), text)
        };
        let said = told(SYSTEM, &[log(0), log(1)]);
        if said == "matchesbroadcast of w, of which every device loads its piece in the plan. A rank gets 32 bytes, and in the plan it loads 16" {
            "matches, 32 and 16 bytes".into()
        } else {
            said.split(':').next().unwrap().into()
        }
    }

    /// A square input, so that a cut along the other axis gives as many cells.
    #[test_case(0 => "matches"; "along the axis that the system divides")]
    #[test_case(1 => "different"; "along the other one")]
    fn a_cut_along(dim: usize) -> String {
        let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32
  chip:e1: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld1)
  return y
";
        let log = |k: usize| {
            let w = if k == 0 { "input w %1:float32[4,4]&1 at [0,0]" } else { "aten::zeros(size=[4, 4], dtype=none) -> %1:float32[4,4]&1 @ f.py:1" };
            let cut = if dim == 0 { "float32[2,4]&1" } else { "float32[4,2]&1" };
            let text = format!("moonlet recording 1\nrank {k} of 2\n{w}
begin 0 c10d::broadcast_(tensors=[%1], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:2\nwaited 0
aten::slice(self=%1, dim={dim}, start={}, end={}, step=1) -> %2:{cut} @ f.py:3
aten::reshape(self=%2, shape=[2, 4]) -> %3:float32[2,4]&3 @ f.py:3
aten::mul(self=%3, other=0.5) -> %4:float32[2,4]&4 @ f.py:4\nresult %4\nfinished\n", 2 * k, 2 * k + 2);
            (k.to_string(), text)
        };
        let said = told(system, &[log(0), log(1)]);
        if said.starts_with("matches") { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    const RIGHT_COPY: &str = "c10d::broadcast_(tensors=[%5], root_rank=0, root_tensor=0, config=none)";
}
