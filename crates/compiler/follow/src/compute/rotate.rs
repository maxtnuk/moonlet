//! `rotate_half`, which PyTorch has no operation for.
//!
//! The system has `rotate_half x axis=hd`: of the halves a and b of `hd` it makes (−b, a). A program cuts x, and puts the halves together again:
//!
//! ```text
//! a, b = x.chunk(2, -1);          y = torch.cat([-b, a], -1)
//! a, b = x[..., 0::2], x[..., 1::2];  y = torch.stack([-b, a], -1)    the halves of an axis of 2, after unflatten hd→j,r:2
//! ```
//!
//! The axis that is turned can be a part of what is cut: `rotate_half x axis=r` after `unflatten hd→r:2,j`, where the halves of `hd` are those of r.
//!
//! With y = `rotate_half x`, (b, −a) is y · −1. A program can also do without it: b is the first half of y · −1, and a the second half of y, so
//!
//! ```text
//! torch.cat([a * cos - b * sin, b * cos + a * sin], -1)      x ⊙ cos + y ⊙ sin
//! ```

use moonlet_same::{Expr, Id};
use crate::cells::number::{Compared, elem};
use crate::compute::{Computer, Lost};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged};
use crate::system::chains::Linear;

impl Computer<'_> {
    /// Whether the system rotates this value, or this value with other numbers.
    pub(crate) fn rotates(&self, of: Id) -> bool {
        self.program.whole.all().iter().any(|e| e.op == "rotate_half" && self.program.chains.alike(e.reads[0], of))
    }

    /// What the two parts are together, if they are halves of a value that the system rotates: values of the system, each with a factor. With
    /// `new`, the dimension `dim` is a new one.
    pub(crate) fn halves_joined(&self, parts: &[&Tensor], dim: usize, new: bool, out: &Tensor) -> Option<Result<Vec<(Piece, Linear)>, Lost>> {
        let [first, second] = parts else { return None };
        let (first, second) = (self.chain(first)?, self.chain(second)?);
        let (chains, elem) = (&self.program.chains, elem(&out.dtype));
        let (mut found, mut halves) = (vec![], None);
        for (b, minus) in &first {
            for (a, plus) in &second {
                let Some(half) = a.other_half(b) else { continue };
                if !self.rotates(a.of) {
                    continue;
                }
                halves = Some(a);
                let turned = b.fixed[&half] == 1 && minus.compared(elem, &plus.scaled(-1.0)) == Compared::Same && plus.is_factor();
                let mut dims = a.dims.clone();
                if new {
                    dims.insert(dim, vec![]);
                }
                dims[dim] = merged([half.clone()].into_iter().chain(dims[dim].drain(..)).collect::<Vec<_>>());
                let whole = Digit::new(&half.axis, 1, 2 * half.inner);
                if !turned || !self.program.axes(a.of).contains(&(half.axis.as_str(), whole.count)) {
                    continue;
                }
                let mut fixed = a.fixed.clone();
                fixed.remove(&half);
                for (x, own) in chains.with(a.of).filter(|(_, l): &(Id, Linear)| l.is_factor()) {
                    let left = if own.compared(elem, plus) == Compared::Same { Linear::X } else { plus.over(own) };
                    let e = Expr { op: "rotate_half".into(), attrs: vec![format!("axis={}", half.axis)], reads: vec![x], result: 0, elem: elem.into() };
                    found.extend(self.program.whole.find(e).map(|of| (Piece { of, dims: dims.clone(), fixed: fixed.clone(), sums: a.sums.clone() }, left)));
                }
            }
        }
        let halves = halves?;
        Some(if found.is_empty() { Err(self.lost(false, format!("halves of {}, joined in another way than rotate_half does", self.program.name(halves)))) } else { Ok(found) })
    }

    /// The halves of rotated values that `p` is, a half of a value, each with its factor: b of x = (a, b) is the first half of `rotate_half x` · −1.
    pub(crate) fn half_rotated(&self, p: &Piece) -> Vec<(Piece, Linear)> {
        let all = self.program.whole.all().iter().enumerate().filter(|(_, e)| e.op == "rotate_half" && e.reads == [p.of]);
        all.filter_map(|(of, e)| {
            let axis = e.attrs.first()?.strip_prefix("axis=")?;
            let (half, k) = p.fixed.iter().find(|(d, _)| d.axis == axis && d.count == 2 && self.program.halves.get(axis) == Some(*d))?;
            let mut fixed = p.fixed.clone();
            fixed.insert(half.clone(), 1 - k);
            Some((Piece { of, fixed, ..p.clone() }, if *k == 1 { Linear::X.scaled(-1.0) } else { Linear::X }))
        }).collect()
    }
}

impl Piece {
    /// The digit that says which half each of them is, if that is all in which they differ.
    fn other_half(&self, b: &Piece) -> Option<Digit> {
        if self.of != b.of || self.dims != b.dims || self.sums != b.sums || !self.fixed.keys().eq(b.fixed.keys()) {
            return None;
        }
        let mut different = self.fixed.iter().filter(|(d, k)| b.fixed[*d] != **k).map(|(d, _)| d);
        let half = different.next().filter(|d| d.count == 2)?;
        different.next().is_none().then(|| half.clone())
    }
}

#[cfg(test)]
mod tests {
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, hd:4} f32 ^
  chip:e1: LINE → y : {t:3, hd:4} f32 ^  after(chip:ld1)
  return y
";

    const CHUNK: &str = "aten::split(self=%0, split_size=2, dim=-1) -> [%1:float32[3,2]&0, %2:float32[3,2]&0] @ f.py:1\n";

    const EVERY: &str = "aten::slice(self=%0, dim=1, start=0, end=9223372036854775807, step=2) -> %1:float32[3,2]&0 @ f.py:1\naten::slice(self=%0, dim=1, start=1, end=9223372036854775807, step=2) -> %2:float32[3,2]&0 @ f.py:1\n";

    const TURN: &str = "aten::neg(self=%2) -> %3:float32[3,2]&3 @ f.py:2\n";

    const CAT: &str = "aten::cat(tensors=[%3, %1], dim=-1) -> %4:float32[3,4]&4 @ f.py:2\n";

    const STACK: &str = "aten::stack(tensors=[%3, %1], dim=-1) -> %5:float32[3,2,2]&4 @ f.py:2\naten::view(self=%5, size=[3, 4]) -> %4:float32[3,4]&4 @ f.py:2\n";

    #[test_case(&[CHUNK, TURN, CAT] => "matches"; "halves")]
    #[test_case(&[CHUNK, TURN, &CAT.replace("%3, %1", "%1, %3")] => "different"; "the other order")]
    #[test_case(&[CHUNK, &TURN.replace("%2", "%1"), &CAT.replace("%1", "%2")] => "different"; "the other sign")]
    #[test_case(&[CHUNK, &CAT.replace("%3", "%2")] => "different"; "no sign")]
    #[test_case(&[EVERY, TURN, CAT] => "different"; "neighbours that are put into halves")]
    #[test_case(&[CHUNK, TURN, STACK] => "different"; "halves that are put next to each other")]
    #[test_case(&[EVERY, TURN, STACK] => "different"; "neighbours, and the system has halves")]
    #[test_case(&[CHUNK, "aten::add(self=%1, other=1, alpha=1) -> %5:float32[3,2]&5 @ f.py:1\naten::rsub(self=%2, other=-1, alpha=1) -> %6:float32[3,2]&6 @ f.py:1\naten::cat(tensors=[%6, %5], dim=-1) -> %4:float32[3,4]&4 @ f.py:2\n"] => "different"; "halves with a number added")]
    #[test_case(&["aten::silu(self=%0) -> %4:float32[3,4]&4 @ f.py:1\n"] => "different"; "something else")]
    fn halves(run: &[&str]) -> &'static str {
        said("rotate_half x[t, hd] axis=hd", &run.concat())
    }

    /// The system has the same for neighbours.
    #[test_case(&[EVERY, TURN, STACK] => "matches"; "neighbours")]
    #[test_case(&[CHUNK, TURN, CAT] => "different"; "halves")]
    #[test_case(&[EVERY, TURN, &STACK.replace("%3, %1", "%1, %3")] => "different"; "the other order")]
    fn neighbours(run: &[&str]) -> &'static str {
        let lines = "unflatten x[t, hd] hd→j:2,r:2 → a : {t:3, j:2, r:2} f32 ^  after(chip:ld1)\n  chip:e2: rotate_half a[t, j, r] axis=r → b : {t:3, j:2, r:2} f32 ^  after(chip:e1)\n  chip:e3: flatten b[t, j, r] j,r→hd";
        let system = SYSTEM.replace("LINE", lines).replace("{t:3, hd:4} f32 ^  after(chip:ld1)\n  return", "{t:3, hd:4} f32 ^  after(chip:e2)\n  return");
        answer(&system, &run.concat())
    }

    /// The system cuts `hd` into r and j first, and turns r.
    #[test_case(&[CHUNK, TURN, CAT] => "matches"; "halves of an axis that is cut")]
    #[test_case(&[CHUNK, TURN, &CAT.replace("%3, %1", "%1, %3")] => "different"; "the other order of an axis that is cut")]
    #[test_case(&[CHUNK, &CAT.replace("%3", "%2")] => "different"; "no sign for an axis that is cut")]
    #[test_case(&[CHUNK, &TURN.replace("%2", "%1"), &CAT.replace("%1", "%2")] => "different"; "the other sign for an axis that is cut")]
    #[test_case(&[EVERY, TURN, CAT] => "different"; "neighbours that are put into halves of an axis that is cut")]
    #[test_case(&[EVERY, TURN, STACK] => "different"; "neighbours of an axis that is cut into halves")]
    fn halves_of_a_cut_axis(run: &[&str]) -> &'static str {
        let lines = "unflatten x[t, hd] hd→r:2,j:2 → a : {t:3, r:2, j:2} f32 ^  after(chip:ld1)\n  chip:e2: rotate_half a[t, r, j] axis=r → b : {t:3, r:2, j:2} f32 ^  after(chip:e1)\n  chip:e3: flatten b[t, r, j] r,j→hd";
        let system = SYSTEM.replace("LINE", lines).replace("{t:3, hd:4} f32 ^  after(chip:ld1)\n  return", "{t:3, hd:4} f32 ^  after(chip:e2)\n  return");
        answer(&system, &run.concat())
    }

    /// The system joins 0, 1 and 0, 1 to the angles of `hd`.
    #[test_case("repeat(self=%2, repeats=[2])" => "matches"; "the same angles for both halves")]
    #[test_case("arange(start=0, end=4, step=1, dtype=none)" => "different"; "other angles for the second half")]
    fn joined_angles(both: &str) -> &'static str {
        let lines = "position axis=j → p : {j:2} i32 ^\n  chip:e2: convert p[j] → f : {j:2} f32 ^  after(chip:e1)\n  chip:e3: join f[j], f[j] j,j→hd → a : {hd:4} f32 ^  after(chip:e2)
  chip:e4: cos a[hd] → c : {hd:4} f32 ^  after(chip:e3)\n  chip:e5: mul x[t, hd], c[hd]";
        let system = SYSTEM.replace("LINE", lines).replace("after(chip:ld1)\n  return", "after(chip:ld1, chip:e4)\n  return");
        let run = format!("aten::arange(end=2, dtype=none) -> %1:int64[2]&1 @ f.py:1\naten::_to_copy(self=%1, dtype=?dtype) -> %2:float32[2]&2 @ f.py:1\n\
aten::{both} -> %3:float32[4]&3 @ f.py:1\naten::cos(self=%3) -> %5:float32[4]&5 @ f.py:1\naten::mul(self=%0, other=%5) -> %4:float32[3,4]&4 @ f.py:2\n");
        answer(&system, &run)
    }

    /// The same with neighbours in place of halves, which is another rotation.
    #[test]
    fn a_rotation_of_neighbours_is_not_one_of_halves() {
        let lines = "rotate_half x[t, hd] axis=hd → r : {t:3, hd:4} f32 ^  after(chip:ld1)\n  chip:e2: silu r[t, hd]";
        let system = SYSTEM.replace("LINE", lines).replace("after(chip:ld1)\n  return", "after(chip:e1)\n  return");
        let run = "aten::silu(self=%3) -> %5:float32[3,2]&5 @ f.py:2\naten::silu(self=%1) -> %6:float32[3,2]&6 @ f.py:2\naten::stack(tensors=[%5, %6], dim=-1) -> %7:float32[3,2,2]&7 @ f.py:2\naten::view(self=%7, size=[3, 4]) -> %4:float32[3,4]&7 @ f.py:2\n";
        assert_ne!(answer(&system, &[EVERY, TURN, run].concat()), "matches");
        // each of them doubled in another way, so that only the factor says that they belong together
        let run = "aten::mul(self=%2, other=%2) -> %5:float32[3,2]&5 @ f.py:2\naten::mul(self=%1, other=%1) -> %6:float32[3,2]&6 @ f.py:2\naten::stack(tensors=[%5, %6], dim=-1) -> %7:float32[3,2,2]&7 @ f.py:2\naten::view(self=%7, size=[3, 4]) -> %4:float32[3,4]&7 @ f.py:2\n";
        let squares = SYSTEM.replace("LINE", "rotate_half x[t, hd] axis=hd → r : {t:3, hd:4} f32 ^  after(chip:ld1)\n  chip:e2: mul r[t, hd], r[t, hd]").replace("after(chip:ld1)\n  return", "after(chip:e1)\n  return");
        assert_eq!(answer(&squares, &[EVERY, run].concat()), "different");
        assert_eq!(answer(&squares, &[CHUNK, &run[..run.find("aten::stack").unwrap()], "aten::cat(tensors=[%5, %6], dim=-1) -> %4:float32[3,4]&7 @ f.py:2\n"].concat()), "matches");
    }

    /// `x + rotate_half(x)`, written with (b, −a).
    #[test_case("sub", "-1", "1" => "matches"; "taken away")]
    #[test_case("add", "-1", "1" => "different"; "added")]
    #[test_case("sub", "-2", "2" => "different"; "twice as much")]
    #[test_case("sub", "-1", "2" => "different"; "with another factor for each half")]
    fn the_other_sign(op: &str, a: &str, b: &str) -> &'static str {
        let system = SYSTEM.replace("LINE", "rotate_half x[t, hd] axis=hd → r : {t:3, hd:4} f32 ^  after(chip:ld1)\n  chip:e2: add x[t, hd], r[t, hd]").replace("after(chip:ld1)\n  return", "after(chip:ld1, chip:e1)\n  return");
        let run = format!("aten::mul(self=%1, other={a}) -> %3:float32[3,2]&3 @ f.py:2\naten::mul(self=%2, other={b}) -> %5:float32[3,2]&5 @ f.py:2
aten::cat(tensors=[%5, %3], dim=-1) -> %6:float32[3,4]&6 @ f.py:2\naten::{op}(self=%0, other=%6, alpha=1) -> %4:float32[3,4]&4 @ f.py:3\n");
        answer(&system, &[CHUNK, &run].concat())
    }

    fn said(line: &str, run: &str) -> &'static str {
        answer(&SYSTEM.replace("LINE", line), run)
    }

    fn answer(system: &str, run: &str) -> &'static str {
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,4]&0\n{run}result %4 @ f.py:3\nfinished\n");
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    /// `x + rotate_half(x) ⊙ silu(x)`, computed for each half.
    #[test_case(CHUNK => "matches"; "halves")]
    #[test_case(EVERY => "different"; "neighbours")]
    #[test_case(&CHUNK.replace("%1:", "%0:").replace("%2:", "%1:").replace("%0:", "%2:").replace("self=%2", "self=%0") => "different"; "the halves exchanged")]
    fn a_rotation_by_halves(cut: &str) -> &'static str {
        let lines = "rotate_half x[t, hd] axis=hd → r : {t:3, hd:4} f32 ^  after(chip:ld1)\n  chip:e2: silu x[t, hd] → s : {t:3, hd:4} f32 ^  after(chip:ld1)
  chip:e3: mul r[t, hd], s[t, hd] → p : {t:3, hd:4} f32 ^  after(chip:e1, chip:e2)\n  chip:e4: add x[t, hd], p[t, hd]";
        let system = SYSTEM.replace("LINE", lines).replace("after(chip:ld1)\n  return", "after(chip:ld1, chip:e3)\n  return");
        let run = "aten::silu(self=%0) -> %5:float32[3,4]&5 @ f.py:1\naten::split(self=%5, split_size=2, dim=-1) -> [%6:float32[3,2]&5, %7:float32[3,2]&5] @ f.py:1\n\
aten::mul(self=%2, other=%6) -> %8:float32[3,2]&8 @ f.py:2\naten::sub(self=%1, other=%8, alpha=1) -> %9:float32[3,2]&9 @ f.py:2\n\
aten::mul(self=%1, other=%7) -> %10:float32[3,2]&10 @ f.py:2\naten::add(self=%2, other=%10, alpha=1) -> %11:float32[3,2]&11 @ f.py:2\n\
aten::cat(tensors=[%9, %11], dim=-1) -> %4:float32[3,4]&12 @ f.py:3\n";
        answer(&system, &[cut, run].concat())
    }
}
