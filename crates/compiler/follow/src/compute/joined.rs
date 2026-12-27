//! Several values in one tensor, one after the other: one weight for the queries, the keys and the values.
//!
//! ```text
//! w = cat([wq, wk])        wq, then wk
//! y = x @ w.T + b          x @ wq.T + bq, then x @ wk.T + bk
//! q, k = y.split([6, 4])   what was joined, if it is cut where it was joined
//! ```

use crate::compute::uneven::{Rows, Span, Uneven, is_attention};
use crate::compute::{Computer, Lost, Made, Step};
use crate::log::{Arg, Tensor};
use std::rc::Rc;

#[derive(Debug, Clone)]
pub(crate) struct Joined {
    dim: usize,
    /// How many cells each has along `dim`.
    parts: Vec<(usize, Rc<Made>)>,
    /// What to say of a reader that needs all parts as one value.
    pub(crate) why: Lost,
}

impl Joined {
    fn lens(&self) -> Vec<usize> {
        self.parts.iter().map(|p| p.0).collect()
    }

    /// What stands in these cells, if a part begins with the first and one ends with the last of them.
    fn taken(&self, from: usize, n: usize) -> Option<Made> {
        let begins = |at: usize| (0..=self.parts.len()).find(|k| self.parts[..*k].iter().map(|p| p.0).sum::<usize>() == at);
        match &self.parts[begins(from)?..begins(from + n)?] {
            [] => None,
            [(_, one)] => Some((**one).clone()),
            all => Some(Made::Step(Step::Joined(Box::new(Joined { parts: all.to_vec(), ..self.clone() })))),
        }
    }
}

/// The dimension of the new shape in which the parts still stand one after the other, and how many cells each has there: 6 and 4 cells of 10 are
/// 3 and 2 of 5, if the rest is a dimension after it.
fn viewed(old: &[usize], dim: usize, lens: &[usize], new: &[usize]) -> Option<(usize, Vec<usize>)> {
    let before = |shape: &[usize], d: usize| shape[..d].iter().product::<usize>();
    (0..new.len()).filter(|d| before(new, *d) == before(old, dim)).find_map(|d| {
        let each = lens.iter().map(|n| (n * new[d]).is_multiple_of(old[dim]).then(|| n * new[d] / old[dim]).filter(|n| *n > 0));
        Some((d, each.collect::<Option<_>>()?))
    })
}

impl Computer<'_> {
    fn joined_of(&self, t: &Tensor) -> Option<Joined> {
        if let Some(Step::Joined(j)) = (self.step)(t) { Some(*j) } else { None }
    }

    /// What this makes of joined values. `None` if there are none, or nothing is known.
    pub(super) fn of_joined(&self, outs: &[&Tensor]) -> Option<Vec<Option<Made>>> {
        let op = self.op().strip_suffix('_').unwrap_or(self.op());
        self.taken_apart(op, outs).or_else(|| self.each_part(op, outs))
    }

    /// `why`: what is said of the whole result. `None` if nothing is known of any part.
    pub(super) fn put_together(&self, out: &Tensor, why: &Lost) -> Option<Made> {
        let Arg::List(all) = self.call.arg("tensors") else { return None };
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(out.shape.len().max(1) as i64) as usize;
        let mut parts = vec![];
        for t in all.iter().map(|a| a.tensor()) {
            let t = t.filter(|t| t.dtype == out.dtype)?;
            match (self.step)(t) {
                _ if t.shape.contains(&0) => {}
                Some(Step::Joined(j)) if j.dim == dim => parts.extend(j.parts),
                Some(step) => parts.push((t.shape[dim], Rc::new(Made::Step(step)))),
                None => parts.push((t.shape[dim], Rc::new(Made::Value(self.known(t))))),
            }
        }
        let known = parts.iter().any(|p| !matches!(&*p.1, Made::Value(Err(_))));
        known.then(|| Made::Step(Step::Joined(Box::new(Joined { dim, parts, why: why.clone() }))))
    }

    fn taken_apart(&self, op: &str, outs: &[&Tensor]) -> Option<Vec<Option<Made>>> {
        if !matches!(op, "slice" | "narrow" | "split" | "split_with_sizes" | "select" | "unbind") {
            return None;
        }
        let x = self.call.arg("self").tensor()?;
        let (all, ranges) = (self.joined_of(x)?, self.ranges(op, outs).ok()?);
        if ranges.dim != all.dim {
            return None;
        }
        Some(ranges.each.iter().map(|(from, n)| match all.taken(*from, *n)? {
            made if !matches!(op, "select" | "unbind") => Some(made),
            Made::Value(Ok(one)) => Some(Made::Value(Ok(one.iter().filter_map(|p| p.taken(all.dim, 0, 1, false)).collect::<Vec<_>>()))).filter(|m| !matches!(m, Made::Value(Ok(all)) if all.is_empty())),
            _ => None,
        }).collect())
    }

    /// The result of the operation for each part, if no cell of the result needs cells of two parts.
    fn each_part(&self, op: &str, outs: &[&Tensor]) -> Option<Vec<Option<Made>>> {
        let tensors: Vec<&Rc<Tensor>> = self.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).collect();
        let joined: Vec<(&Rc<Tensor>, Joined)> = tensors.iter().filter_map(|t| Some((*t, self.joined_of(t)?))).collect();
        let (x, first) = joined.first()?;
        let lens = first.lens();
        // the mask of an attention counts its queries from the first one
        if is_attention(op) || joined.iter().any(|(_, j)| j.lens() != lens) {
            return None;
        }
        let rows = |j: &Joined, len: usize, whole| Uneven { whole, dim: j.dim, span: Span::new(0, len, len, true), why: j.why.clone() };
        let all: Vec<Rows> = joined.iter().map(|(t, j)| (*t, rows(j, lens.iter().sum(), Ok(vec![])))).collect();
        let (at, new) = match op {
            "view" | "_unsafe_view" | "reshape" | "_reshape_alias" | "flatten" => viewed(&x.shape, first.dim, &lens, &outs[0].shape)?,
            _ => (self.rows_of_the_result(op, &tensors, &all, outs[0])?, lens.clone()),
        };
        if outs.iter().any(|o| o.shape.get(at) != Some(&new.iter().sum())) {
            return None;
        }
        let each: Vec<Vec<Made>> = (0..lens.len()).map(|k| {
            let own = |t: &Tensor| joined.iter().find(|(o, _)| o.id == t.id).map(|(_, j)| (j, &*j.parts[k].1));
            if let Some(lost) = joined.iter().find_map(|(_, j)| if let Made::Value(Err(e)) = &*j.parts[k].1 { Some(e) } else { None }) {
                return outs.iter().map(|_| Made::Value(Err(lost.clone()))).collect();
            }
            let part = |t: &Tensor| own(t).map(|(j, made)| rows(j, lens[k], match made {
                Made::Value(all) => Ok(all.clone().unwrap_or_default()),
                Made::Step(s) => Err(Box::new(s.clone())),
            }));
            let outs: Vec<Tensor> = outs.iter().map(|o| {
                let mut o = (*o).clone();
                o.shape[at] = new[k];
                o
            }).collect();
            self.of_the_whole(&outs.iter().collect::<Vec<_>>(), None, &part)
        }).collect();
        let mut each: Vec<_> = each.into_iter().map(|made| made.into_iter()).collect();
        Some(outs.iter().map(|_| {
            let parts: Vec<(usize, Rc<Made>)> = each.iter_mut().zip(&new).map(|(made, n)| Some((*n, Rc::new(made.next()?)))).collect::<Option<_>>()?;
            Some(Made::Step(Step::Joined(Box::new(Joined { dim: at, parts, why: first.why.clone() }))))
        }).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::viewed;
    use crate::compute::tests::said;
    use test_case::test_case;

    /// Five cells of an axis are `a` and `b`, with 2 and 3 cells for each of 4 tokens.
    const SYSTEM: &str = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {t:4, h:6} f32 ^\n  chip:ld2: load v ← ext → v : {h:6, i:2} f32 ^\n  chip:ld3: load w ← ext → w : {h:6, j:3} f32 ^
  chip:ld4: load b ← ext → b : {i:2} f32 ^\n  chip:ld5: load c ← ext → c : {j:3} f32 ^
  chip:m1: matmul x[t, h], v[h, i] contract=h → p : {t:4, i:2} f32 ^  after(chip:ld1, chip:ld2)\n  chip:m2: matmul x[t, h], w[h, j] contract=h → q : {t:4, j:3} f32 ^  after(chip:ld1, chip:ld3)
  chip:a1: add p[t, i], b[i] → r : {t:4, i:2} f32 ^  after(chip:m1, chip:ld4)\n  chip:a2: add q[t, j], c[j] → s : {t:4, j:3} f32 ^  after(chip:m2, chip:ld5)
  chip:e1: silu r[t, i] → y : {t:4, i:2} f32 ^  after(chip:a1)\n  chip:e2: silu s[t, j] → z : {t:4, j:3} f32 ^  after(chip:a2)\n  return y, z\n";
    const INPUTS: &str = "input x %0:float32[4,6]&0 at [0,0]\ninput v %1:float32[6,2]&1 at [0,0]\ninput w %2:float32[6,3]&2 at [0,0]\ninput b %3:float32[2]&3 at [0]\ninput c %4:float32[3]&4 at [0]\n";
    const JOIN: [&str; 2] = ["cat(tensors=[%1, %2], dim=1) -> %5:float32[6,5]&5", "cat(tensors=[%3, %4], dim=0) -> %6:float32[5]&6"];
    const TIMES: &str = "addmm(self=%6, mat1=%0, mat2=%5, beta=1, alpha=1) -> %7:float32[4,5]&7";
    const SPLIT: &str = "split_with_sizes(self=%7, split_sizes=[2, 3], dim=1) -> [%8:float32[4,2]&7, %9:float32[4,3]&7]";
    const END: [&str; 2] = ["silu(self=%8) -> %10:float32[4,2]&10", "silu(self=%9) -> %11:float32[4,3]&11"];

    #[test_case(&[JOIN[0], JOIN[1], TIMES, SPLIT, END[0], END[1]] => "matches"; "a weight and a bias")]
    #[test_case(&[JOIN[0], JOIN[1], "mm(self=%0, mat2=%5) -> %12:float32[4,5]&12", "add_(self=!%12, other=%6, alpha=1) -> %12", "split_with_sizes(self=%12, split_sizes=[2, 3], dim=1) -> [%8:float32[4,2]&12, %9:float32[4,3]&12]", END[0], END[1]] => "matches"; "the bias in place")]
    #[test_case(&["t(self=%1) -> %12:float32[2,6]&1", "t(self=%2) -> %13:float32[3,6]&2", "cat(tensors=[%12, %13], dim=0) -> %14:float32[5,6]&5", "t(self=%14) -> %5:float32[6,5]&5", JOIN[1], TIMES, SPLIT, END[0], END[1]] => "matches"; "a weight that is turned")]
    #[test_case(&[JOIN[0], JOIN[1], TIMES, "silu(self=%7) -> %12:float32[4,5]&12", "split_with_sizes(self=%12, split_sizes=[2, 3], dim=1) -> [%10:float32[4,2]&12, %11:float32[4,3]&12]"] => "matches"; "cut last")]
    #[test_case(&["addmm(self=%3, mat1=%0, mat2=%1, beta=1, alpha=1) -> %12:float32[4,2]&12", "addmm(self=%4, mat1=%0, mat2=%2, beta=1, alpha=1) -> %13:float32[4,3]&13", "cat(tensors=[%12, %13], dim=-1) -> %7:float32[4,5]&7", SPLIT, END[0], END[1]] => "matches"; "joined after the product")]
    #[test_case(&["cat(tensors=[%2, %1], dim=1) -> %5:float32[6,5]&5", "cat(tensors=[%4, %3], dim=0) -> %6:float32[5]&6", TIMES, "slice(self=%7, dim=1, start=3, end=5, step=1) -> %8:float32[4,2]&7", "slice(self=%7, dim=1, start=0, end=3, step=1) -> %9:float32[4,3]&7", END[0], END[1]] => "matches"; "the other way round in both places")]
    #[test_case(&["cat(tensors=[%2, %1], dim=1) -> %5:float32[6,5]&5", "cat(tensors=[%4, %3], dim=0) -> %6:float32[5]&6", TIMES, SPLIT, END[0], END[1]] => "different"; "cut as if it were the other way round")]
    #[test_case(&[JOIN[0], "cat(tensors=[%4, %3], dim=0) -> %6:float32[5]&6", TIMES, SPLIT, END[0], END[1]] => "different"; "the bias the other way round")]
    #[test_case(&[JOIN[0], JOIN[1], TIMES, "slice(self=%7, dim=1, start=1, end=3, step=1) -> %8:float32[4,2]&7", "slice(self=%7, dim=1, start=2, end=5, step=1) -> %9:float32[4,3]&7", END[0], END[1]] => "different"; "one cell too late")]
    #[test_case(&[JOIN[0], JOIN[1], TIMES, "flip(self=%7, dims=[1]) -> %12:float32[4,5]&12", "split_with_sizes(self=%12, split_sizes=[2, 3], dim=1) -> [%8:float32[4,2]&12, %9:float32[4,3]&12]", END[0], END[1]] => "different"; "turned round in between")]
    #[test_case(&[JOIN[0], JOIN[1], TIMES, "softmax(self=%7, dim=1, dtype=none) -> %12:float32[4,5]&12", "split_with_sizes(self=%12, split_sizes=[2, 3], dim=1) -> [%8:float32[4,2]&12, %9:float32[4,3]&12]", END[0], END[1]] => "different"; "a softmax over both")]
    #[test_case(&["cat(tensors=[%1, %2], dim=1) -> %12:float32[6,5]&12", "ones(size=[2, 5], dtype=none) -> %14:float32[2,5]&14", "cat(tensors=[%12, %14], dim=0) -> %13:float32[8,5]&13", "slice(self=%13, dim=0, start=0, end=6, step=1) -> %5:float32[6,5]&13", JOIN[1], TIMES, SPLIT, END[0], END[1]] => "matches"; "other rows below it")]
    #[test_case(&[JOIN[0], JOIN[1], TIMES, "slice(self=%7, dim=0, start=0, end=4, step=1) -> %12:float32[4,5]&7", "split_with_sizes(self=%12, split_sizes=[2, 3], dim=1) -> [%8:float32[4,2]&7, %9:float32[4,3]&7]", END[0], END[1]] => "matches"; "all tokens taken in between")]
    #[test_case(&["zeros(size=[6, 0], dtype=none) -> %12:float32[6,0]&12", "cat(tensors=[%1, %12, %2], dim=1) -> %5:float32[6,5]&5", JOIN[1], TIMES, SPLIT, END[0], END[1]] => "matches"; "nothing in between")]
    #[test_case(&[JOIN[0], "split_with_sizes(self=%4, split_sizes=[1, 2], dim=0) -> [%12:float32[1]&4, %13:float32[2]&4]", "cat(tensors=[%3, %12, %13], dim=0) -> %6:float32[5]&6", TIMES, SPLIT, END[0], END[1]] => "looks equal"; "the bias in three pieces")]
    #[test_case(&[JOIN[0], JOIN[1], "slice(self=%6, dim=0, start=0, end=1, step=1) -> %12:float32[1]&6", "addmm(self=%12, mat1=%0, mat2=%5, beta=1, alpha=1) -> %7:float32[4,5]&7", SPLIT, END[0], END[1]] => "different"; "one cell of the bias for all")]
    fn two_in_one(lines: &[&str]) -> String {
        answer(SYSTEM, INPUTS, lines, "result %10\nresult %11\n")
    }

    /// A run on one rank, with this system and these inputs.
    fn answer(system: &str, inputs: &str, lines: &[&str], results: &str) -> String {
        let lines: String = lines.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let said = said(system, &[("rank0.rec".into(), format!("moonlet recording 1\nrank 0 of 1\n{inputs}{lines}{results}finished\n"))]);
        said.split(':').next().unwrap().into()
    }

    /// Both have 3 cells for each token.
    #[test_case("[%8:float32[4,3]&7, %9:float32[4,3]&7]" => "matches"; "in their order")]
    #[test_case("[%9:float32[4,3]&7, %8:float32[4,3]&7]" => "unclear"; "the second one for the first")]
    fn one_entry_for_each(taken: &str) -> String {
        let last = format!("unbind(self=%12, dim=1) -> {taken}");
        let lines = [
            "cat(tensors=[%1, %2], dim=1) -> %5:float32[6,6]&5", "cat(tensors=[%3, %4], dim=0) -> %6:float32[6]&6", "addmm(self=%6, mat1=%0, mat2=%5, beta=1, alpha=1) -> %7:float32[4,6]&7",
            "view(self=%7, size=[4, 2, 3]) -> %12:float32[4,2,3]&7", &last, "silu(self=%8) -> %10:float32[4,3]&10", END[1],
        ];
        answer(&SYSTEM.replace("i:2", "i:3"), &INPUTS.replace("[6,2]", "[6,3]").replace("float32[2]", "float32[3]"), &lines, "result %10\nresult %11\n")
    }

    /// The mask counts the queries from the first one, so those of `b` are not the first ones if both are in one call.
    #[test_case(&["CALL(query=%0, REST) -> [%10:float32[2,4]&10, %11:float32[2]&11]", "CALL(query=%1, REST) -> [%12:float32[2,4]&12, %13:float32[2]&13]"] => "matches"; "one after the other")]
    #[test_case(&["cat(tensors=[%0, %1], dim=0) -> %5:float32[4,4]&5", "CALL(query=%5, REST) -> [%6:float32[4,4]&6, %7:float32[4]&7]", "split(self=%6, split_size=2, dim=0) -> [%10:float32[2,4]&6, %12:float32[2,4]&6]"] => "different"; "in one call")]
    fn two_groups_of_queries(lines: &[&str]) -> String {
        let of = |q: &str| format!("  chip:l{q}: load {q} ← ext → {q} : {{i:2, d:4}} f32 ^\n  chip:m{q}: matmul {q}[i, d], k[t, d] contract=d → s{q} : {{i:2, t:4}} f32 ^  after(chip:l{q}, chip:lk)
  chip:n{q}: scale s{q}[i, t] by=0.5 → r{q} : {{i:2, t:4}} f32 ^  after(chip:m{q})\n  chip:c{q}: causal_inf r{q}[i, t], pi[i], pt[t] → c{q} : {{i:2, t:4}} f32 ^  after(chip:n{q}, chip:pi, chip:pt)
  chip:e{q}: softmax c{q}[i, t] over=t → e{q} : {{i:2, t:4}} f32 ^  after(chip:c{q})\n  chip:y{q}: matmul e{q}[i, t], v[t, d] contract=t → y{q} : {{i:2, d:4}} f32 ^  after(chip:e{q}, chip:lv)\n");
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:lk: load k ← ext → k : {{t:4, d:4}} f32 ^\n  chip:lv: load v ← ext → v : {{t:4, d:4}} f32 ^
  chip:pi: position axis=i → pi : {{i:2}} i32 ^\n  chip:pt: position axis=t → pt : {{t:4}} i32 ^\n{}{}  return ya, yb\n", of("a"), of("b"));
        let lines: Vec<String> = lines.iter().map(|l| l.replace("CALL", "_scaled_dot_product_flash_attention_for_cpu").replace("REST", "key=%2, value=%3, dropout_p=0.0, is_causal=true, attn_mask=none, scale=none")).collect();
        let inputs: String = ["a %0:float32[2,4]&0", "b %1:float32[2,4]&1", "k %2:float32[4,4]&2", "v %3:float32[4,4]&3"].iter().map(|i| format!("input {i} at [0,0]\n")).collect();
        answer(&system, &inputs, &lines.iter().map(|l| l.as_str()).collect::<Vec<_>>(), "result %10\nresult %12\n")
    }

    #[test_case(&[5, 48], 1, &[16, 32], &[5, 48, 1] => Some((1, vec![16, 32])); "as it was")]
    #[test_case(&[5, 48], 1, &[16, 32], &[1, 5, 6, 8] => Some((2, vec![2, 4])); "heads of 8 cells")]
    #[test_case(&[5, 6, 8], 1, &[2, 4], &[5, 48] => Some((1, vec![16, 32])); "heads put together")]
    #[test_case(&[5, 48], 1, &[16, 16, 16], &[5, 3, 2, 8] => Some((1, vec![1, 1, 1])); "one for each")]
    #[test_case(&[5, 48], 1, &[12, 36], &[5, 6, 8] => None; "a head and a half")]
    #[test_case(&[5, 48], 1, &[16, 32], &[240] => None; "the tokens too")]
    #[test_case(&[5, 48], 0, &[2, 3], &[240] => Some((0, vec![96, 144])); "tokens joined")]
    fn where_the_parts_are(old: &[usize], dim: usize, lens: &[usize], new: &[usize]) -> Option<(usize, Vec<usize>)> {
        viewed(old, dim, lens, new)
    }
}
