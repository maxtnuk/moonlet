//! Padding that is hidden and not cut off: by a 0, or by the mask of an attention.
//!
//! ```text
//! 5 tokens on two ranks, whose keys and values are gathered with their padding: k has 6 rows, and row 5 is 0
//! s = q @ k.T                          6 columns. The first 5 are those of the system
//! s.masked_fill(hide, -inf)            column 5 is −∞, if the mask hides it from every query
//! .softmax(-1)                         column 5 is 0, and the others are as if it was not there
//! @ v                                  what the system has: row 5 of v is not seen
//! ```
//!
//! `s` has padding along the keys, and is also some rows of the queries. The rows of the queries come first, and what is known of the tensor with
//! all of them is that it has all keys and padding.

use crate::cells::{Cells, indices};
use crate::compute::uneven::{Rows, Span, Uneven};
use crate::compute::{Computer, Made, Step};
use crate::log::Tensor;

impl Computer<'_> {
    /// `masked_fill` with 0 of all cells of the padding, and of no other.
    pub(super) fn rows_hidden(&self, out: &Tensor) -> Option<Vec<Made>> {
        let x = self.call.arg("self").tensor()?;
        let mask = self.cells(self.call.arg("mask").tensor()?)?;
        if self.number("value") != Some(0.0) || x.shape != out.shape || x.dtype != out.dtype || mask.shape.len() > x.shape.len() {
            return None;
        }
        let Some(mut u) = self.uneven_of(x) else {
            return mask.cells.iter().all(|c| *c == (0.0, 0.0)).then(|| self.same(x)).flatten().map(|m| vec![m]);
        };
        // a mask with one cell along the rows hides all of them, or none
        let hides = |i: &[usize]| mask.at(i) != (0.0, 0.0);
        let shape: Vec<usize> = x.shape.iter().enumerate().map(|(d, n)| if d == u.dim || (d + mask.shape.len()).checked_sub(x.shape.len()).is_some_and(|k| mask.shape[k] > 1) { *n } else { 1 }).collect();
        let right = indices(&shape).all(|i| hides(&i) == (u.span.start + i[u.dim] >= u.span.size));
        right.then(|| {
            u.span.zero = true;
            vec![u.plain()]
        })
    }

    /// Whether this masks an `x` with these rows, and hides all of the padding. `far`: how far the rows are from the end of the shape.
    pub(super) fn hides_the_padding(&self, uneven: &[Rows], far: usize) -> bool {
        let Some((x, mask)) = self.masking() else { return false };
        let Some((_, u)) = uneven.iter().find(|(t, _)| t.id == x.id) else { return false };
        // −∞ is added to what is there, which could be no number
        let plain = self.op().trim_end_matches('_') != "add" || u.span.zero;
        plain && mask.shape.len().checked_sub(far).is_some_and(|dim| mask.shape[dim] == u.span.len && mask.hides_after(dim, u.span.size))
    }

    /// A softmax over all rows, of which the padding is hidden.
    pub(super) fn rows_weighed(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let x = self.call.arg("self").tensor()?;
        let u = self.uneven_of(x).filter(|u| u.span.low && u.span.is_all())?;
        let dim = self.call.arg("dim").whole()?.rem_euclid(x.shape.len() as i64) as usize;
        if dim != u.dim {
            return None;
        }
        let made = self.of_the_whole(outs, Some(dim), &|t| (t.id == x.id).then(|| u.clone()));
        let rows = |whole| Uneven { whole, span: Span { zero: true, low: false, ..u.span }, ..u.clone() }.plain();
        Some(made.into_iter().map(|m| match m {
            Made::Value(Ok(all)) => rows(Ok(all)),
            Made::Step(s) => rows(Err(Box::new(s))),
            lost => lost,
        }).collect())
    }

    /// An attention in one call, with a mask that hides the padding of the keys and values.
    pub(super) fn hidden_keys(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let arg = |a: &str| self.call.arg(a).tensor();
        let (k, v, m) = (arg("key")?, arg("value")?, arg("attn_mask")?);
        let (key, value) = (self.uneven_of(k)?, self.uneven_of(v)?);
        let span = key.span;
        // the mask is added to the scores, and the padding of the values is multiplied by 0
        let fits = |u: &Uneven| u.span.same_rows(&span) && u.span.zero && u.dim + 2 == k.shape.len();
        if !span.is_all() || !fits(&key) || !fits(&value) || arg("query").is_none_or(|q| self.uneven_of(q).is_some()) {
            return None;
        }
        let dim = m.shape.len().checked_sub(1).filter(|d| m.shape[*d] == span.len)?;
        if !self.attention_mask("attn_mask")?.hides_after(dim, span.size) {
            return None;
        }
        let mask = Uneven { whole: Err(Box::new(Step::Made(self.cells(m)?.first(dim, span.size)?))), dim, ..key.clone() };
        Some(self.of_the_whole(outs, None, &|t| [(k, &key), (v, &value), (m, &mask)].into_iter().find(|(o, _)| o.id == t.id).map(|(_, u)| u.clone())))
    }
}

impl Cells {
    fn hides_after(&self, dim: usize, n: usize) -> bool {
        indices(&self.shape).filter(|i| i[dim] >= n).all(|i| self.at(&i).0 != 0.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Answer, follow};
    use crate::cells::tests::made;
    use test_case::test_case;

    /// An attention with 5 tokens on two ranks, or with 3, of which one rank has a single one. The ranks pad the keys with `pad[0]` and the values
    /// with `pad[1]`, and gather them as `%20` and `%21`. `%1`: the own queries; `%6`: which keys are after them; `%30`: what they get. `«N»`: how
    /// many queries a rank has; `«T»`: how many tokens there are, and `«P»` with the padding; `divided`: whether each rank has only some of the queries.
    fn attention(divided: bool, tokens: usize, run: &[&str], pad: [&str; 2], d: usize) -> &'static str {
        let one = tokens.div_ceil(2);
        let all = 2 * one;
        let system = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load q ← ext → q : {{tok:{tokens}, d:{d}}} f32 ^
  chip:pd1: pad q axis=tok {tokens}→{all} → q.pd : {{tok:{tokens}▹{all}/chip, d:{d}}} f32  after(chip:ld1)
  chip:ld2: load k ← ext → k : {{t:{tokens}, d:{d}}} f32 ^
  chip:pd2: pad k axis=t {tokens}→{all} → k.pd : {{t:{tokens}▹{all}/chip, d:{d}}} f32  after(chip:ld2)
  nvswitch:ag1: all_gather k.pd group=chip axis=t order=[0 1] → k.g : {{t:{tokens}▹{all}, d:{d}}} f32 ^  after(chip:pd2)
  chip:ld3: load v ← ext → v : {{t:{tokens}, d:{d}}} f32 ^
  chip:pd3: pad v axis=t {tokens}→{all} → v.pd : {{t:{tokens}▹{all}/chip, d:{d}}} f32  after(chip:ld3)
  nvswitch:ag2: all_gather v.pd group=chip axis=t order=[0 1] → v.g : {{t:{tokens}▹{all}, d:{d}}} f32 ^  after(chip:pd3)
  chip:tr1: trim k.g axis=t → k.w : {{t:{tokens}, d:{d}}} f32 ^  after(nvswitch:ag1)
  chip:m1: matmul q.pd[tok/chip, d], k.w[t, d] contract=d → s : {{tok:{tokens}▹{all}/chip, t:{tokens}}} f32  after(chip:pd1, chip:tr1)
  chip:e2: scale s[tok/chip, t] by={by} → r : {{tok:{tokens}▹{all}/chip, t:{tokens}}} f32  after(chip:m1)
  chip:e3: position axis=tok → i : {{tok:{tokens}▹{all}/chip}} i32
  chip:e4: position axis=t → j : {{t:{tokens}}} i32 ^
  chip:e5: causal_inf r[tok/chip, t], i[tok/chip], j[t] → c : {{tok:{tokens}▹{all}/chip, t:{tokens}}} f32  after(chip:e2, chip:e3, chip:e4)
  chip:e6: softmax c[tok/chip, t] over=t → p : {{tok:{tokens}▹{all}/chip, t:{tokens}}} f32  after(chip:e5)
  chip:tr2: trim v.g axis=t → v.w : {{t:{tokens}, d:{d}}} f32 ^  after(nvswitch:ag2)
  chip:m2: matmul p[tok/chip, t], v.w[t, d] contract=t → y : {{tok:{tokens}▹{all}/chip, d:{d}}} f32  after(chip:e6, chip:tr2)
  return y
", by = 1.0 / (d as f64).sqrt());
        let system = if divided {
            system
        } else {
            // every rank has all queries
            let part = format!("tok:{tokens}▹{all}/chip");
            system.lines().filter(|l| !l.contains("chip:pd1:")).map(|l| if l.contains(&part) { l.replace(&part, &format!("tok:{tokens}")).replace("32  after", "32 ^  after").replace("i32", "i32 ^").replace("^ ^", "^") + "\n" } else { format!("{l}\n") })
                .collect::<String>().replace("tok/chip", "tok").replace("q.pd", "q").replace("chip:pd1", "chip:ld1")
        };
        let log = |r: usize| {
            let (from, n) = (one * r, if r == 0 { one } else { tokens - one });
            let gathered = |x: usize, at: usize, value: &str| {
                format!("aten::slice(self=%{x}, dim=0, start={from}, end={}, step=1) -> %{}:float32[{n},{d}]&{x} @ f.py:1\naten::constant_pad_nd(self=%{}, pad=[0, 0, 0, {}], value={value}) -> %{}:float32[{one},{d}]&{} @ f.py:1\n\
                    begin {at} c10d::allgather_(output_tensors=[[%{a}:float32[{one},{d}]&{a}, %{b}:float32[{one},{d}]&{b}]], input_tensors=[%{}]) group 0 [0,1] @ f.py:1\nwaited {at}\naten::cat(tensors=[%{a}, %{b}], dim=0) -> %{at}:float32[{all},{d}]&{at} @ f.py:1\n",
                    from + n, at + 20, at + 20, one - n, at + 30, at + 30, at + 30, a = 10 * at, b = 10 * at + 1)
            };
            let keys = [gathered(18, 20, pad[0]), gathered(19, 21, pad[1])].concat();
            let (from, n) = if divided { (from, n) } else { (0, tokens) };
            let lines: String = run.iter().map(|l| format!("aten::{l} @ f.py:2\n")).collect();
            let lines = lines.replace("«N»", &n.to_string()).replace("«T»", &tokens.to_string()).replace("«P»", &all.to_string()).replace("«R»", &(8 - all).to_string()).replace("«D»", &d.to_string()).replace("«S»", &(1.0 / (d as f64).sqrt()).to_string());
            (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\ninput q %0:float32[{tokens},{d}]&0 at [0,0]\ninput k %18:float32[{tokens},{d}]&18 at [0,0]\ninput v %19:float32[{tokens},{d}]&19 at [0,0]\naten::slice(self=%0, dim=0, start={from}, end={}, step=1) -> %1:float32[{n},{d}]&0 @ f.py:1\n{keys}\
                aten::arange(end={n}, dtype=none) -> %2:int64[{n}]&2 @ f.py:1\naten::add(self=%2, other={from}, alpha=1) -> %3:int64[{n}]&3 @ f.py:1\naten::unsqueeze(self=%3, dim=1) -> %4:int64[{n},1]&3 @ f.py:1\naten::arange(end={all}, dtype=none) -> %5:int64[{all}]&5 @ f.py:1\n\
                aten::gt(self=%5, other=%4) -> %6:bool[{n},{all}]&6 @ f.py:1\n{lines}result %30 @ f.py:3\nfinished\n", from + n))
        };
        match follow(&moonlet::System::parse("s", &system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    const SCORES: [&str; 3] = ["t(self=%20) -> %7:float32[«D»,«P»]&20", "mm(self=%1, mat2=%7) -> %8:float32[«N»,«P»]&8", "mul(self=%8, other=«S») -> %9:float32[«N»,«P»]&9"];
    const FILL: &str = "masked_fill(self=%9, mask=%6, value=-inf) -> %12:float32[«N»,«P»]&12";
    const END: [&str; 2] = ["_softmax(self=%12, dim=-1, half_to_float=false) -> %13:float32[«N»,«P»]&13", "mm(self=%13, mat2=%21) -> %30:float32[«N»,«D»]&30"];
    const LOW: [&str; 2] = ["zeros(size=[«N», «P»], dtype=?dtype) -> %10:float32[«N»,«P»]&10", "masked_fill(self=%10, mask=%6, value=-inf) -> %11:float32[«N»,«P»]&11"];
    const ADD: &str = "add(self=%9, other=%11, alpha=1) -> %12:float32[«N»,«P»]&12";
    const WHERE: [&str; 3] = ["bitwise_not(self=%6) -> %10:bool[«N»,«P»]&10", "lift_fresh(self=%11:float32[]&11, value=-inf) -> %11", "where(condition=%10, self=%9, other=%11) -> %12:float32[«N»,«P»]&12"];
    const CALL: [&str; 2] = ["bitwise_not(self=%6) -> %10:bool[«N»,«P»]&10", "_scaled_dot_product_flash_attention_for_cpu(query=%1, key=%20, value=%21, dropout_p=0.0, is_causal=false, attn_mask=%10, scale=none) -> [%30:float32[«N»,«D»]&30, %31:float32[«N»]&31]"];

    /// PyTorch pads the mask to a multiple of 8 there, takes the padding off again, and has another name for it.
    const GPU: [&str; 3] = ["constant_pad_nd(self=%11, pad=[0, «R»], value=0.0) -> %14:float32[«N»,8]&14", "slice(self=%14, dim=-1, start=0, end=«P», step=1) -> %15:float32[«N»,«P»]&14",
        "_scaled_dot_product_efficient_attention(query=%1, key=%20, value=%21, attn_bias=%15, compute_log_sumexp=false, dropout_p=0.0, is_causal=false, scale=none) -> [%30:float32[«N»,«D»]&30, %31:float32[0]&31, %32:int64[]&32, %33:int64[]&33]"];

    /// Which keys are not after the queries, and which are no padding.
    const VALID: [&str; 2] = ["le(self=%5, other=%4) -> %14:bool[«N»,«P»]&14", "lt(self=%5, other=«T») -> %15:bool[«P»]&15"];

    /// Too large to compute, only the steps say what it is.
    const LARGE: usize = 4_000_000;

    #[test_case(&[&SCORES[..], &[FILL], &END]; "what is hidden")]
    #[test_case(&[&SCORES[..], &LOW, &[ADD], &END]; "minus infinity is added")]
    #[test_case(&[&SCORES[..], &WHERE, &END]; "what is seen")]
    #[test_case(&[&CALL]; "in one call")]
    #[test_case(&[&VALID, &["bitwise_and(self=%14, other=%15) -> %10:bool[«N»,«P»]&10", CALL[1]]]; "seen and no padding")]
    #[test_case(&[&VALID, &["logical_and(self=%14, other=%15) -> %16:bool[«N»,«P»]&16", "logical_not(self=%16) -> %17:bool[«N»,«P»]&17"], &SCORES, &["masked_fill(self=%9, mask=%17, value=-inf) -> %12:float32[«N»,«P»]&12"], &END]; "not seen and no padding")]
    #[test_case(&[&LOW[..], &GPU]; "in one call on a GPU")]
    #[test_case(&[&LOW[..], &["_scaled_dot_product_flash_attention_for_cpu(query=%1, key=%20, value=%21, dropout_p=0.0, is_causal=false, attn_mask=%11, scale=none) -> [%30:float32[«N»,«D»]&30, %31:float32[«N»]&31]"]]; "in one call with numbers")]
    fn keys_that_are_hidden(run: &[&[&str]]) {
        for (divided, tokens) in [(true, 5), (true, 3), (false, 5)] {
            assert_eq!(attention(divided, tokens, &run.concat(), ["0.0"; 2], 4), "matches", "{divided} {tokens}");
            assert_eq!(attention(divided, tokens, &run.concat(), ["0.0"; 2], LARGE), "matches", "{divided} {tokens}");
        }
    }

    /// The columns of the tokens of the mask, and one that hides nothing.
    const SEEN: [&str; 3] = ["slice(self=%6, dim=1, start=0, end=«T», step=1) -> %14:bool[«N»,«T»]&6", "zeros(size=[«N», 1], dtype=?dtype) -> %15:bool[«N»,1]&15", "cat(tensors=[%14, %15], dim=1) -> %16:bool[«N»,«P»]&16"];

    #[test_case(&[&SEEN[..], &SCORES, &["masked_fill(self=%9, mask=%16, value=-inf) -> %12:float32[«N»,«P»]&12"], &END]; "the padding is seen")]
    #[test_case(&[&SEEN[..], &["bitwise_not(self=%16) -> %10:bool[«N»,«P»]&10", CALL[1]]]; "the padding is seen in one call")]
    #[test_case(&[&["zeros(size=[«N», «P»], dtype=?dtype) -> %11:float32[«N»,«P»]&11"], &GPU]; "nothing is hidden on a GPU")]
    #[test_case(&[&VALID, &["bitwise_or(self=%14, other=%15) -> %10:bool[«N»,«P»]&10", CALL[1]]]; "seen or no padding")]
    #[test_case(&[&["lt(self=%5, other=«T») -> %15:bool[«P»]&15", "bitwise_and(self=%6, other=%15) -> %16:bool[«N»,«P»]&16"], &SCORES, &["masked_fill(self=%9, mask=%16, value=-inf) -> %12:float32[«N»,«P»]&12"], &END]; "hidden and no padding")]
    #[test_case(&[&["ge(self=%5, other=%4) -> %16:bool[«N»,«P»]&16"], &SCORES[..], &["masked_fill(self=%9, mask=%16, value=-inf) -> %12:float32[«N»,«P»]&12"], &END]; "the token itself is hidden")]
    #[test_case(&[&SCORES[..], &["masked_fill(self=%9, mask=%6, value=-1.0) -> %12:float32[«N»,«P»]&12"], &END]; "another number")]
    #[test_case(&[&SCORES[..2], &["mul(self=%8, other=2.0) -> %9:float32[«N»,«P»]&9", FILL], &END]; "another scale")]
    fn keys_that_are_seen(run: &[&[&str]]) {
        for (divided, tokens) in [(true, 5), (true, 3), (false, 5)] {
            for d in [4, LARGE] {
                let answer = attention(divided, tokens, &run.concat(), ["0.0"; 2], d);
                assert!(["different", "unclear"].contains(&answer), "{divided} {tokens} {d}: {answer}");
                // a query of which every key is hidden gets cells that are no numbers
                assert!(!divided || d == LARGE || answer == "different", "{tokens}: {answer}");
            }
        }
    }

    /// Other numbers can be infinite, and 0 times that is no number. What is written over does not matter.
    #[test_case(&[&SCORES[..], &[FILL], &END], ["1.0", "0.0"] => "matches"; "keys that are written over")]
    #[test_case(&[&SCORES[..], &LOW, &[ADD], &END], ["inf", "0.0"] => "unclear"; "keys to which a mask is added")]
    #[test_case(&[&CALL], ["inf", "0.0"] => "unclear"; "keys in one call")]
    #[test_case(&[&SCORES[..], &[FILL], &END], ["0.0", "inf"] => "unclear"; "values")]
    #[test_case(&[&CALL], ["0.0", "inf"] => "unclear"; "values in one call")]
    #[test_case(&[&SCORES[..], &[FILL, "_softmax(self=%12, dim=0, half_to_float=false) -> %13:float32[«N»,«P»]&13", END[1]]], ["0.0"; 2] => "unclear"; "a softmax over the queries")]
    fn other_padding(run: &[&[&str]], pad: [&str; 2]) -> &'static str {
        attention(true, 5, &run.concat(), pad, LARGE)
    }

    #[test_case(&[0.0, 1.0, 1.0, 1.0], 1 => true; "the last column")]
    #[test_case(&[1.0, 1.0, 1.0, 0.0], 1 => false; "in one row only")]
    #[test_case(&[0.0, 0.0, 1.0, 1.0], 0 => true; "the last row")]
    fn cells_after_the_end(cells: &[f64], dim: usize) -> bool {
        made(&[2, 2], &cells.iter().map(|c| (*c, 0.0)).collect::<Vec<_>>()).hides_after(dim, 1)
    }
}
