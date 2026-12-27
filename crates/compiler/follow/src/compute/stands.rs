//! What a function gives that stands for one instruction of the system. Its inside is not compared, so this rests on what goes in: the values
//! of one line of the system, with all cells of the axes that the instruction needs whole.
//!
//! ```text
//! the system   rule q[t, head, kd], g[t, head] tok=t kd=kd → y
//! the run      f(q=%1, g=%2) -> %3        %1 is q and %2 is g, so %3 is y, if rule is what f computes
//! ```
//!
//! An instruction names axes, and a function counts dimensions. So the answer also says which axes the tensors had.

use moonlet::counted;
use moonlet::ops::AxisRule;
use moonlet::shapes::Row;
use crate::cells::number::elem;
use crate::compute::{Known, Lost};
use crate::log::ops::Stand;
use crate::log::{Arg, Call, Joined, Tensor};
use crate::message::{Message, numbers};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Dim, Fixed, merged, merged_fixed, size};
use crate::system::Program;
use crate::system::lines::Line;

/// A call of a function that stands for an instruction, with what was known of its tensors when it began.
#[derive(Debug, Clone)]
pub(crate) struct Given {
    pub(crate) call: Call,
    pub(crate) tensors: Vec<(String, Known)>,
}

#[derive(Debug)]
pub(crate) struct Stood {
    /// The line, by its number in the program.
    pub(crate) line: usize,
    pub(crate) results: Vec<Piece>,
    /// `q[1, tok, head, kd]`, and only the axes for a result.
    pub(crate) said: Vec<String>,
    /// For each entry of `said` the axes that attributes name, and `*` for the others, in the order of the dimensions.
    pub(crate) order: Vec<Vec<&'static str>>,
}

/// More ways than these to give a result its axes are not looked at.
const WAYS: usize = 1000;

/// `[1, tok, head·per]`.
fn text(dims: &[Dim]) -> String {
    let one = |d: &Dim| if d.is_empty() { "1".into() } else { d.iter().map(|d| d.axis.as_str()).collect::<Vec<_>>().join("·") };
    format!("[{}]", dims.iter().map(one).collect::<Vec<_>>().join(", "))
}

/// The cells of an axis that a tensor has: a digit in one of its dimensions, and the numbers of the others. `None` if they are in several, or repeated.
fn held(p: &Piece, axis: &str) -> Option<(Option<Digit>, Fixed)> {
    let own: Vec<&Digit> = p.dims.iter().flatten().filter(|d| d.axis == axis).collect();
    let fixed = p.fixed.iter().filter(|(d, _)| d.axis == axis).map(|(d, n)| (d.clone(), *n)).collect();
    (own.len() < 2).then(|| (own.first().map(|d| (*d).clone()), fixed))
}

/// All ways to give dimensions of these sizes the digits, each once.
fn ways(shape: &[usize], digits: &[Digit]) -> Vec<Vec<Dim>> {
    let Some((n, rest)) = shape.split_first() else { return if digits.is_empty() { vec![vec![]] } else { vec![] } };
    let mut firsts: Vec<Dim> = vec![vec![]];
    let mut k = 0;
    while k < firsts.len() && firsts.len() < WAYS {
        let more = digits.iter().filter(|d| !firsts[k].contains(d) && n.is_multiple_of(size(&firsts[k]) * d.count));
        let more: Vec<Dim> = more.map(|d| [&firsts[k][..], std::slice::from_ref(d)].concat()).collect();
        firsts.extend(more);
        k += 1;
    }
    let mut all = vec![];
    for first in firsts.into_iter().filter(|f| size(f) == *n) {
        let left: Vec<Digit> = digits.iter().filter(|d| !first.contains(d)).cloned().collect();
        all.extend(ways(rest, &left).into_iter().map(|r| [vec![first.clone()], r].concat()));
        if all.len() >= WAYS {
            break;
        }
    }
    all
}

impl Program {
    pub(crate) fn stood(&self, stand: &Stand, given: &Given, outs: &[&Tensor]) -> Result<Stood, Lost> {
        let place = &given.call.place;
        let lost = |sure: bool, why: String| Lost::new(sure, why, place);
        let lines: Vec<&Line> = self.lines.iter().filter(|l| l.op == stand.op).collect();
        let Some(first) = lines.first() else {
            let why = if self.has(&stand.op) { "whose axes have rules of their own, so that no function can stand for it" } else { "which the plan does not have" };
            return Err(lost(false, format!("`{}` for `{}`, {why}", stand.function, stand.op)));
        };
        let tensors = given.operands(stand, &first.operands).map_err(|why| lost(false, why))?;
        // what is wrong with an argument says more than that the result is unknown
        let known = tensors.iter().map(|(_, k)| k.clone()).collect::<Result<Vec<_>, Lost>>()?;
        let line = self.line_of(&lines, &known).map_err(|(sure, why)| lost(sure, format!("`{}` of {why}", stand.op)))?;
        for (key, n) in &line.numbers {
            match given.call.arg(key).number() {
                Some(m) if m == *n => {}
                Some(m) => return Err(lost(self.understood, format!("`{}` with `{key}={m}`, and `{key}={n}` in the plan", stand.op))),
                None => return Err(lost(false, format!("`{}`, which does not say its `{key}`: `{}` has no argument with this name", stand.op, stand.function))),
            }
        }
        let pieces: Vec<&Piece> = known.iter().zip(&line.reads).map(|(all, id)| all.iter().find(|p| p.of == *id).expect("the line was found with it")).collect();
        let (digits, fixed) = self.held_by(line, &pieces).map_err(|(sure, why)| lost(sure, format!("`{}` of {why}", stand.op)))?;
        // more results can come after those of the line, such as the weights of an attention, and nothing is known of them
        if outs.len() < line.results.len() {
            return Err(lost(false, format!("`{}` gives {}, and `{}` has {}", stand.function, counted(outs.len(), "tensor"), stand.op, line.results.len())));
        }
        if stand.axes.len() > outs.len() {
            return Err(lost(false, format!("`ops=` has the axes of {} of `{}`, which gives {}", counted(stand.axes.len(), "result"), stand.function, outs.len())));
        }
        let mut results = vec![];
        for (k, (id, out)) in line.results.iter().zip(outs).enumerate() {
            let own: Vec<&str> = self.axes(*id).into_iter().map(|a| a.0).collect();
            let e = &self.whole.all()[*id];
            if e.elem != elem(&out.dtype) {
                return Err(lost(false, format!("`{}` gives `{}`, and `{}` has `{}` in the plan", stand.function, elem(&out.dtype), stand.op, e.elem)));
            }
            let has: Vec<Digit> = own.iter().filter_map(|a| digits.iter().find(|d| d.axis == **a).cloned()).collect();
            let dims = match stand.axes.get(k) {
                Some(said) => self.said_axes(line, &own, &has, said, out, place)?,
                None => sized(stand, k, line.results.len(), &pieces, &has, out, place)?,
            };
            let of = |d: &Digit| own.contains(&d.axis.as_str());
            let sums: Fixed = fixed.iter().filter(|(d, _)| !of(d)).map(|(d, n)| (d.clone(), *n)).collect();
            let fixed = fixed.iter().filter(|(d, _)| of(d)).map(|(d, n)| (d.clone(), *n)).collect();
            results.push(Piece { of: *id, dims, fixed, sums: if sums.is_empty() { vec![] } else { vec![sums] } });
        }
        let named = line.operands.iter().zip(&pieces).map(|(n, p)| format!("{n}{}", text(&p.dims)));
        let said = named.chain(results.iter().map(|p| text(&p.dims))).collect();
        let key = |d: &Digit| line.axis(&d.axis).and_then(|a| a.key).unwrap_or("*");
        let order = pieces.iter().copied().chain(&results).map(|p| p.dims.iter().flatten().map(key).collect()).collect();
        let line = self.lines.iter().position(|l| l.results == line.results).expect("it is one of them");
        Ok(Stood { line, results, said, order })
    }

    /// The line that reads these values. Or why there is none, and whether that is sure.
    fn line_of<'a>(&self, lines: &[&'a Line], known: &[Vec<Piece>]) -> Result<&'a Line, (bool, String)> {
        let has = |k: usize, id: usize| known[k].iter().any(|p| p.of == id);
        let wrong = |l: &Line| (0..known.len()).filter(|k| !has(*k, l.reads[*k])).collect::<Vec<_>>();
        // the arguments of a product could be in any order, and what this one does with them is not known
        let turned = |l: &Line| (0..known.len()).all(|k| l.reads.iter().any(|id| has(k, *id))) && l.reads.iter().all(|id| (0..known.len()).any(|k| has(k, *id)));
        let near = lines.iter().min_by_key(|l| (wrong(l).len(), !turned(l))).expect("there is one");
        let Some(k) = wrong(near).first().copied() else {
            // the parts of a sum are the same value
            return match known.iter().zip(&near.reads).enumerate().find_map(|(k, (all, id))| Some((k, all.iter().find(|p| p.of == *id && !p.sums.is_empty())?))) {
                Some((k, p)) => Err((self.understood && !near.linear.contains(&k), format!("{}, before the ranks added up their parts", self.name(p)))),
                None => Ok(near),
            };
        };
        let own = |id: usize| self.name(&Piece { of: id, dims: vec![], fixed: Fixed::new(), sums: vec![] });
        let turned = lines.iter().any(|l| turned(l));
        // the function could undo a number, so a value that differs only by a factor or an offset is not surely another one
        let surely = |k: usize, id: usize| known[k].iter().all(|p| p.of != id && !self.chains.alike(p.of, id) && !self.parted[p.of] && !self.parted[id] && self.look_equal(p.of, id) == Some(false));
        let sure = self.understood && !turned && lines.iter().all(|l| (0..known.len()).any(|k| surely(k, l.reads[k])));
        // all lines that are as near as this one
        let mut there: Vec<String> = lines.iter().filter(|l| wrong(l) == wrong(near)).map(|l| own(l.reads[k])).collect();
        there.dedup();
        if there.len() > 3 {
            there.splice(3.., ["another one".to_string()]);
        }
        let why = if turned { ", which are the values of the plan in another order" } else { "" };
        Err((sure, format!("{} for `{}`, and {} in the plan{why}", self.name(&known[k][0]), near.operands[k], there.join(" or "))))
    }

    /// What this rank has of the axes of a line: the digits in the tensors, and the numbers of the others.
    fn held_by(&self, line: &Line, pieces: &[&Piece]) -> Result<(Vec<Digit>, Fixed), (bool, String)> {
        let (mut digits, mut fixed): (Vec<Digit>, Fixed) = (vec![], Fixed::new());
        let sizes = line.reads.iter().chain(&line.results).flat_map(|id| self.axes(*id));
        for axis in &line.axes {
            let n = sizes.clone().find(|(a, _)| *a == axis.name).expect("the axis is in one of them").1;
            let mut first: Option<(&str, Option<Digit>, Fixed)> = None;
            for ((p, id), name) in pieces.iter().zip(&line.reads).zip(&line.operands) {
                if !self.axes(*id).iter().any(|(a, _)| *a == axis.name) {
                    continue;
                }
                let Some((own, rest)) = held(p, &axis.name) else {
                    return Err((false, format!("`{name}`, whose axis `{}` is in several dimensions", axis.name)));
                };
                let whole = own.iter().map(|d| d.count).chain(rest.keys().map(|d| d.count)).product::<usize>() == n;
                if !whole {
                    return Err((false, format!("`{name}`, whose axis `{}` is padded", axis.name)));
                }
                if axis.rule == AxisRule::Whole && !rest.is_empty() {
                    return Err((self.understood, format!("a piece of `{}` along `{}`, which it needs whole", name, axis.name)));
                }
                match &first {
                    Some((_, d, f)) if (d, f) == (&own, &rest) => {}
                    Some((other, ..)) => return Err((self.understood, format!("different pieces of `{}` in `{other}` and `{name}`", axis.name))),
                    None => first = Some((name, own, rest)),
                }
            }
            match first {
                Some((_, own, rest)) => {
                    digits.extend(own);
                    fixed.extend(rest);
                }
                // an axis that only the results have
                None => digits.extend(Digit::all(&axis.name, n)),
            }
        }
        if pieces.iter().any(|p| p.dims.iter().flatten().any(Digit::is_copy)) {
            return Err((false, "a tensor with some of its cells repeated".into()));
        }
        Ok((merged(digits), merged_fixed(fixed)))
    }

    /// The dimensions as the program says them, by the names of the axes or by those of the instruction.
    fn said_axes(&self, line: &Line, own: &[&str], has: &[Digit], said: &[Joined], out: &Tensor, place: &str) -> Result<Vec<Dim>, Lost> {
        let given = Row { brackets: ['[', ']'], ..Row::new("ops=", &said.iter().map(|d| d.join("·")).collect::<Vec<_>>()) };
        let wrong = |text: String, rows: [Row; 2]| Err(Lost::new(false, Message { text, shapes: rows.into() }, place));
        let mut left: Vec<&Digit> = has.iter().collect();
        let mut dims = vec![];
        for (k, d) in said.iter().enumerate() {
            let mut dim = vec![];
            for name in d.iter().filter(|n| *n != "1") {
                let of_key = || line.axes.iter().find(|a| a.key == Some(name)).map(|a| a.name.as_str());
                let Some(axis) = own.iter().copied().find(|a| a == name).or_else(of_key).filter(|a| own.contains(a)) else {
                    return wrong(format!("the result of `{}` has no axis `{name}`, which `ops=` gives it", line.op), [Row { wrong: vec![k], ..given }, Row::new("plan", own)]);
                };
                // an axis of which there is a single cell here has no digit
                if let Some(k) = left.iter().position(|d| d.axis == axis) {
                    dim.push(left.remove(k).clone());
                }
            }
            dims.push(dim);
        }
        let shape: Vec<usize> = dims.iter().map(|d| size(d)).collect();
        if let Some(d) = left.first() {
            return wrong(format!("`ops=` leaves out the axis `{}` of the result of `{}`", d.axis, line.op), [given, Row::new("plan", own).wrong(|a| a == d.axis)]);
        }
        if shape == out.shape {
            return Ok(dims);
        }
        let [result, sizes] = <[Row; 2]>::try_from(numbers(["result", "ops="], &out.shape, &shape)).expect("one for each");
        let axes = given.axes.iter().zip(&shape).map(|(a, n)| format!("{a}:{n}")).collect();
        wrong(format!("the result of `{}` has another shape than `ops=` says", line.op), [result, Row { axes, ..sizes }])
    }
}

/// The dimensions by their sizes, if there is only one way.
fn sized(stand: &Stand, k: usize, results: usize, pieces: &[&Piece], has: &[Digit], out: &Tensor, place: &str) -> Result<Vec<Dim>, Lost> {
    let mut all = ways(&out.shape, has);
    match all.len() {
        0 => {
            let axes: Vec<String> = has.iter().map(|d| format!("{}:{}", d.axis, d.count)).collect();
            Err(Lost::new(false, Message { text: format!("the result of `{}` does not have the axes of the plan", stand.function), shapes: vec![Row::array("result", &out.shape), Row::new("plan", &axes)] }, place))
        }
        1 => Ok(all.remove(0)),
        _ => {
            // most often the result has them as the operands do
            let order: Vec<&String> = pieces.iter().max_by_key(|p| p.dims.concat().len()).into_iter().flat_map(|p| p.dims.iter().flatten().map(|d| &d.axis)).collect();
            let at = |a: &String| order.iter().position(|o| *o == a).unwrap_or(order.len());
            let turned = |w: &Vec<Dim>| {
                let own: Vec<usize> = w.iter().flatten().map(|d| at(&d.axis)).collect();
                own.windows(2).filter(|p| p[0] > p[1]).count()
            };
            let like = all.iter().min_by_key(|w| turned(w)).expect("there are several");
            Err(unsaid(stand, k, results, out, like, place))
        }
    }
}

/// `like`: axes that the result could have.
pub(crate) fn unsaid(stand: &Stand, k: usize, results: usize, out: &Tensor, like: &[Dim], place: &str) -> Lost {
    let like = text(like);
    let more = |j: usize| if j == k { format!("\"{like}\"") } else { "\"…\"".into() };
    let said: Vec<String> = (0..results).map(more).collect();
    let message = Message { text: format!("the sizes do not say which axes the result of `{}` has", stand.function), shapes: vec![Row::array("result", &out.shape)] };
    let help = format!("say it in the order that it has, such as `ops={{\"{}\": ({}, {})}}`", stand.op, stand.function, said.join(", "));
    Lost { help: Some(help.into()), ..Lost::new(false, message, place) }
}

impl Given {
    /// The tensors for these operands: the argument with this name, or else the one in this place. Every tensor has to be one of them.
    fn operands(&self, stand: &Stand, names: &[String]) -> Result<Vec<&(String, Known)>, String> {
        let args = &self.call.args;
        let by_name = |n: &String| args.iter().position(|(a, _)| a == n);
        let at: Vec<Option<usize>> = names.iter().enumerate().map(|(k, n)| by_name(n).or_else(|| (k < args.len() && !names.contains(&args[k].0)).then_some(k))).collect();
        let mut all = vec![];
        for (n, k) in names.iter().zip(&at) {
            let of = k.map(|k| &args[k]).filter(|(_, a)| matches!(a, Arg::Tensor { .. }));
            let Some((arg, _)) = of else {
                return Err(format!("`{}` got no tensor for `{n}` of `{}`. The operands need the names of its arguments", stand.function, stand.op));
            };
            all.push(self.tensors.iter().find(|t| t.0 == *arg).expect("it is a tensor"));
        }
        match args.iter().enumerate().find(|(k, (_, a))| !a.tensors().is_empty() && !at.contains(&Some(*k))) {
            Some((_, (n, _))) => Err(format!("`{}` also got tensors for `{n}`, which `{}` does not have", stand.function, stand.op)),
            None => Ok(all),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn how_to_say_the_axes() {
        let stand = Stand { op: "mix".into(), function: "f".into(), place: "g.py:1".into(), axes: vec![] };
        let e = unsaid(&stand, 1, 2, &Tensor { id: 5, dtype: "float32".into(), shape: vec![3, 3], memory: 5 }, &[Digit::all("t", 3), Digit::all("c", 3)], "f.py:2");
        assert_eq!(&*e.help.unwrap(), r#"say it in the order that it has, such as `ops={"mix": (f, "…", "[t, c]")}`"#);
        assert_eq!(e.why.shapes, [Row::array("result", &[3, 3])]);
    }
}
