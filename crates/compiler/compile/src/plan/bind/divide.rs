use super::made::regrouped;
use super::{Binder, Pieces, Share};
use crate::error::{Reported, Res};
use crate::placement::{InputAxis, LevelRef, LineKind, What};
use crate::plan::table::{AxisId, FunctionId, LevelId, ValueId};
use crate::plan::{Kept, LevelInfo};
use moonlet::{code, codes, counted};
use moonlet_logical::{near, Help, Ident, Pos, Words, MAX_PROBLEMS};
use moonlet_utils::text::join;
use std::collections::BTreeSet;

impl Binder<'_> {
    pub(super) fn divide_all(&mut self) {
        let said = self.repair();
        for line in &self.placement.lines {
            if let (LineKind::Divide { levels, what }, true) = (&line.kind, self.errors.len() < MAX_PROBLEMS)
                && said.iter().all(|l| !std::ptr::eq(*l, line))
            {
                let _ = self.divide(levels, what);
            }
        }
    }

    pub(super) fn divide(&mut self, levels: &[LevelRef], what: &What) -> Res<()> {
        let empty = levels.is_empty() || match what {
            What::Axis(_) => false,
            What::Axes(parts) => parts.is_empty() || parts.iter().any(|p| p.pieces == Some(0)),
            What::Blocks(_, sizes) => sizes.is_empty(),
            What::Inputs(all) => all.iter().any(|x| x.input.is_empty()),
        };
        if empty {
            return self.fail(Pos::NONE, format!("a line was built with an empty list or 0 pieces: `{}: {what}`", join(levels, ",")), "");
        }
        let over = self.find_levels(levels);
        let shares = match what {
            What::Axis(a) => vec![self.share(a, None)],
            What::Axes(parts) => parts.iter().map(|p| self.share(&p.axis, p.pieces)).collect(),
            What::Blocks(a, sizes) => return self.blocks(levels, over, a, sizes),
            What::Inputs(all) => return self.inputs(levels, over, all),
        };
        let shares: Vec<Share> = shares.into_iter().collect::<Res<_>>()?;
        let (over, devices) = over?;
        for d in self.give(shares, &over, devices, levels)? {
            let _ = self.add(d, levels);
        }
        Ok(())
    }

    /// `over`: the levels found, and how many devices they have. What is wrong with the axis is said before what is wrong with them.
    fn blocks(&mut self, levels: &[LevelRef], over: Res<(Vec<LevelId>, usize)>, a: &Ident, sizes: &[usize]) -> Res<()> {
        let (share, (over, devices)) = (self.share(a, None)?, over?);
        if !self.layer_axes.contains(&share.axis) {
            return self.fail(a.pos, format!("`{a}` is not an axis of layers, so its pieces have to be equal"), Help::from("write ").with(Words::line(join(levels, ","), a.as_str())));
        }
        let sum = sizes.iter().try_fold(0usize, |n, s| n.checked_add(*s));
        if sizes.len() != devices {
            self.fail(a.pos, format!("there are {} sizes, but {devices} times `{}` to give layers to", sizes.len(), join(levels, ",")), "").or(Ok(()))?;
        }
        if sum != Some(share.size) {
            let sum = sum.map_or("too many".to_string(), |n| n.to_string());
            self.fail(a.pos, format!("these are {sum} layers, but `{a}` has {}", share.size), "").or(Ok(()))?;
        }
        if sizes.len() != devices || sum != Some(share.size) {
            return Err(Reported);
        }
        self.add(Pieces { axis: share.axis, input: None, levels: over, step: 1, pieces: devices, padded: None, blocks: Some(sizes.to_vec()), pos: a.pos, line: levels[0].pos }, levels)
    }

    /// A mistake in one input does not hide those in the others.
    fn inputs(&mut self, levels: &[LevelRef], over: Res<(Vec<LevelId>, usize)>, all: &[InputAxis]) -> Res<()> {
        let (inputs, results): (Vec<&InputAxis>, Vec<&InputAxis>) = all.iter().partition(|x| self.result(x).is_none());
        let all: Vec<Res<(Share, Vec<ValueId>)>> = inputs.into_iter().map(|x| self.input_share(x)).collect();
        let (over, devices) = over?;
        for x in results {
            let _ = self.keep(x, &over);
        }
        for (share, inputs) in all.into_iter().flatten() {
            let Ok(made) = self.give(vec![share], &over, devices, levels) else { continue };
            for d in made {
                for v in &inputs {
                    let _ = self.add(Pieces { input: Some(*v), ..d.clone() }, levels);
                }
            }
        }
        Ok(())
    }

    pub(super) fn share(&mut self, a: &Ident, pieces: Option<usize>) -> Res<Share> {
        let axis = self.find_axis(a)?;
        Ok(Share { axis, size: self.find_size(axis, a.pos)?, pieces, pos: a.pos })
    }

    /// Notes that a result stays divided. Whether it is divided like this is known only when the function is divided.
    pub(super) fn keep(&mut self, x: &InputAxis, over: &[LevelId]) -> Res<()> {
        let value = self.result(x).expect("the caller looked for it");
        let (of, pos) = (self.inputs_called(x).0, x.input[0].pos);
        let Some((name, size)) = value.axes.iter().find(|(a, _)| a == x.axis.as_str()) else {
            let has: Vec<&str> = value.axes.iter().map(|(a, _)| a.as_str()).collect();
            return self.fail(x.axis.pos, format!("`{of}` has no axis `{}`. It has {}", x.axis, codes(has)), "");
        };
        let axis = self.axis(name, *size).or_else(|p| self.fail(x.axis.pos, p.message, ""))?;
        if let Some(k) = self.plan.kept.iter().find(|k| k.value == value.name && k.axis == axis) {
            let help = self.in_one_line("if several levels divide it, write them in one line: ", &[&k.levels, over], format!("{of}.{}", x.axis));
            return self.fail(pos, format!("`{of}.{}` is there twice", x.axis), help);
        }
        self.plan.kept.push(Kept { of, value: value.name.clone(), axis, levels: over.to_vec(), pos });
        Ok(())
    }

    /// A weight whose layers were written out is several inputs.
    pub(super) fn input_share(&mut self, x: &InputAxis) -> Res<(Share, Vec<ValueId>)> {
        let (path, found) = self.inputs_called(x);
        let pos = x.input[0].pos;
        let f = &self.plan.functions[FunctionId::FIRST];
        let Some(&first) = found.first() else {
            let function = self.placement.function.as_str();
            let known = near(&path, f.values.iter().map(|v| v.path.as_str())).map(|n| format!("did you mean `{n}`?"));
            let computed = self.reached.iter().any(|g| g.steps.iter().any(|s| s.outputs.iter().any(|v| v.name == path)));
            return if computed {
                self.fail(pos, format!("`{path}` is computed, and `{function}` does not return it. Such a line divides an input, or keeps a result divided"), Help::from("computed values are divided like the inputs they are made of. To divide it again, write ").with(Words::line(format!("{path} → <level>"), x.axis.as_str())))
            } else {
                self.fail(pos, format!("`{function}` has no input `{path}`"), known.unwrap_or_default())
            };
        };
        let axis = self.find_axis(&x.axis)?;
        let f = &self.plan.functions[FunctionId::FIRST];
        if !f.values[first].axes.contains(&axis) {
            let has: Vec<&str> = f.values[first].axes.iter().map(|a| self.plan.axes[*a].name.as_str()).collect();
            let message = format!("`{path}` has no axis `{}`. It has {}", x.axis, codes(has));
            return self.fail(x.axis.pos, message, "");
        }
        if self.layer_axes.contains(&axis) {
            return self.fail(x.axis.pos, "layers cannot be divided for one input only", format!("write a line that divides `{}` everywhere", x.axis));
        }
        Ok((Share { axis, size: self.find_size(axis, x.axis.pos)?, pieces: None, pos }, found))
    }

    /// The first axis gets the outer part. Numbers that are written down are kept, and the others get as many pieces as they have entries or as there
    /// are devices left.
    pub(super) fn give(&mut self, shares: Vec<Share>, over: &[LevelId], devices: usize, levels: &[LevelRef]) -> Res<Vec<Pieces>> {
        let name = |b: &Self, s: &Share| b.plan.axes[s.axis].name.clone();
        let written: Vec<usize> = shares.iter().filter_map(|s| s.pieces).collect();
        let product = written.iter().try_fold(1usize, |n, p| n.checked_mul(*p));
        let open = written.len() < shares.len();
        let fits = product.is_some_and(|p| if open { devices.is_multiple_of(p) } else { devices == p });
        if !fits {
            let all = if written.len() > 1 { product.map_or(String::new(), |p| format!(" = {p}")) } else { String::new() };
            return self.fail(shares[0].pos, format!("{}{all} pieces do not fit the {devices} devices of `{}`", join(&written, " × "), join(levels, ",")), "");
        }
        let mut left = devices / product.unwrap_or(1);
        let last = shares.iter().rposition(|s| s.pieces.is_none());
        let mut step = devices;
        let mut all = vec![];
        for (k, s) in shares.iter().enumerate() {
            let (n, axis) = (s.size, name(self, s));
            let layers = self.layer_axes.contains(&s.axis);
            let pieces = match s.pieces {
                Some(p) if p > n => return self.fail(s.pos, format!("`{axis}` has only {}, which is less than {p}", counted(n, "entry")), ""),
                Some(p) => p,
                None if left.is_multiple_of(n.min(left)) => n.min(left),
                // some devices get nothing but padding
                None if last == Some(k) && !layers => left,
                None => {
                    let help = if layers { "" } else { "write how many pieces every axis gets: `(kv:4 · g:2)`" };
                    return self.fail(s.pos, format!("`{axis}` has {}, and {left} devices cannot be divided into {n} equal groups", counted(n, "entry")), help);
                }
            };
            if s.pieces.is_none() {
                left /= pieces;
                if pieces == 1 && n > 1 {
                    self.warn(s.pos, format!("no devices are left for `{axis}`, so it is not divided"), "");
                }
                if last == Some(k) && left > 1 {
                    self.warn_same(&shares, over, devices, left, levels);
                }
            }
            let piece = n.div_ceil(pieces);
            let padded = if self.plan.axes[s.axis].bounded {
                // any size up to the bound has to make equal pieces
                (pieces > 1).then_some(Some(pieces))
            } else if layers || n % pieces == 0 { None } else { Some(piece.checked_mul(pieces)) };
            if padded == Some(None) {
                return self.fail(s.pos, format!("`{axis}` is too large"), "");
            }
            let empty = pieces - n.div_ceil(piece);
            if !layers && empty > 0 {
                // each piece is on `devices / pieces` devices
                self.warn_padding(s, if shares.len() == 1 { None } else { Some(pieces) }, over, (devices, empty * (devices / pieces)), levels);
            }
            let blocks = layers.then(|| even_blocks(n, pieces));
            step /= pieces;
            all.push(Pieces { axis: s.axis, input: None, levels: over.to_vec(), step, pieces, padded: padded.flatten(), blocks, pos: s.pos, line: levels[0].pos });
        }
        Ok(all)
    }

    /// There are more devices than pieces: `same` of them each time have the same one.
    fn warn_same(&mut self, shares: &[Share], over: &[LevelId], devices: usize, same: usize, levels: &[LevelRef]) {
        let last = shares.last().expect("a line divides something");
        let name = |s: &Share| self.plan.axes[s.axis].name.clone();
        let (all, few) = self.devices(over, devices, same);
        let has = if shares.len() == 1 { format!("`{}` has {}", name(last), counted(last.size, "entry")) } else { format!("{} have too few entries", join(shares.iter().map(name).map(code), " and ")) };
        let who = if same == devices { "all".to_string() } else { format!("{few} each") };
        let what = if self.alone(levels) { "do the same work".to_string() } else { format!("have the same piece of `{}`", name(last)) };
        self.warn(last.pos, format!("{has} for {all}, so {who} {what}"), self.others(last.axis, devices, levels));
    }

    /// `empty` of the devices have no entry of the axis. `pieces`: if the line divides other axes too.
    fn warn_padding(&mut self, s: &Share, pieces: Option<usize>, over: &[LevelId], (devices, empty): (usize, usize), levels: &[LevelRef]) {
        let (all, few) = self.devices(over, devices, empty);
        let (axis, has) = (&self.plan.axes[s.axis].name, if empty == 1 { "has" } else { "have" });
        // with other axes or lines, or for one input only, there are other values
        let of = if self.alone(levels) && self.divides(&levels[0]).is_some() { String::new() } else { format!(" of `{axis}`") };
        let into = pieces.map_or(all, |n| counted(n, "piece"));
        let message = format!("`{axis}` has {} for {into}, so {few} {has} only padding{of}, which is in no result", counted(s.size, "entry"));
        self.warn(s.pos, message, self.others(s.axis, devices, levels));
    }

    /// `8 chips` and `1 chip`. Over several levels, the devices are those of the inner one.
    fn devices(&self, over: &[LevelId], all: usize, some: usize) -> (String, String) {
        let name = over.last().map_or("device", |l| self.plan.levels[*l].name.as_str());
        (counted(all, name), counted(some, name))
    }

    /// Whether no other line divides anything over these levels.
    fn alone(&self, levels: &[LevelRef]) -> bool {
        let over = |line: &LineKind| matches!(line, LineKind::Divide { levels: other, .. } if other.iter().any(|o| levels.iter().any(|l| l.name == o.name)));
        self.placement.lines.iter().filter(|l| over(&l.kind)).count() == 1
    }

    /// Which axes give each of the devices a piece, those without padding first. Nothing if another line divides over these levels, because
    /// that one can be in the way.
    fn others(&self, not: AxisId, devices: usize, levels: &[LevelRef]) -> Help {
        if !self.alone(levels) || self.divides(&levels[0]).is_none() {
            return Help::default();
        }
        let named = |a: AxisId| self.placement.lines.iter().any(|l| matches!(&l.kind, LineKind::Divide { what, .. } if names(what, self.plan.axes[a].name.as_str())));
        let size = |a: AxisId| self.plan.axes[a].size.filter(|_| !self.plan.axes[a].bounded).unwrap_or(0);
        let fits = |n: usize| n > 0 && n.div_ceil(n.div_ceil(devices)) == devices;
        let name = |a: &AxisId| self.plan.axes[*a].name.as_str();
        let good = |a: &AxisId| !self.layer_axes.contains(a) && !named(*a) && fits(size(*a)) && !regrouped(&self.reached, name(a));
        let mut all: Vec<AxisId> = self.plan.axes.ids().filter(|a| *a != not && good(a)).collect();
        all.sort_by_key(|a| !size(*a).is_multiple_of(devices));
        all.truncate(3);
        let Some(first) = all.first() else { return Help::default() };
        let device = levels.last().map_or("device", |l| l.name.as_str());
        let (last, rest) = all.split_last().expect("there is a first");
        let names = if rest.is_empty() { code(name(last)) } else { format!("{} or {}", codes(rest.iter().map(name)), code(name(last))) };
        Help::from(format!("every `{device}` gets a piece of {names}: ")).with(Words::line(join(levels, ","), name(first)))
    }

    pub(super) fn add(&mut self, d: Pieces, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        if let Some(o) = self.divided.iter().find(|o| o.axis == d.axis && o.input == d.input) {
            // with all lines that divide it, or the help for the next one would be another line again
            let one_line = || {
                let others = self.whole_lines(axis.as_str());
                self.in_one_line("to divide it over several levels, write them in one line: ", &[&o.levels, &d.levels, &others], axis.to_string())
            };
            let help = if d.input.is_none() { one_line() } else { Help::default() };
            return self.fail(d.pos, format!("`{axis}` is divided twice"), help);
        }
        if d.blocks.is_some() && self.divided.iter().any(|o| o.blocks.is_some()) {
            return self.fail(d.pos, "layers of two axes are divided. Only one is possible yet", "");
        }
        self.cut(&d, levels)?;
        self.divided.push(d);
        Ok(())
    }

    /// The levels of all lines that are only about this axis.
    fn whole_lines(&self, axis: &str) -> Vec<LevelId> {
        let lines = self.placement.lines.iter().filter_map(|l| match &l.kind {
            LineKind::Divide { levels, what: What::Axis(a) } if a.as_str() == axis => Some(levels),
            _ => None,
        });
        let id = |r: &LevelRef| self.plan.levels.ids().find(|l| self.plan.levels[*l].name.as_str() == r.name.as_str());
        lines.flatten().filter_map(id).collect()
    }

    /// Nothing if all lines name the same level.
    fn in_one_line(&self, say: &str, lines: &[&[LevelId]], what: String) -> Help {
        let all: BTreeSet<LevelId> = lines.concat().into_iter().collect();
        let all: Vec<LevelId> = all.into_iter().collect();
        if all.len() < 2 { Help::default() } else { Help::from(say).with(Words::line(join(self.plan.level_refs(&all), ","), what)) }
    }

    pub(super) fn cut(&mut self, d: &Pieces, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        let mut inside = 1;
        let mut cuts = vec![];
        for &l in d.levels.iter().rev() {
            let count = self.plan.levels[l].count;
            for at in [d.step, d.step * d.pieces] {
                if inside < at && at < inside * count {
                    if at % inside != 0 || !(inside * count).is_multiple_of(at) {
                        let name = &self.plan.levels[l].name;
                        let message = format!("{} pieces of `{axis}` do not fit `{}`: the {count} `{name}` would have to be cut where they cannot be", d.pieces, join(levels, ","));
                        return self.fail(d.pos, message, "");
                    }
                    cuts.push((l, at / inside));
                }
            }
            inside *= count;
        }
        for (l, at) in cuts {
            let other = self.cuts.iter().find(|(o, x, _)| *o == l && x % at != 0 && at % *x != 0);
            if let Some(&(_, x, _)) = other {
                let LevelInfo { name, count } = self.plan.levels[l].clone();
                return self.fail(d.pos, format!("this divides `{name}` {count} as {} × {at}, but a line above as {} × {x}. These have no common parts", count / at, count / x), "");
            }
            if !self.cuts.iter().any(|(o, x, _)| (*o, *x) == (l, at)) {
                self.cuts.push((l, at, d.pos));
            }
        }
        Ok(())
    }
}

fn names(what: &What, axis: &str) -> bool {
    match what {
        What::Axis(a) | What::Blocks(a, _) => a.as_str() == axis,
        What::Axes(parts) => parts.iter().any(|p| p.axis.as_str() == axis),
        What::Inputs(all) => all.iter().any(|x| x.axis.as_str() == axis),
    }
}

/// 7 layers in 3 blocks: 2, 3, 2. The last block and the first ones are small, because their devices also do what comes before and after the layers.
fn even_blocks(n: usize, blocks: usize) -> Vec<usize> {
    let more = n % blocks;
    (0..blocks).map(|k| n / blocks + (k + 1 < blocks && k + 1 + more >= blocks) as usize).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn blocks() {
        for (n, k, want) in [(32, 5, vec![6, 6, 7, 7, 6]), (32, 3, vec![11, 11, 10]), (32, 2, vec![16, 16]), (6, 4, vec![1, 2, 2, 1]), (3, 1, vec![3])] {
            assert_eq!(super::even_blocks(n, k), want);
        }
    }
}
