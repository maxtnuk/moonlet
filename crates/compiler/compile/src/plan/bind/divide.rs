//! Lines that divide an axis: in all values, in single inputs, or the layers.

use super::{quoted, Binder, Divided, Range, Reported, Res, Share};
use crate::placement::{InputAxis, LevelRef, LineKind, What};
use crate::plan::table::{FunctionId, LevelId, ValueId};
use crate::plan::{Kept, LevelInfo};
use moonlet_logical::{near, Ident, Pos, MAX_PROBLEMS};

impl Binder<'_> {
    pub(super) fn divide_all(&mut self) {
        for line in &self.placement.lines {
            if let (LineKind::Divide { levels, what }, true) = (&line.kind, self.errors.len() < MAX_PROBLEMS) {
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
            return self.fail(Pos::NONE, format!("a line was built with an empty list or 0 pieces: {}: {what}", quoted(levels)), "");
        }
        let over = self.find_levels(levels);
        let shares = match what {
            What::Axis(a) => vec![self.share(a, None)],
            What::Axes(parts) => parts.iter().map(|p| self.share(&p.axis, p.pieces)).collect(),
            What::Blocks(a, sizes) => {
                let (share, (over, devices)) = (self.share(a, None)?, over?);
                if !self.layer_axes.contains(&share.axis) {
                    return self.fail(a.pos, format!("{a} is not an axis of layers, so its pieces have to be equal"), &format!("write {}: {a}", quoted(levels)));
                }
                let sum = sizes.iter().try_fold(0usize, |n, s| n.checked_add(*s));
                if sizes.len() != devices {
                    self.fail(a.pos, format!("there are {} sizes, but {devices} times {} to give layers to", sizes.len(), quoted(levels)), "").or(Ok(()))?;
                }
                if sum != Some(share.size) {
                    let sum = sum.map_or("too many".to_string(), |n| n.to_string());
                    self.fail(a.pos, format!("these are {sum} layers, but {a} has {}", share.size), "").or(Ok(()))?;
                }
                if sizes.len() != devices || sum != Some(share.size) {
                    return Err(Reported);
                }
                let range = Range { levels: over, step: 1, pieces: devices };
                return self.add(Divided { axis: share.axis, input: None, range, padded: None, blocks: Some(sizes.clone()), pos: a.pos, line: levels[0].pos }, levels);
            }
            What::Inputs(all) => {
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
                            let _ = self.add(Divided { input: Some(*v), ..d.clone() }, levels);
                        }
                    }
                }
                return Ok(());
            }
        };
        let shares: Vec<Share> = shares.into_iter().collect::<Res<_>>()?;
        let (over, devices) = over?;
        for d in self.give(shares, &over, devices, levels)? {
            let _ = self.add(d, levels);
        }
        Ok(())
    }

    pub(super) fn share(&mut self, a: &Ident, pieces: Option<usize>) -> Res<Share> {
        let axis = self.find_axis(a)?;
        Ok(Share { axis, size: self.find_size(axis, a.pos)?, pieces, pos: a.pos })
    }

    /// Notes that an axis of a result stays divided. Whether it is divided like this is known when the function is divided.
    pub(super) fn keep(&mut self, x: &InputAxis, over: &[LevelId]) -> Res<()> {
        let value = self.result(x).expect("the caller looked for it");
        let (of, pos) = (self.inputs_called(x).0, x.input[0].pos);
        let Some((name, size)) = value.axes.iter().find(|(a, _)| a == x.axis.as_str()) else {
            let has: Vec<&str> = value.axes.iter().map(|(a, _)| a.as_str()).collect();
            return self.fail(x.axis.pos, format!("{of} has no axis {}. It has {}", x.axis, has.join(", ")), "");
        };
        let axis = self.axis(name, *size).or_else(|p| self.fail(x.axis.pos, p.message, ""))?;
        if self.plan.kept.iter().any(|k| k.value == value.name && k.axis == axis) {
            return self.fail(pos, format!("{of}.{} is there twice", x.axis), &format!("if several levels divide it, write them in one line: node,chip: {of}.{}", x.axis));
        }
        self.plan.kept.push(Kept { of, value: value.name.clone(), axis, levels: over.to_vec(), pos });
        Ok(())
    }

    /// The axis of single inputs. A weight whose layers were written out is several inputs.
    pub(super) fn input_share(&mut self, x: &InputAxis) -> Res<(Share, Vec<ValueId>)> {
        let (path, found) = self.inputs_called(x);
        let pos = x.input[0].pos;
        let f = &self.plan.functions[FunctionId::FIRST];
        let Some(&first) = found.first() else {
            let function = self.placement.function.as_str();
            let known = near(&path, f.values.iter().map(|v| v.path.as_str())).map(|n| format!("did you mean {n}?"));
            let computed = self.reached.iter().any(|g| g.steps.iter().any(|s| s.outputs.iter().any(|v| v.name == path)));
            return if computed {
                self.fail(pos, format!("{path} is computed, and {function} does not return it. Such a line divides an input, or keeps a result divided"), &format!("computed values are divided like the inputs they are made of. To divide it again, write {path} → <level>: {}", x.axis))
            } else {
                self.fail(pos, format!("{function} has no input {path}"), &known.unwrap_or_default())
            };
        };
        let axis = self.find_axis(&x.axis)?;
        let f = &self.plan.functions[FunctionId::FIRST];
        if !f.values[first].axes.contains(&axis) {
            let has: Vec<&str> = f.values[first].axes.iter().map(|a| self.plan.axes[*a].name.as_str()).collect();
            let message = format!("{path} has no axis {}. It has {}", x.axis, has.join(", "));
            return self.fail(x.axis.pos, message, "");
        }
        if self.layer_axes.contains(&axis) {
            return self.fail(x.axis.pos, "layers cannot be divided for one input only", &format!("write a line that divides {} everywhere", x.axis));
        }
        Ok((Share { axis, size: self.find_size(axis, x.axis.pos)?, pieces: None, pos }, found))
    }

    /// Divides `devices` among the axes. The first one gets the outer part. Numbers that are written down are kept, and the
    /// others get as many pieces as they have entries or as there are devices left.
    pub(super) fn give(&mut self, shares: Vec<Share>, over: &[LevelId], devices: usize, levels: &[LevelRef]) -> Res<Vec<Divided>> {
        let name = |b: &Self, s: &Share| b.plan.axes[s.axis].name.clone();
        let written: Vec<usize> = shares.iter().filter_map(|s| s.pieces).collect();
        let product = written.iter().try_fold(1usize, |n, p| n.checked_mul(*p));
        let open = written.len() < shares.len();
        let fits = product.is_some_and(|p| if open { devices.is_multiple_of(p) } else { devices == p });
        if !fits {
            let all = if written.len() > 1 { product.map_or(String::new(), |p| format!(" = {p}")) } else { String::new() };
            return self.fail(shares[0].pos, format!("{}{all} pieces do not fit the {devices} devices of {}", times(&written), quoted(levels)), "");
        }
        let mut left = devices / product.unwrap_or(1);
        let last = shares.iter().rposition(|s| s.pieces.is_none());
        let mut step = devices;
        let mut all = vec![];
        for (k, s) in shares.iter().enumerate() {
            let (n, axis) = (s.size, name(self, s));
            let layers = self.layer_axes.contains(&s.axis);
            let pieces = match s.pieces {
                Some(p) if p > n => return self.fail(s.pos, format!("{axis} has only {n} entries, which is less than {p}"), ""),
                Some(p) => p,
                None if left.is_multiple_of(n.min(left)) => n.min(left),
                // some devices get nothing but padding
                None if last == Some(k) && !layers => left,
                None => {
                    let help = if layers { "" } else { "write how many pieces every axis gets: (kv:4 · g:2)" };
                    return self.fail(s.pos, format!("{axis} has {n} entries, and {left} devices cannot be divided into {n} equal groups"), help);
                }
            };
            if s.pieces.is_none() {
                left /= pieces;
                if pieces == 1 && n > 1 {
                    self.warn(s.pos, format!("no devices are left for {axis}, so it is not divided"));
                }
                if last == Some(k) && left > 1 {
                    self.warn(s.pos, format!("{axis} has only {n} entries for the devices of {}. {left} devices each get the same ones", quoted(levels)));
                }
            }
            let piece = n.div_ceil(pieces);
            let padded = if self.plan.axes[s.axis].bounded {
                // any size up to the bound has to make equal pieces
                (pieces > 1).then_some(Some(pieces))
            } else if layers || n % pieces == 0 { None } else { Some(piece.checked_mul(pieces)) };
            if padded == Some(None) {
                return self.fail(s.pos, format!("{axis} is too large"), "");
            }
            let empty = pieces - n.div_ceil(piece);
            if !layers && empty > 0 {
                self.warn(s.pos, format!("{axis} has {n} entries. {empty} of the {pieces} pieces have only padding"));
            }
            let blocks = layers.then(|| even_blocks(n, pieces));
            step /= pieces;
            all.push(Divided { axis: s.axis, input: None, range: Range { levels: over.to_vec(), step, pieces }, padded: padded.flatten(), blocks, pos: s.pos, line: levels[0].pos });
        }
        Ok(all)
    }

    /// Adds a division, and cuts the levels where it needs it.
    pub(super) fn add(&mut self, d: Divided, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        if self.divided.iter().any(|o| o.axis == d.axis && o.input == d.input) {
            let help = if d.input.is_none() { format!("to divide it over several levels, write them in one line: node,chip: {axis}") } else { String::new() };
            return self.fail(d.pos, format!("{axis} is divided twice"), &help);
        }
        if d.blocks.is_some() && self.divided.iter().any(|o| o.blocks.is_some()) {
            return self.fail(d.pos, "layers of two axes are divided. Only one is possible yet", "");
        }
        self.cut(&d, levels)?;
        self.divided.push(d);
        Ok(())
    }

    /// Cuts the levels where a division needs it.
    pub(super) fn cut(&mut self, d: &Divided, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        let mut inside = 1;
        let mut cuts = vec![];
        for &l in d.range.levels.iter().rev() {
            let count = self.plan.levels[l].count;
            for at in [d.range.step, d.range.step * d.range.pieces] {
                if inside < at && at < inside * count {
                    if at % inside != 0 || !(inside * count).is_multiple_of(at) {
                        let name = &self.plan.levels[l].name;
                        let message = format!("{} pieces of {axis} do not fit {}: the {count} {name} would have to be cut where they cannot be", d.range.pieces, quoted(levels));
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
                return self.fail(d.pos, format!("this divides {name} {count} as {} × {at}, but a line above as {} × {x}. These have no common parts", count / at, count / x), "");
            }
            if !self.cuts.iter().any(|(o, x, _)| (*o, *x) == (l, at)) {
                self.cuts.push((l, at, d.pos));
            }
        }
        Ok(())
    }
}

/// `n` layers in blocks that differ by at most one. The last block and the first ones are the small ones, because their
/// devices also have to do what comes before and after the layers.
fn even_blocks(n: usize, blocks: usize) -> Vec<usize> {
    let more = n % blocks;
    (0..blocks).map(|k| n / blocks + (k + 1 < blocks && k + 1 + more >= blocks) as usize).collect()
}

pub(super) fn times(all: &[usize]) -> String {
    all.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" × ")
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
