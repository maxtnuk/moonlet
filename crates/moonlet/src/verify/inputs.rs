use super::sizes::Sizes;
use super::{join, Checker, Rule, State};
use crate::ops::Kind;
use crate::program::inputs::Loaded;
use crate::types::{Axis, FileAxis, Layer, Name, Size, ValueName};
use crate::text::counted::counted;
use std::collections::HashMap;

impl<'a> Checker<'a> {
    /// LD1 · LD2.
    pub(super) fn load(&mut self, i: usize, got: &State) {
        let ins = &self.all[i].instr;
        let Kind::Load { source, file, .. } = ins.op.kind() else { return };
        // several entries of one input are several values
        if file.is_empty() && *source != ins.out.name {
            let detail = format!("the output has another name than the input: `{}`, and not `{source}`", ins.out.name);
            let also = if self.readers.contains_key(&ins.out.name) { format!(", and `{source}` in the lines that read `{}`", ins.out.name) } else { String::new() };
            self.bad_with(i, Rule::LD1, detail, format!("write `→ {source}`{also}"));
        }
        self.entries(i, file, got);
        if !got.partial.is_empty() || !ins.after.is_empty() {
            self.bad(i, Rule::LD2, format!("a `load` has no partial sum and no `after`: `{}`", ins.out.ty));
        }
    }

    /// LD4: what a `load` says about the axes of the file.
    fn entries(&mut self, i: usize, file: &[FileAxis], got: &State) {
        if file.is_empty() {
            return;
        }
        let name = |a: &'_ FileAxis| match a { FileAxis::All(name) | FileAxis::One { name, .. } => name.clone() };
        if let Some(k) = (0..file.len()).find(|k| file[..*k].iter().any(|a| name(a) == name(&file[*k]))) {
            self.bad(i, Rule::LD4, format!("an input has every axis once, but `{}` is there twice", name(&file[k])));
        }
        for a in file {
            let FileAxis::One { name, size, at } = a else { continue };
            let (last, what) = match at {
                Layer::Number(n) => (Some(*n), format!("there is no entry {n}")),
                // a loop without rounds is a mistake of its own, and so is a name that is not that of a loop
                Layer::Loop(l) => (self.round(l).and_then(|r| (r.first + r.count).checked_sub(1)), format!("the loop `{l}` has a round for more entries")),
            };
            if last.is_some_and(|last| last >= *size) {
                self.bad(i, Rule::LD4, format!("`{name}` has {}, counted from 0, so {what}: `{a}`", counted(*size, "entry")));
            }
            if got.axis(name).is_some() {
                self.bad(i, Rule::LD4, format!("of `{name}` one entry is read, so the output does not have this axis, found `{}`", self.all[i].instr.out.ty));
            }
        }
        let rest: Vec<&Name> = file.iter().filter_map(|a| if let FileAxis::All(name) = a { Some(name) } else { None }).collect();
        if !got.axes.iter().map(|a| &a.name).filter(|n| !file.iter().any(|a| matches!(a, FileAxis::One { name, .. } if name == *n))).eq(rest.iter().copied()) {
            self.bad(i, Rule::LD4, format!("the output must have the other axes of the file in their order, `{{{}}}`, found `{}`", join(&rest), self.all[i].instr.out.ty));
        }
    }

    /// LD5, and N2 for the axes that only a `load` names.
    pub(super) fn inputs(&mut self, sizes: &mut Sizes<'a>, inputs: &mut HashMap<&'a ValueName, (String, String)>) {
        for (i, p) in self.all.clone().into_iter().enumerate() {
            let (Kind::Load { source, file, .. }, Some(Loaded { ty, .. })) = (p.instr.op.kind(), p.instr.loaded()) else { continue };
            for a in file {
                if let FileAxis::One { name, size, .. } = a {
                    sizes.say(name, Size::Exact(*size), false, self.says(i));
                }
            }
            // the rounds of two loops with one name can read different inputs, and LD1 says it if the name of an input is wrong
            if matches!(source.layer, Some(Layer::Loop(_))) || file.is_empty() && *source != p.instr.out.name {
                continue;
            }
            let axes: Vec<_> = ty.axes.into_iter().map(|a| Axis { split: vec![], size: a.size.without_padding(), ..a }.to_string()).collect();
            let shape = format!("{{{}}} {}", axes.join(", "), ty.elem);
            let (want, at) = inputs.entry(source).or_insert_with(|| (shape.clone(), self.at(i).to_string()));
            if *want != shape {
                self.bad(i, Rule::LD5, format!("the whole input `{source}` must be as in `{at}`, `{want}`, found `{shape}`"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::System;
    use test_case::test_case;

    /// What is wrong with these lines on 2 nodes of 2 chips.
    fn wrong(lines: &str, returned: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{lines}\n  return {returned}\n");
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        r.violations.iter().map(|f| format!("{} {}", f.rule, f.detail)).collect::<Vec<_>>().join("; ")
    }

    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:4/chip} f32 ^node" => ""; "the first entry")]
    #[test_case("w[layer:4=3, h] ← ext → last : {h:4} f32 ^chip @node:1" => ""; "the last entry, with another name, on some devices")]
    #[test_case("w[h, layer:4=0] ← ext → w : {h:4} f32 ^" => ""; "the last axis")]
    #[test_case("w[layer:4=0, h, head:2=1, d] ← ext → w@0 : {h:4, d:3} f32 ^" => ""; "two entries")]
    #[test_case("w[layer:4=0] ← ext → w@0 : {} f32 ^" => ""; "nothing else")]
    #[test_case("w[layer:4=4, h] ← ext → w@4 : {h:4} f32 ^" => "LD4 `layer` has 4 entries, counted from 0, so there is no entry 4: `layer:4=4`"; "no such entry")]
    #[test_case("w[layer:4=0, h, layer:4=1] ← ext → w@0 : {h:4} f32 ^" => "LD4 an input has every axis once, but `layer` is there twice"; "an axis twice")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {layer:4, h:4} f32 ^" => "LD4 of `layer` one entry is read, so the output does not have this axis, found `{layer:4, h:4} f32 ^`"; "the output has the axis")]
    #[test_case("w[layer:4=0, h, d] ← ext → w@0 : {h:4} f32 ^" => "LD4 the output must have the other axes of the file in their order, `{h · d}`, found `{h:4} f32 ^`"; "an axis is missing")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:4, d:3} f32 ^" => "LD4 the output must have the other axes of the file in their order, `{h}`, found `{h:4, d:3} f32 ^`"; "an axis too many")]
    #[test_case("w[layer:4=0, h, d] ← ext → w@0 : {d:3, h:4} f32 ^" => "LD4 the output must have the other axes of the file in their order, `{h · d}`, found `{d:3, h:4} f32 ^`"; "another order")]
    #[test_case("w[layer:4=l, h] ← ext → w@0 : {h:4} f32 ^" => "LP2 `layer:4=l` is the entry of a round of a loop `l`, but this line is not inside of one"; "no loop")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:4▹6} f32 ^" => "L3 `h:4▹6` is not split, so it needs no padding"; "padding of an axis that is not split")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:3▹4/chip} f32 ^node" => ""; "padding")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:3▹8/chip} f32 ^node" => "L3 the padded size of `h:3▹8/chip` must be 4, the smallest multiple of 2 that fits"; "more padding than needed")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:..3▹×2/chip} f32 ^node" => ""; "padding up to a multiple")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:..3▹×4/chip} f32 ^node" => "L3 the padding of `h:..3▹×4/chip` must be to a multiple of 2, the number of its parts"; "a larger multiple than needed")]
    fn one_line(load: &str) -> String {
        wrong(&format!("  chip:ld1: load {load}"), load.split(" → ").nth(1).unwrap().split(' ').next().unwrap())
    }

    const FIRST: &str = "w[layer:4=0, h] ← ext → w@0 : {h:4} f32 ^";

    /// All lines that read an input say the same about its file.
    #[test_case(FIRST, "w[layer:4=1, h] ← ext → w@1 : {h:4/chip} f32 ^node" => ""; "divided in another way")]
    #[test_case(FIRST, "w ← ext → w : {layer:4, h:4} f32 ^" => ""; "one reads it whole")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:3} f32 ^", "w[layer:4=1, h] ← ext → w@1 : {h:3▹4/chip} f32 ^node" => ""; "one with padding")]
    #[test_case("w[layer:4=0, h] ← ext → w@0 : {h:3} f32 ^", "w[layer:4=1, h] ← ext → w@1 : {h:4/chip} f32 ^node" => "N2 `h` has the size 4 here, but 3 in `chip:ld1` (line 7); LD5 the whole input `w` must be as in `chip:ld1`, `{layer:4, h:3} f32`, found `{layer:4, h:4} f32`"; "the padded size is not that of the input")]
    #[test_case(FIRST, "v[layer:4=1, h] ← ext → v@1 : {h:4} f64 ^" => ""; "another input")]
    #[test_case(FIRST, "w[layer:5=1, h] ← ext → w@1 : {h:4} f32 ^" => "N2 `layer` has the size 5 here, but 4 in `chip:ld1` (line 7); LD5 the whole input `w` must be as in `chip:ld1`, `{layer:4, h:4} f32`, found `{layer:5, h:4} f32`"; "another size")]
    #[test_case(FIRST, "w ← ext → w : {h:4, layer:4} f32 ^" => "LD5 the whole input `w` must be as in `chip:ld1`, `{layer:4, h:4} f32`, found `{h:4, layer:4} f32`"; "another order")]
    #[test_case(FIRST, "w[h, layer:4=1] ← ext → w@1 : {h:4} f32 ^" => "LD5 the whole input `w` must be as in `chip:ld1`, `{layer:4, h:4} f32`, found `{h:4, layer:4} f32`"; "another order of entries")]
    #[test_case(FIRST, "w[layer:4=1, h] ← ext → w@1 : {h:4} f64 ^" => "LD5 the whole input `w` must be as in `chip:ld1`, `{layer:4, h:4} f32`, found `{layer:4, h:4} f64`"; "another element type")]
    #[test_case(FIRST, "v ← ext → v : {layer:5} f32 ^" => "N2 `layer` has the size 5 here, but 4 in `chip:ld1` (line 7)"; "the size of an axis in another value")]
    fn two_lines(first: &str, second: &str) -> String {
        let made = |load: &str| load.split(" → ").nth(1).unwrap().split(' ').next().unwrap().to_string();
        wrong(&format!("  chip:ld1: load {first}\n  chip:ld2: load {second}"), &format!("{}, {}", made(first), made(second)))
    }

    /// The loop goes through rounds of 4 entries.
    #[test_case("l:4", "l", "w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => ""; "all")]
    #[test_case("l:2..3", "l", "w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => ""; "the last ones")]
    #[test_case("l:3", "l", "w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => ""; "fewer rounds")]
    #[test_case("l:4", "l", "w[layer:4=2, h] ← ext → w@l : {h:4} f32 ^" => ""; "the same entry in every round")]
    #[test_case("l:5", "l", "w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => "LD4 `layer` has 4 entries, counted from 0, so the loop `l` has a round for more entries: `layer:4=l`"; "more rounds")]
    #[test_case("l:2..4", "l", "w[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => "LD4 `layer` has 4 entries, counted from 0, so the loop `l` has a round for more entries: `layer:4=l`"; "rounds beyond the end")]
    #[test_case("l:4", "l", "w[layer:4=m, h] ← ext → w@l : {h:4} f32 ^" => "LP2 `layer:4=m` is the entry of a round of a loop `m`, but this line is not inside of one"; "another loop")]
    #[test_case("l:4", "l", "w@m[layer:4=l, h] ← ext → w@l : {h:4} f32 ^" => "LP2 `@m` is the round of a loop `m`, but this line is not inside of one"; "an input of another loop")]
    fn in_a_loop(rounds: &str, name: &str, load: &str) -> String {
        wrong(&format!("  chip:ld1: load x ← ext → x : {{h:4}} f32 ^\n  chip:lp1: loop {rounds} carry c=x → y : {{h:4}} f32 ^  after(chip:ld1)\n    chip:ld2@{name}: load {load}\n    chip:e1@{name}: mul c[h], w@{name}[h] → n@{name} : {{h:4}} f32 ^  after(chip:ld2@{name})\n    yield n@{name}"), "y")
    }

    /// LP7: each round reads another entry, so its piece is not one of the pieces of one value.
    #[test]
    fn pieces_of_an_entry() {
        let found = wrong("  chip:lp1: loop l:2 → y : {h:4} f32 ^\n    chip:ld1@l: load w[layer:2=l, h] ← ext → w@l : {h:4/l} f32 ^\n    yield w@l", "y");
        assert!(found.starts_with("LP7 every round of `l` takes another piece of `w`, but `w` is another value in every one of them"), "{found}");
    }
}
