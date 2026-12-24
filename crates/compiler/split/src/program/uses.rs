//! What a program reads, and until when it needs its values.

use super::DeviceProgram;
use moonlet::ops::Kind;
use moonlet::{Instr, Name, Type, Value, ValueName};
use std::collections::HashMap;

impl DeviceProgram {
    /// The inputs that it reads: the place of the `load` in its steps, the name of the input (see [`DeviceProgram::input_name`]), and the type. A `load` in a
    /// loop has the place of the loop, and is there once for every input that its rounds read.
    pub fn loads(&self) -> Vec<(usize, String, &Type)> {
        fn add<'a>(i: &'a Instr, rounds: &[(&Name, usize)], found: &mut Vec<(ValueName, &'a Type)>) {
            match i.op.kind() {
                Kind::Load { source: v, .. } => {
                    let v = v.in_rounds(|name| rounds.iter().find(|r| r.0 == name).map(|r| r.1));
                    if !found.iter().any(|f| f.0 == v) {
                        found.push((v, &i.out.ty));
                    }
                }
                Kind::Loop { rounds: r, .. } => {
                    for number in r.first..r.first + r.count {
                        let rounds = [rounds, &[(&r.name, number)]].concat();
                        i.bodies.iter().flat_map(|b| &b.lines).for_each(|p| add(&p.instr, &rounds, found));
                    }
                }
                _ => {}
            }
        }
        let mut all = vec![];
        for (k, s) in self.steps.iter().enumerate() {
            let mut found = vec![];
            if s.placed.every().iter().any(|p| matches!(p.instr.op.kind(), Kind::Load { .. })) {
                add(&s.placed.instr, &[], &mut found);
            }
            all.extend(found.into_iter().map(|(v, ty)| (k, self.input_name(&v), ty)));
        }
        all
    }

    /// What the `pad` lines after the `load` in step `load` make of the input, one after the other. Empty if anything else reads the input, or has its
    /// size only when the program runs: then the last of these values cannot stand for it.
    pub fn padded(&self, load: usize) -> Vec<&Value> {
        let mut all = vec![];
        let mut v = &self.steps[load].placed.instr.out;
        loop {
            let mut readers = self.steps.iter().filter(|s| s.reads().contains(&&v.name));
            match (readers.next(), readers.next()) {
                (Some(s), None) if s.placed.instr.op.mnemonic() == "pad" && !self.returns.contains(&v.name) => v = &s.placed.instr.out,
                _ => break,
            }
            all.push(v);
        }
        if all.last().is_some_and(|v| v.ty.axes.iter().any(|a| a.size.bound().is_some())) { vec![] } else { all }
    }

    /// The name of an input as a file without its ending: `W`, or `train/W` in a program with the name `train`. So the inputs of a
    /// named program are in a folder of their own.
    pub fn input_name(&self, source: &ValueName) -> String {
        self.section.as_ref().map_or(source.to_string(), |name| format!("{name}/{source}"))
    }

    /// For every value, the number of the last line that uses it on this device: the line that makes it if nothing reads it, and
    /// a line after the end for the returned values.
    pub fn last_uses(&self) -> HashMap<&ValueName, usize> {
        let mut last = HashMap::new();
        for (k, s) in self.steps.iter().enumerate() {
            // the output of a line of another program is not on this device, and its name can mean something else here
            let own = s.placed.instr.outs().map(|o| &o.name).filter(|_| s.section == self.section);
            last.extend(s.reads().into_iter().chain(own).map(|v| (v, k)));
        }
        last.extend(self.returns.iter().map(|v| (v, self.steps.len())));
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn values_are_dropped_after_their_last_use() {
        let files = crate::split(include_str!("../../../../../examples/matmul-2-chips.system.moonlet")).unwrap();
        let p = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        let mut last: Vec<_> = p.last_uses().into_iter().map(|(v, k)| (v.to_string(), k)).collect();
        last.sort();
        let want = [("W", 2), ("x", 2), ("y", 4), ("y.p", 3)];
        assert_eq!(last, want.map(|(v, k)| (v.to_string(), k)));
    }
    /// What the other program calls a value that is moved there is no value of this one.
    #[test]
    fn a_value_that_goes_away() {
        let text = include_str!("../../../../../examples/prep-2-chips.system.moonlet").replace("from=prep → x :", "from=prep → h :").replace("matmul x[tok, hidden/chip]", "matmul h[tok, hidden/chip]");
        let p = DeviceProgram::parse("p1.prog", &crate::split(&text).unwrap()["p1.prog"]).unwrap();
        let mut last: Vec<_> = p.last_uses().into_iter().map(|(v, k)| format!("{v} {k}")).collect();
        last.sort();
        assert_eq!(last, ["P 2", "raw 2", "x 3"]);
    }

    /// A loop reads `w@i` once for every round, and `x` once for all of them. The first round here is 1.
    #[test_case(None => vec!["0 x", "1 w@1", "1 x", "1 w@2"]; "no name")]
    #[test_case(Some("train") => vec!["0 train/x", "1 train/w@1", "1 train/x", "1 train/w@2"]; "a program with a name")]
    fn inputs_of_a_loop(name: Option<&str>) -> Vec<String> {
        let lines = "  chip:ld1: load x ← ext → x : {a:2} f64 ^\n  chip:lp1: loop i:1..2 carry s=x → y : {a:2} f64 ^  after(chip:ld1)\n    chip:ld2: load w@i ← ext → w : {a:2} f64 ^\n    chip:ld3: load x ← ext → u : {a:2} f64 ^\n    chip:e1: add s[a], w[a] → n : {a:2} f64 ^  after(chip:ld2)\n    yield n\n  return y";
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 1\n\nprogram\n{lines}\n");
        let mut p = DeviceProgram::parse("t", &text).unwrap();
        p.section = name.map(|n| Name::new(n).unwrap());
        p.loads().into_iter().map(|(k, input, _)| format!("{k} {input}")).collect()
    }

    /// The values that `pad` makes of `x`.
    #[test_case("", "x.g" => vec!["x.p", "x.g"]; "two axes")]
    #[test_case("  chip:e1: silu x.p[a/chip, b] → z : {a:3▹4/chip, b:5} f32  after(chip:pd1)\n", "x.g, z" => vec!["x.p"]; "something else reads the first")]
    #[test_case("  chip:e1: silu x[a, b] → z : {a:3, b:5} f32 ^  after(chip:ld1)\n", "x.g, z" => Vec::<&str>::new(); "something else reads the input")]
    #[test_case("", "x.g, x.p" => vec!["x.p"]; "the first is returned")]
    #[test_case("", "x.g, x" => Vec::<&str>::new(); "the input is returned")]
    fn what_padding_makes_of_an_input(line: &str, returned: &str) -> Vec<String> {
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:3, b:5}} f32 ^\n  chip:pd1: pad x axis=a 3→4 → x.p : {{a:3▹4/chip, b:5}} f32  after(chip:ld1)\n{line}  chip:pd2: pad x.p axis=b 5→6 → x.g : {{a:3▹4/chip, b:5▹6}} f32  after(chip:pd1)\n  return {returned}\n");
        let p = DeviceProgram::parse("t", &text).unwrap();
        p.padded(0).iter().map(|v| v.name.to_string()).collect()
    }

    /// Its padding depends on the size that a run has.
    #[test]
    fn padding_of_an_axis_with_a_bound() {
        let text = "moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {a:..3} f32 ^\n  chip:pd1: pad x axis=a ..3→×2 → x.p : {a:..3▹×2/chip} f32  after(chip:ld1)\n  return x.p\n";
        assert!(DeviceProgram::parse("t", text).unwrap().padded(0).is_empty());
    }
}
