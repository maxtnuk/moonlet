use super::DeviceProgram;
use moonlet::ops::Kind;
use moonlet::{Instr, Name, Type, Value, ValueName};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reads {
    /// The number of the step that is the `load`, or the loop around it.
    pub step: usize,
    /// As [`DeviceProgram::input_name`] says it.
    pub input: String,
    /// The type of the whole input. It is divided as the value is that the line makes.
    pub ty: Type,
    /// (number of an axis, the only entry that is read of it). See [`moonlet::at_entry`].
    pub entry: Vec<(usize, usize)>,
}

impl DeviceProgram {
    /// A `load` in a loop is there once for every input, or entry of one, that its rounds read.
    pub fn loads(&self) -> Vec<Reads> {
        type Found = Vec<(ValueName, Type, Vec<(usize, usize)>)>;
        fn add(i: &Instr, rounds: &[(&Name, usize)], found: &mut Found) {
            match i.op.kind() {
                Kind::Load { source: v, .. } => {
                    let number = |name: &Name| rounds.iter().find(|r| r.0 == name).map(|r| r.1);
                    let (v, read) = (v.in_rounds(number), i.loaded().expect("it is a load").in_rounds(number));
                    // the verifier has seen that every loop is there
                    let entry = read.numbers().unwrap_or_default();
                    if !found.iter().any(|f| f.0 == v && f.2 == entry) {
                        found.push((v, read.ty, entry));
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
            all.extend(found.into_iter().map(|(v, ty, entry)| Reads { step: k, input: self.input_name(&v), ty, entry }));
        }
        all
    }

    /// The values that `pad` makes of the input of the step `load`, one after the other. Empty if anything else reads the input, or if its size is
    /// known only when the program runs: then the last of these values cannot stand for it.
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

    /// The whole input as the program has it, if that is with padding: after the `load` itself, or after the `pad` lines that follow it. `None` if its size is
    /// known only when the program runs.
    pub fn padded_input(&self, r: &Reads) -> Option<Type> {
        // the step of a `load` in a loop is the loop, which loads nothing itself
        let later = self.padded(r.step).pop().and_then(|v| self.steps[r.step].placed.instr.loaded_as(&v.ty));
        let ty = later.map_or_else(|| r.ty.clone(), |l| l.ty);
        (ty.is_padded() && ty.axes.iter().all(|a| a.size.bound().is_none())).then_some(ty)
    }

    /// The inputs that have padding in the program, with the type that they have there. What is given for them can have this padding already.
    pub fn padded_inputs(&self) -> impl Iterator<Item = (String, Type)> {
        self.loads().into_iter().filter_map(|r| {
            let ty = self.padded_input(&r)?;
            Some((r.input, ty))
        })
    }

    /// `W`, or `train/W` in a program with the name `train`, so the inputs of a named program are in a folder of their own.
    pub fn input_name(&self, source: &ValueName) -> String {
        self.section.as_ref().map_or(source.to_string(), |name| format!("{name}/{source}"))
    }

    /// The last line that reads each value. For a value that nothing reads, the line that makes it; for a returned one, a line after the end.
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
        let lines = r#"  chip:ld1: load x ← ext → x : {a:2} f64 ^
  chip:lp1: loop i:1..2 carry s=x → y : {a:2} f64 ^  after(chip:ld1)
    chip:ld2: load w@i ← ext → w : {a:2} f64 ^
    chip:ld3: load x ← ext → u : {a:2} f64 ^
    chip:e1: add s[a], w[a] → n : {a:2} f64 ^  after(chip:ld2)
    yield n
  return y"#;
        let text = format!(r#"moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 1

program
{lines}
"#);
        let mut p = DeviceProgram::parse("t", &text).unwrap();
        p.section = name.map(|n| Name::new(n).unwrap());
        p.loads().into_iter().map(|r| format!("{} {}", r.step, r.input)).collect()
    }

    /// A line in a loop reads another entry in every round, and one line reads the first of them once more.
    #[test]
    fn entries_of_an_input() {
        let lines = r#"  chip:ld1: load w[h, layer:4=1] ← ext → first : {h:3} f64 ^
  chip:pd1: pad first axis=h 3→4 → first.p : {h:3▹4/chip} f64  after(chip:ld1)
  chip:lp1: loop i:1..2 carry s=x → y : {h:3} f64 ^  after(chip:ld2)
    chip:ld3: load w[h, layer:4=i] ← ext → w : {h:3} f64 ^
    chip:e1: add s[h], w[h] → n : {h:3} f64 ^  after(chip:ld3)
    yield n
  chip:ld2: load x ← ext → x : {h:3} f64 ^
  return y, first.p"#;
        let text = format!(r#"moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2

program
{}
"#, in_order(lines));
        let p = DeviceProgram::parse("t", &text).unwrap();
        let all: Vec<_> = p.loads().into_iter().filter(|r| r.input == "w").collect();
        assert_eq!(all.iter().map(|r| r.entry.clone()).collect::<Vec<_>>(), [[(1, 1)], [(1, 1)], [(1, 2)]]);
        assert!(all.iter().all(|r| r.ty.to_string() == "{h:3, layer:4} f64 ^"));
        assert_eq!(p.padded_input(&all[0]).unwrap().to_string(), "{h:3▹4/chip, layer:4} f64");
    }

    const READ_IN_A_LOOP: &str = r#"  chip:ld2: load z ← ext → z : {b:3▹4/chip} f32
  chip:lp1: loop i:2 carry s=z → y : {b:3▹4/chip} f32  after(chip:ld2)
    chip:ld1: load x[a:2=i, b] ← ext → p : {b:3▹4/chip} f32
    chip:e1: add s[b/chip], p[b/chip] → n : {b:3▹4/chip} f32  after(chip:ld1)
    yield n
  return y"#;

    /// The padding can be that of the `load`, also in a loop.
    #[test_case("  chip:ld1: load x ← ext → x : {a:3▹4/chip, b:5} f32\n  return x" => "{a:3▹4/chip, b:5} f32"; "of the load")]
    #[test_case("  chip:ld1: load x ← ext → x : {a:3▹4/chip, b:5} f32\n  chip:pd1: pad x axis=b 5→6 → y : {a:3▹4/chip, b:5▹6} f32  after(chip:ld1)\n  return y" => "{a:3▹4/chip, b:5▹6} f32"; "of the load and of a line")]
    #[test_case("  chip:ld1: load x ← ext → x : {a:4/chip, b:5} f32\n  return x" => "none"; "without")]
    #[test_case("  chip:ld1: load x ← ext → x : {a:..3▹×2/chip} f32\n  return x" => "none"; "a size that a run has")]
    #[test_case(READ_IN_A_LOOP => "{a:2, b:3▹4/chip} f32"; "in a loop")]
    fn padding_of_an_input(lines: &str) -> String {
        let text = format!(r#"moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2

program
{lines}
"#);
        let p = DeviceProgram::parse("t", &text).unwrap();
        let read = p.loads().into_iter().find(|r| r.input == "x").unwrap();
        p.padded_input(&read).map_or("none".to_string(), |ty| ty.to_string())
    }

    /// Puts the line `chip:ld2` before the loop, which waits for it.
    fn in_order(lines: &str) -> String {
        let (loads, rest): (Vec<_>, Vec<_>) = lines.lines().partition(|l| l.starts_with("  chip:ld2"));
        let at = rest.iter().position(|l| l.contains("loop")).unwrap();
        [&rest[..at], &loads, &rest[at..]].concat().join("\n")
    }

    /// The values that `pad` makes of `x`.
    #[test_case("", "x.g" => vec!["x.p", "x.g"]; "two axes")]
    #[test_case("  chip:e1: silu x.p[a/chip, b] → z : {a:3▹4/chip, b:5} f32  after(chip:pd1)\n", "x.g, z" => vec!["x.p"]; "something else reads the first")]
    #[test_case("  chip:e1: silu x[a, b] → z : {a:3, b:5} f32 ^  after(chip:ld1)\n", "x.g, z" => Vec::<&str>::new(); "something else reads the input")]
    #[test_case("", "x.g, x.p" => vec!["x.p"]; "the first is returned")]
    #[test_case("", "x.g, x" => Vec::<&str>::new(); "the input is returned")]
    fn what_padding_makes_of_an_input(line: &str, returned: &str) -> Vec<String> {
        let text = format!(r#"moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2

program
  chip:ld1: load x ← ext → x : {{a:3, b:5}} f32 ^
  chip:pd1: pad x axis=a 3→4 → x.p : {{a:3▹4/chip, b:5}} f32  after(chip:ld1)
{line}  chip:pd2: pad x.p axis=b 5→6 → x.g : {{a:3▹4/chip, b:5▹6}} f32  after(chip:pd1)
  return {returned}
"#);
        let p = DeviceProgram::parse("t", &text).unwrap();
        p.padded(0).iter().map(|v| v.name.to_string()).collect()
    }

    /// The padding of an axis with a bound depends on the size that a run has.
    #[test]
    fn padding_of_an_axis_with_a_bound() {
        let text = r#"moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2

program
  chip:ld1: load x ← ext → x : {a:..3} f32 ^
  chip:pd1: pad x axis=a ..3→×2 → x.p : {a:..3▹×2/chip} f32  after(chip:ld1)
  return x.p
"#;
        assert!(DeviceProgram::parse("t", text).unwrap().padded(0).is_empty());
    }
}
