//! What the compiler makes is the same as the model, and a changed file is not, or still is.

use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_compile::{Context, Ir, Pipeline, Placement};
use moonlet_logical::Flat;
use moonlet_same::{same, Answer, Same, Trusted, Unclear};
use std::path::{Path, PathBuf};
use test_case::test_case;

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../compile/tests/systems")
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn flat(text: &str) -> Flat {
    moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap().0
}

/// The model, its function, and what the compiler makes with a placement of the compiler's tests.
fn compiled(place: &str, change: impl Fn(String) -> String, loops: bool) -> (Flat, String, System) {
    let place = read(&folder().join(format!("{place}.place.moonlet")));
    // comments name the other two
    let named = |word: &str| read(&folder().join(place.lines().find_map(|l| l.strip_prefix(word)).unwrap()));
    let model = flat(&change(named("# model: ")));
    let topology = moonlet::Topology::parse("t", &named("# topology: ")).unwrap();
    let place = Placement::parse(&place).unwrap();
    let function = place.function.to_string();
    let cx = Context { loops, ..Context::new(place, topology) };
    let Ir::System(s) = Pipeline::standard().run(&cx, model.clone(), None).unwrap().ir else { unreachable!() };
    (model, function, s)
}

/// Whether nothing says that it is the same, whether or not it is certain that it is not.
fn not_the_same(answer: &Result<Answer, Unclear>) -> bool {
    matches!(answer, Ok(Answer::Different(_)) | Err(Unclear::Unproven(_)))
}

fn answer(model: &Flat, function: &str, system: &str) -> Result<Answer, Unclear> {
    trusting(model, function, system, &[])
}

fn trusting(model: &Flat, function: &str, system: &str, trust: &[&str]) -> Result<Answer, Unclear> {
    let system = System::parse("changed", system).unwrap_or_else(|e| panic!("{e}\n{system}"));
    let broken = system.verify().unwrap().violations;
    assert!(broken.is_empty(), "this is for what check does not find: {broken:?}");
    same(model, function, &system, &Instructions::standard(), trust)
}

#[test_case("digits"; "a sum over two levels")]
#[test_case("digits-back"; "pieces that are gathered in two steps")]
#[test_case("stages"; "a sum in stages")]
#[test_case("padded"; "padding")]
#[test_case("norm"; "an instruction in parts")]
#[test_case("layers-ffn"; "layers")]
#[test_case("layers-heads"; "heads")]
#[test_case("pipeline"; "layers on different nodes")]
fn what_the_compiler_makes(place: &str) {
    for loops in [false, true] {
        let (model, f, s) = compiled(place, |m| m, loops);
        assert_eq!(same(&model, &f, &s, &Instructions::standard(), &[]), Ok(Answer::Same(Same::default())), "{s}");
    }
}

/// Every device gets a piece of the same value, only along another axis.
#[test]
fn pieces_for_each_other() {
    let model = flat("f(x : {t:4, h:4}):\n  a = softmax(x, over=h)\n  return softmax(a, over=t)\n");
    let topology = moonlet::Topology::parse("t", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let cx = Context::new(Placement::parse("place f on G:\n  chip: t\n  a → chip: h\n").unwrap(), topology);
    let Ir::System(s) = Pipeline::standard().run(&cx, model.clone(), None).unwrap().ir else { unreachable!() };
    assert!(s.to_string().contains("all_to_all a "), "{s}");
    assert_eq!(same(&model, "f", &s, &Instructions::standard(), &[]), Ok(Answer::Same(Same::default())), "{s}");
}

/// A model that returns two values, and a system that returns `all` of them.
#[test_case("y, k", None; "in the order of the model")]
#[test_case("k, y", Some("unproven: the plan returns k, which is k in the model, but the model returns y"); "in another order")]
#[test_case("y, w", Some("the plan returns w, which is w in the model, but the model returns k"); "the second is another one")]
#[test_case("y", Some("the plan returns 1 value, but the model returns 2"); "one is missing")]
#[test_case("y, k.s", None; "the second in pieces")]
fn several_results(all: &str, why: Option<&str>) {
    let model = flat("f(x : {t:8, h:4}, w : {t, h}):\n  k = x * w\n  y = silu(k)\n  return y, k\n");
    let system = format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:8, h:4}} f32 ^
  chip:ld2: load w ← ext → w : {{t:8, h:4}} f32 ^
  chip:e1: mul x[t, h/chip], w[t, h/chip] → k.s : {{t:8, h:4/chip}} f32  after(chip:ld1, chip:ld2)
  nvswitch:ag1: all_gather k.s group=chip axis=h order=[0 1] → k : {{t:8, h:4}} f32 ^  after(chip:e1)
  chip:e2: silu k[t, h] → y : {{t:8, h:4}} f32 ^  after(nvswitch:ag1)
  return {all}
");
    match (answer(&model, "f", &system), why) {
        (Err(Unclear::Unproven(d)), Some(why)) => assert_eq!(format!("unproven: {}", d.problem.message), why),
        (Ok(Answer::Same(same)), None) => assert_eq!(same.divided.iter().map(|(v, _)| v.to_string()).collect::<Vec<_>>(), if all.contains("k.s") { vec!["k.s"] } else { vec![] }),
        (Ok(Answer::Different(d)), Some(why)) => assert_eq!(d.problem.message, why),
        (found, _) => panic!("{found:?}"),
    }
}

const STACKED: &str = "layer(x : {h:4}, w : {h}):\n  return silu(x * w)\n\nf(x : {h:4}, w : {layer:3, h}):\n  x = repeat layer over layer (x ; w)\n  return x\n";

/// Three lines read one entry of `w` each, or a line in a loop does.
#[test_case(["w[layer:3=0, h]", "w[layer:3=1, h]", "w[layer:3=2, h]"], "" => ""; "the layers in their order")]
#[test_case(["w[layer:3=0, h]", "w[layer:3=2, h]", "w[layer:3=1, h]"], "" => "unproven: chip:l1: load w[layer:3=2, h] ← ext is not w@1 of the model: it has axis=layer, index=2 here and axis=layer, index=1 in the model"; "two layers in the place of each other")]
#[test_case(["w[layer:3=0, h]", "w[layer:3=0, h]", "w[layer:3=2, h]"], "" => "chip:l1: load w[layer:3=0, h] ← ext is not w@1 of the model: it has axis=layer, index=0 here and axis=layer, index=1 in the model"; "a layer twice")]
#[test_case(["w[layer:4=0, h]", "w[layer:4=1, h]", "w[layer:4=2, h]"], "" => "the plan loads w : {layer:4, h:4} f32 ^, but the model has w : {layer:3, h:4} f32"; "an input with more layers")]
#[test_case(["w[h, layer:3=0]", "w[h, layer:3=1]", "w[h, layer:3=2]"], "" => "the plan loads w : {h:4, layer:3} f32 ^, but the model has w : {layer:3, h:4} f32"; "the axes in another order")]
#[test_case([""; 3], "=l" => ""; "a loop")]
#[test_case([""; 3], "=0" => "chip:l1@1: load w[layer:3=0, h] ← ext is not w@1 of the model: it has axis=layer, index=0 here and axis=layer, index=1 in the model"; "a loop that always reads the first")]
fn entries_of_an_input(loads: [&str; 3], of_loop: &str) -> String {
    let mut lines = "  chip:ld1: load x ← ext → x : {h:4} f32 ^\n".to_string();
    if of_loop.is_empty() {
        for (l, load) in loads.iter().enumerate() {
            let (x, by) = if l == 0 { ("x".to_string(), "chip:ld1".to_string()) } else { (format!("y{}", l - 1), format!("chip:s{}", l - 1)) };
            let y = if l == 2 { "y".to_string() } else { format!("y{l}") };
            lines += &format!("  chip:l{l}: load {load} ← ext → w@{l} : {{h:4}} f32 ^\n  chip:m{l}: mul {x}[h], w@{l}[h] → t{l} : {{h:4}} f32 ^  after({by}, chip:l{l})\n  chip:s{l}: silu t{l}[h] → {y} : {{h:4}} f32 ^  after(chip:m{l})\n");
        }
    } else {
        lines += &format!("  chip:lp1: loop l:3 carry c=x → y : {{h:4}} f32 ^  after(chip:ld1)\n    chip:l1@l: load w[layer:3{of_loop}, h] ← ext → w@l : {{h:4}} f32 ^\n    chip:m1@l: mul c[h], w@l[h] → t@l : {{h:4}} f32 ^  after(chip:l1@l)\n    chip:s1@l: silu t@l[h] → n@l : {{h:4}} f32 ^  after(chip:m1@l)\n    yield n@l\n");
    }
    match answer(&flat(STACKED), "f", &over_o(&format!("program\n{lines}"))) {
        Ok(Answer::Same(_)) => String::new(),
        Ok(Answer::Different(d)) => d.problem.message,
        Err(Unclear::Unproven(d)) => format!("unproven: {}", d.problem.message),
        found => panic!("{found:?}"),
    }
}

/// `check` accepts all of them.
#[test_case("pipeline", "matmul probs@1[tok, kv, g, t], v@1[t, kv, hd]", "matmul probs@1[tok, kv, g, t], k@1[t, kv, hd]", "chip:e13@1, chip:e12@1", "chip:e13@1, chip:e11@1", "chip:m5@1", "it reads k@1 here and v@1 in the model"; "k for v")]
#[test_case("layers-ffn", "mul xn@2[tok, hidden], w1@2[hidden]", "mul xn@2[tok, hidden], w1@1[hidden]", "chip:e1@2, chip:ld1@2", "chip:e1@2, chip:ld1@1", "chip:e2@2", "it reads w1@1 here and w1@2 in the model"; "the weights of another layer")]
#[test_case("norm", "over=hidden eps=1e-5", "over=hidden eps=1e-6", "", "", "chip:e2", "it has over=hidden, eps=1e-6 here and over=hidden, eps=1e-5 in the model"; "another eps")]
#[test_case("layers-ffn", "softmax scores@0[tok, kv, g, t] over=t", "softmax scores@0[tok, kv, g, t] over=tok", "", "", "chip:e13@0", "it has over=tok here and over=t in the model"; "another axis")]
#[test_case("pipeline", "add embed[tok, hidden], o_proj@0[tok, hidden]", "add xn@0[tok, hidden], o_proj@0[tok, hidden]", "after(nvswitch:ar1, chip:m6@0)", "after(chip:e1@0, chip:m6@0)", "chip:e14@0", "unproven: it reads xn@0 here and embed in the model"; "another residual")]
#[test_case("layers-ffn", "silu gate_proj@1", "silu up_proj@1", "after(chip:m7@1)", "after(chip:m8@1)", "chip:e17@1", "it reads up_proj@1 here and gate_proj@1 in the model"; "gate and up")]
fn what_check_does_not_find(place: &str, a: &str, b: &str, after: &str, to: &str, at: &str, why: &str) {
    let (model, f, s) = compiled(place, |m| m, false);
    let old = s.to_string();
    assert!(old.contains(a) && old.contains(after), "{old}");
    // the line that is changed, and what it waits for
    let new: String = old.lines().map(|l| if l.contains(a) { l.replace(a, b).replace(after, to) } else { l.to_string() } + "\n").collect();
    let (certain, why) = why.strip_prefix("unproven: ").map_or((true, why), |why| (false, why));
    let d = match answer(&model, &f, &new) {
        Ok(Answer::Different(d)) if certain => d,
        Err(Unclear::Unproven(d)) if !certain => *d,
        found => panic!("{found:?}"),
    };
    assert_eq!(d.at.unwrap().to_string(), at);
    assert!(d.problem.message.contains(why), "{}", d.problem.message);
    assert!(d.problem.pos.byte().is_some());
}

const PRODUCT: &str = "f(x : {tok:8, h:4}, w : {h, o:4}):\n  return silu(x *[h] w)\n";

fn over_o(lines: &str) -> String {
    format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\n{lines}  return y\n")
}

const LOADS: &str = "program\n  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, o:4/chip} f32\n  chip:m1: matmul x[tok, h], w[h, o/chip] contract=h → a : {tok:8, o:4/chip} f32  after(chip:ld1, chip:ld2)\n";

/// Whoever changes a file can communicate elsewhere.
#[test_case("  chip:e1: silu a[tok, o/chip] → b : {tok:8, o:4/chip} f32  after(chip:m1)\n  nvswitch:ag1: all_gather b group=chip axis=o order=[0 1] → y : {tok:8, o:4} f32 ^  after(chip:e1)\n"; "after silu")]
#[test_case("  nvswitch:ag1: all_gather a group=chip axis=o order=[0 1] → b : {tok:8, o:4} f32 ^  after(chip:m1)\n  chip:e1: silu b[tok, o] → y : {tok:8, o:4} f32 ^  after(nvswitch:ag1)\n"; "before silu")]
fn communication_in_another_place(lines: &str) {
    assert_eq!(answer(&flat(PRODUCT), "f", &over_o(&format!("{LOADS}{lines}"))), Ok(Answer::Same(Same::default())));
}

#[test]
fn a_result_in_pieces() {
    let lines = format!("{LOADS}  chip:e1: silu a[tok, o/chip] → y : {{tok:8, o:4/chip}} f32  after(chip:m1)\n");
    let Ok(Answer::Same(same)) = answer(&flat(PRODUCT), "f", &over_o(&lines)) else { panic!("the pieces are right") };
    assert_eq!(same.divided.iter().map(|(v, ty)| format!("{v} : {ty}")).collect::<Vec<_>>(), ["y : {tok:8, o:4/chip} f32"]);
}

/// `check` finds this too, but nothing makes a caller ask it.
#[test]
fn a_result_that_is_not_added_up() {
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:8, h:4/chip} f32\n  chip:ld2: load w ← ext → w : {h:4/chip, o:4} f32\n  chip:m1: matmul x[t, h/chip], w[h/chip, o] contract=h → y : {t:8, o:4} f32 +chip  after(chip:ld1, chip:ld2)\n  return y\n";
    let system = System::parse("partial", text).unwrap();
    let Ok(Answer::Different(d)) = same(&flat("f(x : {t:8, h:4}, w : {h, o:4}):\n  return x *[h] w\n"), "f", &system, &Instructions::standard(), &[]) else { panic!("it is a part of a sum") };
    assert!(d.problem.message.ends_with("which is only a part of a sum"), "{}", d.problem.message);
}

/// The value of the model, but not in its form.
#[test_case("t:9▹10/chip" => None; "padding of the pieces")]
#[test_case("t:9▹10" => Some("the plan returns f as {t:9▹10} f32 ^, which still has its padding".into()); "padding of what is whole")]
fn a_result_with_padding(axis: &str) -> Option<String> {
    let whole = if axis.ends_with("chip") { "" } else { " ^" };
    let read = if whole.is_empty() { "t/chip" } else { "t" };
    let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:9}} f32 ^\n  chip:pd1: pad x axis=t 9→10 → x.pd : {{{axis}}} f32{whole}  after(chip:ld1)\n  chip:e1: silu x.pd[{read}] → y : {{{axis}}} f32{whole}  after(chip:pd1)\n  return y\n");
    match answer(&flat("f(x : {t:9}):\n  return silu(x)\n"), "f", &system).unwrap() {
        Answer::Same(_) => None,
        Answer::Different(d) => Some(d.problem.message),
    }
}

/// Two values of the same type, of which one is written into the table.
#[test_case("v", None; "that of the model")]
#[test_case("w", Some("it reads w here and v in the model"); "another one")]
fn rows_that_are_written(value: &str, why: Option<&str>) {
    let model = "f(c : {t:8, h:4}, i : {k:2} i32, v : {k, h}, w : {k, h}):\n  y = c[t=i <- v]\n  return y *[h] rename(w, k -> n)\n";
    let lines = format!("program\n  chip:ld1: load c ← ext → c : {{t:8, h:4/chip}} f32\n  chip:ld2: load i ← ext → i : {{k:2}} i32 ^\n  chip:ld3: load v ← ext → v : {{k:2, h:4/chip}} f32\n  chip:ld4: load w ← ext → w : {{k:2, h:4/chip}} f32
  chip:e1: update c[t, h/chip], i[k], {value}[k, h/chip] axis=t → a : {{t:8, h:4/chip}} f32  after(chip:ld1, chip:ld2, chip:ld{})\n  chip:e2: rename w[k, h/chip] k→n → n : {{n:2, h:4/chip}} f32  after(chip:ld4)
  chip:m1: matmul a[t, h/chip], n[n, h/chip] contract=h → b : {{t:8, n:2}} f32 +chip  after(chip:e1, chip:e2)\n  nvswitch:ar1: all_reduce b group=chip op=sum order=[0 1] → y : {{t:8, n:2}} f32 ^  after(chip:m1)\n", if value == "v" { 3 } else { 4 });
    match (answer(&flat(model), "f", &over_o(&lines)).unwrap(), why) {
        (Answer::Same(all), None) => assert!(all.trusted.is_empty()),
        (Answer::Different(d), Some(why)) => assert!(d.at.unwrap().to_string() == "chip:e1" && d.problem.message.contains(why), "{}", d.problem.message),
        (other, _) => panic!("{other:?}"),
    }
}

/// Several computations in one: its definition does not say what it computes, so the answer is not "different".
#[test]
fn an_instruction_that_the_model_does_not_have() {
    let lines = "op both x{*, over}, w{*, over} → {*} whole over\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, o:4} f32 ^\n  chip:b1: both x[tok, h], w[h, o] over=h → y : {tok:8, o:4} f32 ^  after(chip:ld1, chip:ld2)\n";
    let e = answer(&flat(PRODUCT), "f", &over_o(lines)).unwrap_err();
    assert_eq!(e, Unclear::Op { at: "chip:b1".into(), op: "both".into() });
}

#[test]
fn many_layers() {
    let (model, f, s) = compiled("layers-ffn", |m| m.replace("layer:3", "layer:32"), false);
    assert!(s.program.instrs.len() > 1000);
    assert_eq!(same(&model, &f, &s, &Instructions::standard(), &[]), Ok(Answer::Same(Same::default())));
}

/// Whoever changes a file does the attention of every layer with one instruction. `in_one`: what it reads in layer 1 besides the queries.
fn with_attention(in_one: [&str; 2]) -> Result<Answer, Unclear> {
    let (model, f, s) = compiled("layers-ffn", |m| m, false);
    let mut text = String::new();
    for l in s.to_string().lines() {
        match (0..3).find(|n| l.contains(&format!("chip:m5@{n}: "))) {
            Some(n) => {
                let [a, b] = if n == 1 { in_one } else { ["k", "v"] };
                let after = if a == b { format!("chip:e11@{n}") } else { format!("chip:e11@{n}, chip:e12@{n}") };
                text += &format!("  chip:m5@{n}: attention q_rope@{n}[tok, kv, g, hd], {a}@{n}[t, kv, hd], {b}@{n}[t, kv, hd] d=hd past=t → attn@{n} : {{tok:4, kv:8, g:4, hd:4}} f32 ^  after(chip:e6@{n}, {after})\n");
            }
            // its first two lines
            None if ["scores@", "probs@"].iter().any(|v| l.contains(&format!("→ {v}"))) => {}
            None if l == "program" => text += "op attention q{*, d}, k{*, past, d}, v{*, past, d} → {*, d} whole d, whole past\n\nprogram\n",
            None => text += &format!("{l}\n"),
        }
    }
    trusting(&model, &f, &text, &["attention"])
}

const ATTENTION: &str = "attention(q, k, v):\n  return softmax(q *[hd] k, over=t) *[t] v\n";

#[test]
fn an_instruction_on_trust() {
    let Answer::Same(Same { trusted: all, .. }) = with_attention(["k", "v"]).unwrap() else { panic!("different") };
    let [Trusted { op, first, lines, function }] = &all[..] else { panic!("{all:?}") };
    assert_eq!((op.as_str(), first.to_string().as_str(), *lines, function.as_str()), ("attention", "chip:m5@0", 3, ATTENTION));
}

/// Its result has the right name, but the model needs something else for that.
#[test]
fn an_instruction_on_trust_that_reads_too_little() {
    let Ok(Answer::Different(d)) = with_attention(["k", "k"]) else { panic!("not found") };
    assert_eq!(d.at.unwrap().to_string(), "chip:m5@1");
    assert!(d.problem.message.ends_with("is taken for attn@1 of the model, but does not read v@1, from which this is computed"), "{}", d.problem.message);
}

/// `k` and `v` have the same type, and one kernel cannot do both.
#[test]
fn an_instruction_on_trust_with_two_meanings() {
    let e = with_attention(["v", "k"]).unwrap_err();
    let Unclear::TwoMeanings { first, one, second, other, .. } = e else { panic!("{e}") };
    assert_eq!((first.as_str(), one.as_str(), second.as_str()), ("chip:m5@0", ATTENTION, "chip:m5@1"));
    assert_eq!(other, "attention(q, k, v):\n  return softmax(q *[hd] v, over=t) *[t] k\n");
}

/// `a` has the axes of the kernel and not those of the model. So nothing is known of the kernel but that it reads all inputs.
#[test]
fn an_instruction_on_trust_that_makes_something_else() {
    let model = flat("f(x : {tok:8, h:4}, w : {h, o:4}):\n  a = x *[h] w\n  return amax(a, over=tok)\n");
    let lines = "op both x{*, over}, w{*, over} → {*} whole over\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^\n  chip:ld2: load w ← ext → w : {h:4, o:4} f32 ^\n  chip:e1: amax x[tok, h] over=tok → z : {h:4} f32 ^  after(chip:ld1)\n  chip:b1: both z[h], w[h, o] over=h → a : {o:4} f32 ^  after(chip:e1, chip:ld2)\n  chip:e2: silu a[o] → y : {o:4} f32 ^  after(chip:b1)\n";
    assert!(matches!(trusting(&model, "f", &over_o(lines), &["both"]), Err(Unclear::Unproven(_))), "{:?}", trusting(&model, "f", &over_o(lines), &["both"]));
}

/// The first result is only written in another way, and the second reads another input.
#[test_case("k", false; "the first can be right")]
#[test_case("x", true; "the second is wrong")]
fn one_of_two_results(second: &str, certain: bool) {
    let model = flat("f(x : {t:8}, w : {t}):\n  return x + (x + w), x * w\n");
    let lines = "program\n  chip:ld1: load x ← ext → x : {t:8} f32 ^\n  chip:ld2: load w ← ext → w : {t:8} f32 ^\n  chip:e1: add x[t], x[t] → d : {t:8} f32 ^  after(chip:ld1)\n  chip:e2: add d[t], w[t] → y : {t:8} f32 ^  after(chip:e1, chip:ld2)\n  chip:e3: mul x[t], w[t] → k : {t:8} f32 ^  after(chip:ld1, chip:ld2)\n";
    let text = over_o(lines).replace("return y", &format!("return y, {second}"));
    let found = answer(&model, "f", &text);
    assert_eq!((matches!(found, Ok(Answer::Different(_))), not_the_same(&found)), (certain, true), "{found:?}");
}

/// Two types of one result are a difference, whatever the numbers are.
#[test]
fn a_result_of_another_type() {
    let model = flat("f(x : {t:8}):\n  return silu(x) + x\n");
    let lines = "program\n  chip:ld1: load x ← ext → x : {t:8} f32 ^\n  chip:e1: silu x[t] → s : {t:8} f32 ^  after(chip:ld1)\n  chip:e2: add s[t], x[t] → z : {t:8} f32 ^  after(chip:ld1, chip:e1)\n  chip:e3: convert z[t] → y : {t:8} f64 ^  after(chip:e2)\n";
    let Ok(Answer::Different(d)) = answer(&model, "f", &over_o(lines)) else { panic!("it is f64") };
    assert_eq!(d.problem.help, ["the result is f64 here and f32 in the model".into()]);
}

/// Only what the comparison knows nothing of can be taken on trust, and a wrong name is not passed over.
#[test_case("matmul" => Unclear::Compared { op: "matmul".into() }; "a core instruction")]
#[test_case("silu" => Unclear::Compared { op: "silu".into() }; "one of the model")]
#[test_case("attn" => Unclear::NoLine { op: "attn".into() }; "one that is not there")]
fn what_cannot_be_on_trust(name: &str) -> Unclear {
    let (model, f, s) = compiled("layers-ffn", |m| m, false);
    same(&model, &f, &s, &Instructions::standard(), &[name]).unwrap_err()
}

/// The name of its result says which value it is taken for.
#[test_case("a", ""; "that of the model")]
#[test_case("c", "chip:b1: both makes c, but the model has no value with this name that it could be taken for"; "another")]
fn the_name_of_a_result_on_trust(name: &str, want: &str) {
    let model = flat("f(x : {tok:8, h:4}, w : {h, o:4}):\n  a = x *[h] w\n  return silu(a)\n");
    let lines = format!("op both x{{*, over}}, w{{*, over}} → {{*}} whole over\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:8, h:4}} f32 ^\n  chip:ld2: load w ← ext → w : {{h:4, o:4}} f32 ^\n  chip:b1: both x[tok, h], w[h, o] over=h → {name} : {{tok:8, o:4}} f32 ^  after(chip:ld1, chip:ld2)\n  chip:e1: silu {name}[tok, o] → y : {{tok:8, o:4}} f32 ^  after(chip:b1)\n");
    match trusting(&model, "f", &over_o(&lines), &["both"]) {
        Ok(Answer::Same(all)) => assert_eq!((all.trusted[0].function.as_str(), want), ("both(x, w):\n  return x *[h] w\n", "")),
        Ok(Answer::Different(d)) => panic!("{}", d.problem.message),
        Err(e) => assert_eq!(e.to_string(), want),
    }
}

const PARTS: &str = "f(x : {t:4, h:8}, y : {t, k:4}):\n  a, b = cut(x, h -> p:4, q)\n  return join(silu(a), b, y, p, q, k -> all)\n";

/// Parts of one size can be taken for each other, and no rule of the IR sees that.
#[test_case(""; "on one device")]
#[test_case("  chip: t\n"; "another axis is divided")]
#[test_case("  chip: h\n"; "the axis is gathered first")]
fn parts_of_an_axis(lines: &str) {
    let model = flat(PARTS);
    let place = Placement::parse(&format!("place f on G:\n{lines}")).unwrap();
    let topology = moonlet::Topology::parse("G", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let Ir::System(s) = Pipeline::standard().run(&Context::new(place, topology), model.clone(), None).unwrap().ir else { unreachable!() };
    let text = s.to_string();
    assert_eq!(answer(&model, "f", &text), Ok(Answer::Same(Same::default())), "{text}");
    let changed = text.replace("q:4 from=4", "q:4 from=0");
    assert_ne!(changed, text);
    assert!(not_the_same(&answer(&model, "f", &changed)), "{changed}");
}

/// Two values of one shape in the other order.
#[test]
fn joined_in_another_order() {
    let of = |values: &str| flat(&format!("f(x : {{t:4, h:4}}, y : {{t, h}}):\n  return join({values}, h, h -> all)\n"));
    let topology = moonlet::Topology::parse("G", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let Ir::System(s) = Pipeline::standard().run(&Context::new(Placement::parse("place f on G:\n").unwrap(), topology), of("x, y"), None).unwrap().ir else { unreachable!() };
    assert!(matches!(answer(&of("x, y"), "f", &s.to_string()).unwrap(), Answer::Same(_)));
    assert!(not_the_same(&answer(&of("y, x"), "f", &s.to_string())));
}

/// The model counts from the end and the IR from the start, also for a layer.
#[test_case(false; "written out")]
#[test_case(true; "in a loop")]
fn the_last_entry(loops: bool) {
    let model = flat("g(x, w):\n  return x * w[k=-1]\n\nf(x : {t:4, h:8}, w : {n:3, k:2, h}, v : {m:3, h}):\n  y = repeat g over n (x ; w)\n  return y[t=-1] * v[m=-1]\n");
    let topology = moonlet::Topology::parse("G", "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    let cx = Context { loops, ..Context::new(Placement::parse("place f on G:\n  chip: t\n").unwrap(), topology) };
    let Ir::System(s) = Pipeline::standard().run(&cx, model.clone(), None).unwrap().ir else { unreachable!() };
    let text = s.to_string();
    assert_eq!(text.contains(": loop "), loops, "{text}");
    assert!(matches!(answer(&model, "f", &text).unwrap(), Answer::Same(_)), "{text}");
    let changed = text.replace("axis=t index=3", "axis=t index=2");
    assert_ne!(changed, text);
    assert!(not_the_same(&answer(&model, "f", &changed)), "{changed}");
}
