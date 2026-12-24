//! Loops that count their rounds: each reads its own entry of a table, and all of them make one tensor. What is wrong in one is not
//! found by `moonlet check`, because the types say nothing about which entry a round reads.

use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_same::{same, Answer, Unclear};
use test_case::test_case;

fn answer(model: &str, lines: &str) -> Result<Answer, Unclear> {
    let model = moonlet_logical::flatten(&model.parse().unwrap(), Default::default()).unwrap().0;
    let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{lines}");
    let system = System::parse("s", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let broken = system.verify().unwrap().violations;
    assert!(broken.is_empty(), "this is for what check does not find: {broken:?}");
    same(&model, "f", &system, &Instructions::standard(), &[])
}

/// The message if it is not the same.
fn found(model: &str, lines: &str) -> String {
    match answer(model, lines) {
        Ok(Answer::Same(_)) => String::new(),
        Ok(Answer::Different(d)) => format!("{}{}", d.at.map_or(String::new(), |at| format!("{at} | ")), d.problem.message),
        Err(Unclear::Unproven(d)) => format!("unproven: {}{}", d.at.map_or(String::new(), |at| format!("{at} | ")), d.problem.message),
        Err(why) => format!("unclear: {why}"),
    }
}

/// `text` with the first of each pair replaced by the second.
fn changed(text: &str, all: &[(&str, &str)]) -> String {
    all.iter().fold(text.to_string(), |t, (a, b)| {
        assert!(t.contains(a), "{a} is not in\n{t}");
        t.replace(a, b)
    })
}

/// The square table `x` can be read along both axes. Both results of a round have one type.
const MODEL: &str = "\
g(s, x, w):
  s = s * w + x
  return s, silu(s), exp(s)

f(x : {tok:3, u:3}, w : {tok, u}, s : {u}):
  last, a, b = repeat g over tok (s ; x * 1, w * 1)
  return last, a, b
";

const SYSTEM: &str = "  \
  chip:ld1: load x ← ext → x : {tok:3, u:3} f32 ^
  chip:ld2: load w ← ext → w : {tok:3, u:3} f32 ^
  chip:ld3: load s ← ext → s : {u:3} f32 ^
  chip:e1: scale x[tok, u] by=1 → x1 : {tok:3, u:3} f32 ^  after(chip:ld1)
  chip:e2: scale w[tok, u] by=1 → w1 : {tok:3, u:3} f32 ^  after(chip:ld2)
  chip:e3: position axis=tok → p : {tok:3} i32 ^
  chip:e4: scale p[tok] by=0 → z : {tok:3} i32 ^  after(chip:e3)
  chip:e5: offset z[tok] by=1 → i : {tok:3} i32 ^  after(chip:e4)
  chip:e6: convert i[tok] → one : {tok:3} f32 ^  after(chip:e5)
  chip:e7: select p[tok] axis=tok index=0 → n0 : {} i32 ^  after(chip:e3)
  chip:lp1: loop l:3 carry c=s, n=n0 → last : {u:3} f32 ^, end : {} i32 ^, a : {tok:3, u:3} f32 ^, b : {tok:3, u:3} f32 ^  after(chip:ld3, chip:e1, chip:e2, chip:e6, chip:e7)
    chip:b1: lookup x1[tok, u], n[] axis=tok → xl : {u:3} f32 ^
    chip:b2: lookup w1[tok, u], n[] axis=tok → wl : {u:3} f32 ^
    chip:b3: mul c[u], wl[u] → d : {u:3} f32 ^  after(chip:b2)
    chip:b4: add d[u], xl[u] → t : {u:3} f32 ^  after(chip:b1, chip:b3)
    chip:b5: silu t[u] → r : {u:3} f32 ^  after(chip:b4)
    chip:b6: exp t[u] → q : {u:3} f32 ^  after(chip:b4)
    chip:b7: mul one[tok/l], r[u] → r.l : {tok:3/l, u:3} f32 ^chip  after(chip:b5)
    chip:b8: mul one[tok/l], q[u] → q.l : {tok:3/l, u:3} f32 ^chip  after(chip:b6)
    chip:b9: offset n[] by=1 → n2 : {} i32 ^
    yield t, n2, r.l, q.l
  return last, a, b
";

#[test]
fn a_loop_that_counts() {
    assert_eq!(found(MODEL, SYSTEM), "");
}

/// Other ways to write the same.
#[test_case(&[("select p[tok]", "select z[tok]"), ("chip:e3)\n  chip:lp1", "chip:e4)\n  chip:lp1")]; "another way to begin at 0")]
#[test_case(&[("index=0", "index=2"), ("  chip:lp1", "  chip:e8: offset n2[] by=-2 → n0 : {} i32 ^  after(chip:e7)\n  chip:lp1"), ("index=2 → n0", "index=2 → n2"), ("chip:e6, chip:e7)", "chip:e6, chip:e8)"), ("by=1 → n2 :", "by=1 → m :"), ("yield t, n2", "yield t, m")]; "the first number is computed")]
#[test_case(&[(" n[]", " t@l[]"), ("n=n0", "t@l=n0")]; "names that differ only in the round")]
fn also_right(all: &[(&str, &str)]) {
    assert_eq!(found(MODEL, &changed(SYSTEM, all)), "");
}

#[test_case(&[("n[] by=1", "n[] by=2")], "it reads last_mul_l2_2 here"; "the number grows by 2")]
#[test_case(&[("index=0", "index=1")], "it reads last_mul_l1_2 here"; "it begins at 1")]
#[test_case(&[("yield t, n2", "yield t, n")], "chip:b3@1 | "; "it stays 0")]
#[test_case(&[("x1[tok, u], n[] axis=tok", "x1[tok, u], n[] axis=u"), ("xl : {u:3}", "xk : {tok:3}"), ("    chip:b2", "    chip:b0: rename xk[tok] tok→u → xl : {u:3} f32 ^  after(chip:b1)\n    chip:b2"), ("after(chip:b1, chip:b3)", "after(chip:b0, chip:b3)")], "chip:b1@0 | "; "a column in the place of a row")]
#[test_case(&[("lookup w1", "lookup x1")], "chip:b3@0 | "; "another table")]
#[test_case(&[("r.l, q.l", "q.l, r.l")], "the plan returns a, which is b in the model, but the model returns a"; "results in another order")]
#[test_case(&[("yield t", "yield d")], "chip:b3@1 | "; "another state is passed on")]
#[test_case(&[("mul one[tok/l], r[u]", "mul one[tok/l], d[u]")], "chip:lp1 | chip:lp1: a is not a of the model: round 0 gives g_l0_s_mul here and g_l0_2 in the model"; "another value of each round")]
#[test_case(&[("return last, a, b", "return last, b, a")], "the plan returns b, which is b in the model, but the model returns a"; "returned in another order")]
fn wrong(all: &[(&str, &str)], why: &str) {
    let message = found(MODEL, &changed(SYSTEM, all));
    assert!(message.contains(why) && !message.starts_with("unclear"), "{message}");
}

/// The loop is not taken for something else: it is not read.
#[test_case(&[("z[tok] by=1", "z[tok] by=2")]; "times 2")]
#[test_case(&[("z[tok] by=1", "p[tok] by=1"), ("after(chip:e4)", "after(chip:e3)")]; "times a number that is not always 1")]
#[test_case(&[("mul one[tok/l], r[u]", "add one[tok/l], r[u]")]; "added to 1")]
#[test_case(&[("mul one[tok/l], r[u] → r.l : {tok:3/l, u:3} f32 ^chip  after(chip:b5)", "scale x1[tok/l, u] by=1 → r.l : {tok:3/l, u:3} f32 ^chip")]; "a piece of a table")]
#[test_case(&[("yield t, n2, r.l", "yield t, n2, h.l"), ("    chip:b8", "    chip:b0: silu r.l[tok/l, u] → h.l : {tok:3/l, u:3} f32 ^chip  after(chip:b7)\n    chip:b8")]; "something is done with the piece")]
#[test_case(&[("    chip:b7", "    chip:b0: scale one[tok] by=1 → o : {tok:3} f32 ^\n    chip:b7"), ("mul one[tok/l], r[u]", "mul o[tok/l], r[u]"), ("after(chip:b5)", "after(chip:b0, chip:b5)")]; "a 1 that is made in the loop")]
#[test_case(&[("    chip:b9", "    chip:lp2: loop j:2 carry e=t → g : {u:3} f32 ^  after(chip:b4)\n      chip:c1@j: silu e[u] → h@j : {u:3} f32 ^\n      yield h@j\n    chip:b9")]; "a loop in the loop")]
#[test_case(&[("yield t, n2, r.l, q.l", "yield t, n2, r.l, r.l"), ("    chip:b8: mul one[tok/l], q[u] → q.l : {tok:3/l, u:3} f32 ^chip  after(chip:b6)\n", "")]; "one piece in two results")]
fn not_read(all: &[(&str, &str)]) {
    let message = found(MODEL, &changed(SYSTEM, all));
    assert!(message.starts_with("unclear: the rounds of chip:lp1 make pieces"), "{message}");
}

/// Four tokens, and rounds that make another axis or none, so that no type says how many rounds there have to be.
#[test_case(4 => ""; "all")]
#[test_case(3 => "unproven: the plan returns last, which is g_l2_s in the model, but the model returns last"; "one is missing")]
#[test_case(5 => "unproven: chip:e1@4 | chip:e1@4: lookup x1[tok, u], n@3[] axis=tok is not y_l0 of the model: it has axis=tok, index=4 here and axis=tok, index=0 in the model"; "one too many")]
fn the_number_of_rounds(rounds: usize) -> String {
    let model = "g(s, x):\n  s = s + x\n  return s, s\n\nf(x : {tok:4, u:2}, s : {u}):\n  y = x * 1\n  last, all = repeat g over tok (s ; y)\n  return last\n";
    found(model, &format!("  \
  chip:ld1: load x ← ext → x : {{tok:4, u:2}} f32 ^
  chip:ld2: load s ← ext → s : {{u:2}} f32 ^
  chip:e0: scale x[tok, u] by=1 → x1 : {{tok:4, u:2}} f32 ^  after(chip:ld1)
  chip:p1: position axis=tok → p : {{tok:4}} i32 ^
  chip:p2: select p[tok] axis=tok index=0 → n0 : {{}} i32 ^  after(chip:p1)
  chip:lp1: loop l:{rounds} carry c@l=s, m@l=n0 → last : {{u:2}} f32 ^, end : {{}} i32 ^  after(chip:ld2, chip:e0, chip:p2)
    chip:e1@l: lookup x1[tok, u], m@l[] axis=tok → xl@l : {{u:2}} f32 ^
    chip:e2@l: add c@l[u], xl@l[u] → t@l : {{u:2}} f32 ^  after(chip:e1@l)
    chip:e3@l: offset m@l[] by=1 → n@l : {{}} i32 ^
    yield t@l, n@l
  return last
"))
}

/// The model reads nothing with the axis, so only the result says how many rounds there are.
#[test_case(3, "tok" => ""; "all")]
#[test_case(2, "tok" => "unproven: chip:lp1 | chip:lp1: all is not all of the model: the loop has 2 rounds, but tok has 3 entries in the model"; "one is missing")]
#[test_case(4, "tok" => "unproven: chip:e1@3 | chip:e1@3: silu t@2[u] is not part_3 of the model: it is silu here and mul in the model"; "one too many")]
#[test_case(6, "tok" => "unclear: the rounds of chip:lp1 make pieces of a value, and no instruction could cut and join them if each round had lines of its own"; "two entries in each round")]
#[test_case(3, "v" => "unproven: chip:lp1 | chip:lp1: all is not all of the model: it has one value for each v here and for each tok in the model"; "another axis")]
fn the_number_of_results(rounds: usize, axis: &str) -> String {
    let model = "dim tok:3\n\ng(s):\n  s = silu(s)\n  return s, s\n\nf(s : {u:2}):\n  last, all = repeat g over tok (s)\n  return all\n";
    let lines = "  \
  chip:ld1: load s ← ext → s : {u:2} f32 ^
  chip:p1: position axis=tok → p : {tok:3} i32 ^
  chip:p3: scale p[tok] by=0 → z : {tok:3} i32 ^  after(chip:p1)
  chip:p4: offset z[tok] by=1 → i : {tok:3} i32 ^  after(chip:p3)
  chip:p5: convert i[tok] → one : {tok:3} f32 ^  after(chip:p4)
  chip:lp1: loop l:3 carry c=s → end : {u:2} f32 ^, all : {tok:3, u:2} f32 ^  after(chip:ld1, chip:p5)
    chip:e1: silu c[u] → t : {u:2} f32 ^
    chip:e2: mul one[tok/l], t[u] → t.l : {tok:3/l, u:2} f32 ^chip  after(chip:e1)
    yield t, t.l
  return all
";
    let lines = lines.replace(":3", &format!(":{rounds}")).replace("tok", axis);
    found(model, &if rounds == 6 { lines.replace("l:6", "l:3") } else { lines })
}

/// Two loops next to each other can use the same names, and the second goes on from the first.
#[test_case("last1", "" ; "one after the other")]
#[test_case("s", "unproven: the plan returns last2, which is last1 in the model"; "both from the start")]
fn two_loops_with_the_same_names(first: &str, why: &str) {
    let model = "g(s, x):\n  s = s + x\n  return s, silu(s)\n\nf(x : {tok:2, u:2}, s : {u}):\n  y = x * 1\n  last1, a = repeat g over tok (s ; y)\n  last2, b = repeat g over tok (last1 ; y)\n  return last2, a, b\n";
    let mut lines = String::from("  \
  chip:ld1: load x ← ext → x : {tok:2, u:2} f32 ^
  chip:ld2: load s ← ext → s : {u:2} f32 ^
  chip:e0: scale x[tok, u] by=1 → x1 : {tok:2, u:2} f32 ^  after(chip:ld1)
  chip:p1: position axis=tok → p : {tok:2} i32 ^
  chip:p2: select p[tok] axis=tok index=0 → n0 : {} i32 ^  after(chip:p1)
  chip:p3: scale p[tok] by=0 → z : {tok:2} i32 ^  after(chip:p1)
  chip:p4: offset z[tok] by=1 → i : {tok:2} i32 ^  after(chip:p3)
  chip:p5: convert i[tok] → one : {tok:2} f32 ^  after(chip:p4)
");
    for (k, first, all, after) in [(1, "s", "a", ""), (2, first, "b", ", chip:lp1")] {
        lines += &format!("  \
  chip:lp{k}: loop l:2 carry c=<first>, m=n0 → last{k} : {{u:2}} f32 ^, end{k} : {{}} i32 ^, {all} : {{tok:2, u:2}} f32 ^  after(chip:ld2, chip:e0, chip:p2, chip:p5{after})
    chip:e1: lookup x1[tok, u], m[] axis=tok → xl : {{u:2}} f32 ^
    chip:e2: add c[u], xl[u] → t : {{u:2}} f32 ^  after(chip:e1)
    chip:e3: offset m[] by=1 → n : {{}} i32 ^
    chip:e4: silu t[u] → r : {{u:2}} f32 ^  after(chip:e2)
    chip:e5: mul one[tok/l], r[u] → r.l : {{tok:2/l, u:2}} f32 ^chip  after(chip:e4)
    yield t, n, r.l
").replace("<first>", first);
    }
    let message = found(model, &(lines + "  return last2, a, b\n"));
    assert!(message.starts_with(why) && message.is_empty() == why.is_empty(), "{message}");
}

/// The model itself can look something up with a number that is known. Then the system does what is written there.
#[test]
fn a_lookup_of_the_model() {
    let model = "f(x : {tok:4, u:2}):\n  n = position(tok)[tok=2]\n  return x[tok=n]\n";
    let lines = "  chip:ld1: load x ← ext → x : {tok:4, u:2} f32 ^\n  chip:p1: position axis=tok → p : {tok:4} i32 ^\n  chip:p2: select p[tok] axis=tok index=2 → n : {} i32 ^  after(chip:p1)\n  chip:e1: lookup x[tok, u], n[] axis=tok → y : {u:2} f32 ^  after(chip:ld1, chip:p2)\n  return y\n";
    assert_eq!(found(model, lines), "");
    assert_ne!(found(model, &lines.replace("index=2", "index=1")), "");
}

/// Whoever writes a system can look up several entries with one number. That is no entry, but as many equal ones.
#[test]
fn a_lookup_of_several_entries() {
    let model = "f(x : {tok:4, u:2}):\n  return x[tok=0]\n";
    let lines = "  chip:ld1: load x ← ext → x : {tok:4, u:2} f32 ^\n  chip:p1: position axis=k → p : {k:2} i32 ^\n  chip:p2: scale p[k] by=0 → n : {k:2} i32 ^  after(chip:p1)\n  chip:e1: lookup x[tok, u], n[k] axis=tok → y : {k:2, u:2} f32 ^  after(chip:ld1, chip:p2)\n  return y\n";
    assert!(found(model, lines).starts_with("unproven: chip:e1 | "), "{}", found(model, lines));
}

/// Every round loads the same, and the name of an input is not that of a value.
#[test]
fn an_input_that_a_loop_loads() {
    let model = "g(s, w):\n  s = s * w\n  return s, s\n\nf(x : {tok:3, u:2}, w : {u}, s : {u}):\n  last, all = repeat g over tok (s ; w)\n  return all\n";
    let lines = "  \
  chip:ld1: load s ← ext → s : {u:2} f32 ^
  chip:p1: position axis=tok → p : {tok:3} i32 ^
  chip:p2: scale p[tok] by=0 → z : {tok:3} i32 ^  after(chip:p1)
  chip:p3: offset z[tok] by=1 → i : {tok:3} i32 ^  after(chip:p2)
  chip:p4: convert i[tok] → one : {tok:3} f32 ^  after(chip:p3)
  chip:lp1: loop l:3 carry c=s → end : {u:2} f32 ^, all : {tok:3, u:2} f32 ^  after(chip:ld1, chip:p4)
    chip:ld2: load w ← ext → w : {u:2} f32 ^
    chip:e1: mul c[u], w[u] → t : {u:2} f32 ^  after(chip:ld2)
    chip:e2: mul one[tok/l], t[u] → t.l : {tok:3/l, u:2} f32 ^chip  after(chip:e1)
    yield t, t.l
  return all
";
    assert_eq!(found(model, lines), "");
}

/// The model reads the values of single layers, and never makes a tensor of all. A system with a loop has to, and reads its entries.
const ENTRIES: &str = "g(s, x):\n  s = s * x\n  return s, exp(s)\n\nf(x : {tok:3, u:2}, s : {u}):\n  last, all = repeat g over tok (s ; x * 1)\n  y = all[tok=1] * 3\n  return last, y\n";

const ENTRIES_SYSTEM: &str = "  \
  chip:ld1: load x ← ext → x : {tok:3, u:2} f32 ^
  chip:ld2: load s ← ext → s : {u:2} f32 ^
  chip:e1: scale x[tok, u] by=1 → x1 : {tok:3, u:2} f32 ^  after(chip:ld1)
  chip:p1: position axis=tok → p : {tok:3} i32 ^
  chip:p2: select p[tok] axis=tok index=0 → n0 : {} i32 ^  after(chip:p1)
  chip:p3: scale p[tok] by=0 → z : {tok:3} i32 ^  after(chip:p1)
  chip:p4: offset z[tok] by=1 → i : {tok:3} i32 ^  after(chip:p3)
  chip:p5: convert i[tok] → one : {tok:3} f32 ^  after(chip:p4)
  chip:lp1: loop l:3 carry c=s, m=n0 → last : {u:2} f32 ^, end : {} i32 ^, all : {tok:3, u:2} f32 ^  after(chip:ld2, chip:e1, chip:p2, chip:p5)
    chip:b1: lookup x1[tok, u], m[] axis=tok → xl : {u:2} f32 ^
    chip:b2: mul c[u], xl[u] → t : {u:2} f32 ^  after(chip:b1)
    chip:b3: exp t[u] → r : {u:2} f32 ^  after(chip:b2)
    chip:b4: offset m[] by=1 → n : {} i32 ^
    chip:b5: mul one[tok/l], r[u] → r.l : {tok:3/l, u:2} f32 ^chip  after(chip:b3)
    yield t, n, r.l
  chip:p6: select p[tok] axis=tok index=1 → k : {} i32 ^  after(chip:p1)
  chip:e2: select all[tok, u] axis=tok index=1 → at : {u:2} f32 ^  after(chip:lp1)
  chip:e3: scale at[u] by=3 → y : {u:2} f32 ^  after(chip:e2)
  return last, y
";

/// Also if the model has the tensor, because something else reads all of it.
#[test_case(ENTRIES; "the model has only the entry")]
#[test_case(&ENTRIES.replace("  y = all[tok=1] * 3\n", "  y = one_of(all)\n").replace("f(x", "one_of(all : {tok, u}):\n  return all[tok=1] * 3\n\nf(x"); "the model has both")]
fn one_entry_of_all_rounds(model: &str) {
    let looked_up = [("select all[tok, u] axis=tok index=1", "lookup all[tok, u], k[] axis=tok"), ("after(chip:lp1)\n  chip:e3", "after(chip:lp1, chip:p6)\n  chip:e3")];
    for text in [ENTRIES_SYSTEM.to_string(), changed(ENTRIES_SYSTEM, &looked_up)] {
        assert_eq!(found(model, &text), "");
    }
    // the first line that is wrong is not the loop
    for text in [changed(ENTRIES_SYSTEM, &[("all[tok, u] axis=tok index=1", "all[tok, u] axis=tok index=2")]), changed(ENTRIES_SYSTEM, &looked_up).replace("tok index=1", "tok index=2")] {
        assert!(found(model, &text).starts_with("unproven: chip:e3 | "), "{}", found(model, &text));
    }
    // the values of other rounds
    let wrong = found(model, &changed(ENTRIES_SYSTEM, &[("yield t, n,", "yield c, n,")]));
    assert!(wrong.starts_with("chip:b") || wrong.starts_with("unproven: chip:e3 | ") || wrong.starts_with("the plan returns last"), "{wrong}");
}

/// Along another axis of the same size it is no round.
#[test]
fn an_entry_of_another_axis() {
    let square = |t: &str| t.replace("u:2", "u:3");
    let wrong = changed(&square(ENTRIES_SYSTEM), &[("select all[tok, u] axis=tok index=1 → at : {u:3}", "select all[tok, u] axis=u index=1 → at0 : {tok:3}"), ("  chip:e3: scale at[u] by=3 → y : {u:3} f32 ^  after(chip:e2)", "  chip:e4: rename at0[tok] tok→u → at : {u:3} f32 ^  after(chip:e2)\n  chip:e3: scale at[u] by=3 → y : {u:3} f32 ^  after(chip:e4)")]);
    assert_eq!(found(&square(ENTRIES), &square(ENTRIES_SYSTEM)), "");
    assert_ne!(found(&square(ENTRIES), &wrong), "");
}

/// The other axis of the same size, in the model and in the system.
#[test]
fn an_entry_of_the_other_axis_in_both() {
    let model = ENTRIES.replace("u:2", "u:3").replace("all[tok=1]", "all[u=1]");
    let lines = changed(&ENTRIES_SYSTEM.replace("u:2", "u:3"), &[("select all[tok, u] axis=tok index=1 → at : {u:3}", "select all[tok, u] axis=u index=1 → at : {tok:3}"), ("scale at[u] by=3 → y : {u:3}", "scale at[tok] by=3 → y : {tok:3}")]);
    assert_eq!(found(&model, &lines), "");
    // the model has the tensor of all rounds too
    let both = |t: &str| t.replace("return last, y", "return last, y, all");
    assert_eq!(found(&both(&model), &both(&lines)), "");
    assert_ne!(found(&both(&model.replace("all[u=1]", "all[u=2]")), &both(&lines)), "");
}
