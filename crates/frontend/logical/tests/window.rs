//! `window` in the flat form.

use moonlet_logical::{flatten, File, Options};
use test_case::test_case;

#[test_case("window(x, tok -> tok, k:4, before=3)" => "{tok:9, k:4, hidden:4} f32 = window x {tok → tok, k:4, before=3}"; "each entry and those before it")]
#[test_case("window(x, tok -> out, k:3, stride=2, before=1, after=1)" => "{out:5, k:3, hidden:4} f32 = window x {tok → out, k:3, stride=2, before=1, after=1}"; "every second one")]
#[test_case("window(x, tok -> out, k:3, dilation=2)" => "{out:5, k:3, hidden:4} f32 = window x {tok → out, k:3, dilation=2}"; "entries that are not neighbours")]
#[test_case("window(x, hidden -> out, k:3)" => "{tok:9, out:2, k:3} f32 = window x {hidden → out, k:3}"; "the new axes stand where the old one was")]
#[test_case("window(y, up -> up, k:2, before=1)" => "{up, k:2} f32 = window y {up → up, k:2, before=1}"; "an axis with an upper bound")]
fn one_step(formula: &str) -> String {
    let text = format!("dim up:..8\n\nf(x : {{tok:9, hidden:4}}, y : {{up}}):\n  return {formula}\n");
    let file = File::parse(&text).unwrap();
    assert_eq!(file.to_string(), text);
    let flat = |file: &File| flatten(file, Options::default()).unwrap().0;
    let made = flat(&file);
    // the flat form can be read again and says the same
    assert_eq!(flat(&File::parse(&made.to_string()).unwrap()), made);
    let step = &made.functions[0].steps[0];
    let shape = step.outputs[0].to_string();
    format!("{} = {}", shape.split_once(" : ").unwrap().1, step.to_string().split_once(" = ").unwrap().1)
}

/// `window` is no word of the grammar.
#[test]
fn a_value_and_an_axis_called_window() {
    let text = "f(window : {window:4}, k : {window}):\n  return window * window + k\n";
    assert_eq!(File::parse(text).unwrap().to_string(), text);
}

/// Four edges of an image are left out, and a reader of the plan sees which value they belong to.
#[test]
fn names_of_what_is_left_out() {
    let text = "f(x : {row:8, col:8}, w : {a:3, b:3}):\n  a = window(x, row -> row, a:3, before=1, after=1)\n  both = window(a, col -> col, b:3, before=1, after=1)\n  return both *[a, b] w\n";
    let (flat, _) = flatten(&File::parse(text).unwrap(), Options::default()).unwrap();
    let plain = flat.without_conditions().unwrap();
    let names = plain.functions[0].steps.iter().flat_map(|s| &s.outputs).map(|v| v.name.as_str()).filter(|n| n.contains("causal"));
    assert_eq!(names.collect::<Vec<_>>(), ["both_causal", "both_causal_2", "both_causal_3", "both_causal_4"]);
}
