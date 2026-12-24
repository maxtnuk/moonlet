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

/// It is no word of the grammar.
#[test]
fn a_value_and_an_axis_called_window() {
    let text = "f(window : {window:4}, k : {window}):\n  return window * window + k\n";
    assert_eq!(File::parse(text).unwrap().to_string(), text);
}
