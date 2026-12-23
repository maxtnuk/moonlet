//! `unflatten` and `flatten` in the flat form.

use moonlet_logical::{flatten, File, Options};
use test_case::test_case;

fn flat(text: &str) -> String {
    let file = File::parse(text).unwrap_or_else(|p| panic!("{p:?}\n{text}"));
    flatten(&file, Options::default()).unwrap_or_else(|p| panic!("{p:?}\n{text}")).0.to_string()
}

#[test_case("unflatten(x, hidden -> head:4, hd)" => "f : {t:4, head:4, hd:2} f64 = unflatten x {hidden → head:4, hd:2}"; "the last size is computed")]
#[test_case("unflatten(x, hidden -> head, hd:2)" => "f : {t:4, head:4, hd:2} f64 = unflatten x {hidden → head:4, hd:2}"; "the first size is computed")]
#[test_case("unflatten(x, hidden -> a:2, b:2, c:2)" => "f : {t:4, a:2, b:2, c:2} f64 = unflatten x {hidden → a:2, b:2, c:2}"; "all sizes")]
#[test_case("flatten(x, t, hidden -> all)" => "f : {all:32} f64 = flatten x {t, hidden → all}"; "in order")]
#[test_case("flatten(x, hidden, t -> all)" => "f : {all:32} f64 = flatten x {hidden, t → all}"; "the other way round")]
#[test_case("unflatten(y, wide -> head:4, hd)" => "f : {t:4, head:4, hd} f64 = unflatten y {wide → head:4, hd}"; "a size that nobody knows")]
fn one_step(formula: &str) -> String {
    let text = format!("f(x : {{t:4, hidden:8}}, y : {{t, wide}}):\n  return {formula}\n");
    let file = File::parse(&text).unwrap();
    assert_eq!(file.to_string(), text);
    let (flat_, _) = flatten(&file, Options::default()).unwrap();
    // the flat form can be read again and says the same
    assert_eq!(flat(&flat_.to_string()), flat_.to_string());
    let step = &flat_.functions[0].steps[0];
    let shape = step.outputs[0].to_string();
    format!("{shape} = {}", step.to_string().split_once(" = ").unwrap().1)
}

/// The new axis stands where the first one stood that is named.
#[test]
fn the_place_of_the_new_axis() {
    let of = |formula: &str| {
        let text = format!("f(x : {{head:4, tok:3, hd:2}}):\n  return {formula}\n");
        flatten(&File::parse(&text).unwrap(), Options::default()).unwrap().0.functions[0].steps[0].outputs[0].to_string()
    };
    assert_eq!(of("flatten(x, head, hd -> hidden)"), "f : {hidden:8, tok:3} f64");
    assert_eq!(of("flatten(x, hd, head -> hidden)"), "f : {tok:3, hidden:8} f64");
}

/// An axis of a function has another name in a call.
#[test]
fn axes_of_a_call() {
    let text = "g(x : {t, a}):\n  return flatten(silu(unflatten(x, a -> b:2, c)), b, c -> a)\n\nf(x : {t:4, h:6}):\n  return g(x, a=h, b=p)\n";
    let all = flat(text);
    assert!(all.contains("unflatten x {h → p:2, c:3}") && all.contains("{p, c → h}"), "{all}");
}
