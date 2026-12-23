//! `unflatten` and `flatten` in the flat form.

use moonlet_logical::{flatten, File, Options};
use test_case::test_case;

fn flat(text: &str) -> String {
    let file = File::parse(text).unwrap_or_else(|p| panic!("{p:?}\n{text}"));
    flatten(&file, Options::default()).unwrap_or_else(|p| panic!("{p:?}\n{text}")).0.to_string()
}

#[test_case("unflatten(x, hidden -> head:4, hd)" => "f : {t:4, head:4, hd:2} f32 = unflatten x {hidden → head:4, hd:2}"; "the last size is computed")]
#[test_case("unflatten(x, hidden -> head, hd:2)" => "f : {t:4, head:4, hd:2} f32 = unflatten x {hidden → head:4, hd:2}"; "the first size is computed")]
#[test_case("unflatten(x, hidden -> a:2, b:2, c:2)" => "f : {t:4, a:2, b:2, c:2} f32 = unflatten x {hidden → a:2, b:2, c:2}"; "all sizes")]
#[test_case("flatten(x, t, hidden -> all)" => "f : {all:32} f32 = flatten x {t, hidden → all}"; "in order")]
#[test_case("flatten(x, hidden, t -> all)" => "f : {all:32} f32 = flatten x {hidden, t → all}"; "the other way round")]
#[test_case("unflatten(y, wide -> head:4, hd)" => "f : {t:4, head:4, hd} f32 = unflatten y {wide → head:4, hd}"; "a size that nobody knows")]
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
    assert_eq!(of("flatten(x, head, hd -> hidden)"), "f : {hidden:8, tok:3} f32");
    assert_eq!(of("flatten(x, hd, head -> hidden)"), "f : {tok:3, hidden:8} f32");
}

/// An axis of a function has another name in a call.
#[test]
fn axes_of_a_call() {
    let text = "g(x : {t, a}):\n  return flatten(silu(unflatten(x, a -> b:2, c)), b, c -> a)\n\nf(x : {t:4, h:6}):\n  return g(x, a=h, b=p)\n";
    let all = flat(text);
    assert!(all.contains("unflatten x {h → p:2, c:3}") && all.contains("{p, c → h}"), "{all}");
}

/// All results of the step, and the step.
#[test_case("cut(x, hidden -> a:2, b:1, c)[0]", "{t:4, a:2} {t:4, b:1} {t:4, c:5}", "cut x {hidden → a:2, b:1, c:5}"; "the last size is computed")]
#[test_case("cut(x, t -> a, b:1)[0]", "{a:3, hidden:8} {b:1, hidden:8}", "cut x {t → a:3, b:1}"; "the first size is computed")]
#[test_case("cut(y, wide -> a:3, b)[0]", "{t:4, a:3} {t:4, b}", "cut y {wide → a:3, b}"; "a size that nobody knows")]
#[test_case("join(x, z, hidden, k -> all)", "{t:4, all:11}", "join x, z {hidden, k → all}"; "the axes of the first value")]
#[test_case("join(z, x, k, hidden -> all)", "{all:11, t:4}", "join z, x {k, hidden → all}"; "the other way round")]
#[test_case("join(x, x, x, hidden, hidden, hidden -> all)", "{t:4, all:24}", "join x, x, x {hidden, hidden, hidden → all}"; "one value several times")]
#[test_case("join(x, y, hidden, wide -> all)", "{t:4, all}", "join x, y {hidden, wide → all}"; "a sum that nobody knows")]
fn cut_and_join(formula: &str, shapes: &str, step: &str) {
    let body = match formula.strip_suffix("[0]") {
        Some(cut) => {
            let names = ["p", "q", "r"][..shapes.matches('{').count()].join(", ");
            format!("  {names} = {cut}\n  return {names}\n")
        }
        None => format!("  return {formula}\n"),
    };
    let text = format!("f(x : {{t:4, hidden:8}}, y : {{t, wide}}, z : {{k:3, t}}):\n{body}");
    let file = File::parse(&text).unwrap();
    assert_eq!(file.to_string(), text);
    let (flat_, _) = flatten(&file, Options::default()).unwrap();
    assert_eq!(flat(&flat_.to_string()), flat_.to_string());
    let s = &flat_.functions[0].steps[0];
    let found: Vec<_> = s.outputs.iter().map(|o| o.to_string().split_once(" : ").unwrap().1.trim_end_matches(" f32").to_string()).collect();
    assert_eq!((found.join(" "), s.to_string().split_once(" = ").unwrap().1), (shapes.into(), step));
}
