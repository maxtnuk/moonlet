//! Files with named programs.

use moonlet::SystemFile;
use serde_json::{json, Value};
use test_case::test_case;

fn data(name: &str, text: &str) -> Value {
    let page = moonlet_view::programs(name, &SystemFile::parse(name, text).unwrap(), [("train/pcie:mv1".into(), "for m1".into())]).unwrap();
    let json = page.split_once("<script id=\"data\" type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0;
    serde_json::from_str(json).unwrap()
}

const PREP: &str = include_str!("../../../moonlet/tests/corpus/sections/prep-train.system.moonlet");
const TURNS: &str = include_str!("../../../moonlet/tests/corpus/sections/ping-pong.system.moonlet");

const TWICE: &str = "topology
  level chip device
  level node = chip × 4  nvswitch bw=900
  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load x ← ext → x : {tok:8} f64 ^

program low on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8/chip} f64  after(prep/cpu:ld1)
  return x

program high on chip[2..3]
  pcie:mv1: move x from=prep → x : {tok:8} f64 ^  after(prep/cpu:ld1)
";

/// Every end of a `move` names the other one, and both have the same time.
#[test_case(PREP, 1; "one gives to the other")]
#[test_case(TURNS, 2; "each gives to the other")]
#[test_case(TWICE, 2; "one gives to two")]
fn both_ends_of_a_move(text: &str, count: usize) {
    let all = data("p", text);
    let mut seen = 0;
    for (n, p) in all.as_array().unwrap().iter().enumerate() {
        for (i, l) in p["lines"].as_array().unwrap().iter().enumerate().filter(|(_, l)| l["op"] == "move") {
            let at = |k: usize| usize::try_from(l["other"][k].as_u64().unwrap()).unwrap();
            let there = &all[at(0)];
            assert_eq!(there["lines"][at(1)]["other"], json!([n, i]));
            let time = |p: &Value, i: usize| [0, 1].map(|k| p["clocks"][0]["spans"][i][0][k].as_f64().unwrap());
            assert_eq!(time(p, i), time(there, at(1)));
            seen += 1;
        }
    }
    assert_eq!(seen, 2 * count);
}

#[test]
fn devices_and_lines_of_each_program() {
    let all = data("p", PREP);
    let levels = |k: usize| json!([all[k]["top"], all[k]["levels"][0]["name"], all[k]["levels"][0]["count"], all[k]["levels"][0]["link"]]);
    assert_eq!((levels(0), levels(1)), (json!(["cpu[0]", "cpu", 1, null]), json!(["chip[0..1]", "chip", 2, "nvswitch"])));
    // the chip computes after the value has come
    assert_eq!(all[1]["clocks"][0]["spans"], json!([[[1.0, 2.0, [0, 1]]], [[0.0, 0.0, [0, 1]]], [[2.0, 3.0, [0, 1]]], [[3.0, 4.0, [0, 1]]]]));
    assert_eq!((&all[1]["lines"][0]["why"], &all[0]["lines"][3]["after"]), (&json!("for m1"), &json!([2])));
}

#[test]
fn a_file_without_names_is_a_plan() {
    let text = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:8} f32 ^\n  return x\n";
    let error = moonlet_view::programs("p", &SystemFile::parse("p", text).unwrap(), []).unwrap_err();
    assert_eq!(error.to_string(), "the file has a program without a name, which has a page as a plan");
}
