//! What the script draws is not tested here.

mod common;

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_view::{side_by_side, Error, Page};
use serde_json::{json, Value};
use test_case::test_case;

const CHIPS: &str = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
"#;

const PLAN: &str = "  chip:ld1: load x ← ext → x : {tok:8, h:4/chip} f32 @node:0
  chip:ld2: load W ← ext → W : {h:4/chip, o:2} f32 @node:0
  chip:m1: matmul x[tok, h/chip], W[h/chip, o] contract=h → y.p : {tok:8, o:2} f32 +chip @node:0  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y.s : {tok:8, o:2} f32 ^chip @node:0  after(chip:m1)
  ib:sd1: send y.s group=node from=0 to=1 → y : {tok:8, o:2} f32 ^chip @node:1  after(nvswitch:ar1)
  return y
";

fn system(lines: &str) -> System {
    let text = format!("{CHIPS}{lines}");
    System::parse("plan", &text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn json(page: &str) -> &str {
    page.split_once("<script id=\"data\" type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0
}

fn data(page: &str) -> Value {
    common::data(json(page))
}

fn find(data: &Value, all: &str, field: &str, is: &str) -> Value {
    data[all].as_array().unwrap().iter().find(|x| x[field] == is).unwrap_or_else(|| panic!("no {is} in {data}")).clone()
}

#[test_case("", Value::Null; "none")]
#[test_case("  edge chip[1, 0] — chip[1, 1]  nvlink bw=900\n  edge chip[0, 1] — chip[1, 0]  nvlink bw=900\n", json!([{"link": "nvlink", "bw": "900", "between": [[2, 3], [1, 2]]}]); "in a node, and from one to the other")]
#[test_case("  edge chip[0, 0] — chip[0, 1]  nvlink\n  edge chip[1, 0] — chip[1, 1]  nvlink bw=900\n", json!([{"link": "nvlink", "bw": null, "between": [[0, 1]]}, {"link": "nvlink", "bw": "900", "between": [[2, 3]]}]); "two speeds")]
#[test_case("  element nic[0..1] nic\n  edge chip[n, 0] — nic[n]  pcie bw=64\n", Value::Null; "to what computes nothing")]
fn devices_with_a_link_of_their_own(edges: &str, is: Value) {
    let text = format!("{}{PLAN}", CHIPS.replace("\n\nprogram", &format!("\n{edges}\nprogram")));
    let system = System::parse("plan", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(data(&Page::new("plan", &system).unwrap().html().unwrap())["pairs"], is);
}

#[test_case("x", r#"[{"devices": [0], "cells": [[0, 8], [0, 2]], "part": null, "bytes": 64}, {"devices": [1], "cells": [[0, 8], [2, 4]], "part": null, "bytes": 64}]"#; "a piece each, and node 1 has nothing")]
#[test_case("y.p", r#"[{"devices": [0], "cells": [[0, 8], [0, 2]], "part": [0, 2], "bytes": 64}, {"devices": [1], "cells": [[0, 8], [0, 2]], "part": [1, 2], "bytes": 64}]"#; "parts of a sum")]
#[test_case("y", r#"[{"devices": [2, 3], "cells": [[0, 8], [0, 2]], "part": null, "bytes": 64}]"#; "all of it, on the other node")]
fn who_has_what(value: &str, has: &str) {
    let system = system(PLAN);
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    assert_eq!(find(&data(&page), "values", "name", value)["has"], serde_json::from_str::<Value>(has).unwrap());
}

/// `x` and `b` are divided alike, so what each device has of them is there once. `y` is as large in cells, but not in bytes.
#[test]
fn values_that_are_divided_alike() {
    let text = format!("{}  chip:ld1: load x ← ext → x : {{tok:4096, h:4/(node·chip)}} f32
  chip:ld2: load y ← ext → y : {{tok:4096, h:4/(node·chip)}} f64
  chip:e1: silu x[tok, h/(node·chip)] → b : {{tok:4096, h:4/(node·chip)}} f32  after(chip:ld1)
  return b, y
", CHIPS.replace("chip × 2", "chip × 64").replace("node × 2", "node × 16")).replace("h:4", "h:8192");
    let system = System::parse("plan", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    let all: Value = serde_json::from_str(json(&page)).unwrap();
    assert_eq!(all[0]["values"].as_array().unwrap().iter().map(|v| &v["has"]).collect::<Vec<_>>(), [0, 1, 0]);
    assert_eq!([0, 1].map(|k| &all[0]["shares"][k][1023]), [
        &json!({"devices": [1023], "cells": [[0, 4096], [8184, 8192]], "part": null, "bytes": 131_072}),
        &json!({"devices": [1023], "cells": [[0, 4096], [8184, 8192]], "part": null, "bytes": 262_144}),
    ]);
    assert_eq!(all[0]["lines"][2]["devices"], json!([[0, 1, 1024]]));
}

const SENT: &str = "  chip:ld1: load x ← ext → x : {tok:8} f32 ^chip @node:0
  ib:sd1: send x group=node from=0 to=1 → a : {tok:8} f32 ^chip @node:1  after(chip:ld1)
  return a
";
const BY_ONE: &str = "  chip:ld1: load x ← ext → x : {tok:8} f32 ^
  chip:e1: silu x[tok] → a : {tok:8} f32 @chip:1 @node:0  after(chip:ld1)
  return x
";

/// The page draws one device for all with the same number. The devices are the two chips of node 0, and then those of node 1.
#[test_case("", "  chip:ld1: load x ← ext → x : {tok:8, h:4/(node·chip)} f32\n  return x\n", [0, 0, 0, 0]; "each has another piece")]
#[test_case("", SENT, [0, 0, 1, 1]; "some give and some get")]
#[test_case("", BY_ONE, [0, 1, 0, 0]; "one computes more")]
#[test_case("  memory dram of node  dram size=1MiB\n  memory scratch of chip  scratchpad size=1KiB  from dram\n", BY_ONE, [0, 1, 2, 2]; "the memory that a device shares with it is fuller")]
fn devices_that_do_the_same(memories: &str, lines: &str, kinds: [usize; 4]) {
    let lines = if memories.is_empty() { lines.to_string() } else { lines.replace("  return x", "  chip:cp1: copy x[tok] → x.s : {tok:8} f32 ^ in scratch  after(chip:ld1)\n  return x") };
    let text = format!("{}{lines}", CHIPS.replace("\n\nprogram", &format!("\n{memories}\nprogram")));
    let system = System::parse("plan", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    assert_eq!(data(&page)["clocks"][0]["kinds"], json!(kinds));
}

/// The links of a ring are said with its level.
#[test]
fn a_ring_is_no_pair() {
    let text = format!("{}{PLAN}", CHIPS.replace("nvswitch bw=900", "nvswitch bw=900  ring"));
    let system = System::parse("plan", &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(data(&Page::new("plan", &system).unwrap().html().unwrap())["pairs"], Value::Null);
}

const TRIMMED: &str = "  chip:ld1: load x ← ext → x : {tok:3▹4/chip, h:4} f32 ^node
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → x.g1 : {tok:3▹4, h:4} f32 ^  after(chip:ld1)
  chip:tr1: trim x.g1 axis=tok → x.whole1 : {tok:3, h:4} f32 ^  after(nvswitch:ag1)
  chip:e1: silu x.whole1[tok, h] → x.new : {tok:3, h:4} f32 ^  after(chip:tr1)
  return x.new
";

/// Values that differ only in who has what have one name, and whether one of them is a part of a sum.
#[test_case(PLAN => json!({"x": null, "W": null, "y.p": ["y", true], "y.s": ["y", true], "y": ["y", true]}); "added up, then sent")]
#[test_case(TRIMMED => json!({"x": ["x", false], "x.g1": ["x", false], "x.whole1": ["x", false], "x.new": null}); "joined, then without padding")]
fn states_of_a_value(lines: &str) -> Value {
    let page = Page::new("plan", &system(lines)).unwrap().html().unwrap();
    data(&page)["values"].as_array().unwrap().iter().map(|v| (v["name"].as_str().unwrap().to_string(), v["state"].clone())).collect::<serde_json::Map<_, _>>().into()
}

/// The devices of a group stand together: the first two, then the next two.
#[test_case("ib:sd1", json!(["node", null, [0, 2, 1, 3], 2]); "a send")]
#[test_case("nvswitch:ar1", json!(["chip", "[0 1]", [0, 1], 2]); "a sum")]
fn groups(line: &str, is: Value) {
    let page = Page::new("plan", &system(PLAN)).unwrap().html().unwrap();
    let line = find(&data(&page), "lines", "at", line);
    assert_eq!(json!([line["level"], line["order"], line["devices"], line["group"]]), is);
}

/// The values are x, W, y.p, y.s and y.
#[test]
fn what_is_read() {
    let page = Page::new("plan", &system(PLAN)).unwrap().html().unwrap();
    let (data, line) = (data(&page), find(&data(&page), "lines", "at", "chip:m1"));
    assert_eq!(json!([line["reads"], line["makes"], data["returns"]]), json!([[0, 1], [2], [4]]));
}

#[test]
fn pieces() {
    let system = system("  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^
  chip:e1: cut x[tok, h] tok→t:2 from=0 → a : {t:2, h:4} f32 ^  after(chip:ld1)
  chip:e2: cut x[tok, h] tok→t:2 from=6 → b : {t:2, h:4} f32 ^  after(chip:ld1)
  chip:e3: silu b[t, h] → c : {t:2, h:4} f32 ^  after(chip:e2)
  return a, c
");
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    let data = data(&page);
    assert_eq!(data["along"], "tok");
    assert_eq!(find(&data, "values", "name", "c")["axes"][0]["window"], json!(["tok", 6, 8]));
    assert_eq!(find(&data, "lines", "at", "chip:e3")["piece"], 1);
}

#[test]
fn times() {
    let system = system(PLAN);
    let page = |constants: &str| {
        let speeds = Basic::parse(&format!(r#"muls_per_s 1e14
memory_bytes_per_s 2e12
bytes_per_s.load 1e11
{constants}"#)).unwrap();
        Page::new("plan", &system).unwrap().speeds("in my.constants", &speeds).html()
    };
    let all = page("latency.nvswitch 1e-6\nlatency.ib 1e-6").unwrap();
    let clocks = |page: &str| data(page)["clocks"].as_array().unwrap().iter().map(|c| json!([c["id"], c["speeds"], c["overlap"]])).collect::<Vec<_>>();
    assert_eq!(clocks(&all), [json!(["order", null, true]), json!(["estimate", "in my.constants", true]), json!(["estimate", "in my.constants", false]), json!(["together", null, true])]);
    let missing = page("latency.nvswitch 1e-6").unwrap_err();
    assert!(matches!(&missing, Error::NoTime { line, .. } if line == "ib:sd1"), "{missing}");
    let speeds = Basic::parse(r#"muls_per_s 1e14
memory_bytes_per_s 1e-320
bytes_per_s.load 1e11
latency.nvswitch 1e-6
latency.ib 1e-6"#).unwrap();
    let endless = Page::new("plan", &system).unwrap().speeds("in my.constants", &speeds).html().unwrap_err();
    assert_eq!(endless.to_string(), "`chip:m1` has no time: with the speeds in my.constants, it never ends");
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    assert_eq!(clocks(&page), [json!(["order", null, true]), json!(["together", null, true])]);
    assert_eq!(data(&page)["speeds_by"], "--constants");
    assert_eq!(data(&Page::new("plan", &system).unwrap().speeds_by("hardware=").html().unwrap())["speeds_by"], "hardware=");
}

#[test]
fn measured() {
    let system = system(PLAN);
    let page = |printed: &str| Page::new("plan", &system).unwrap().measured("my.times", printed).html();
    let row = "{\"warning\": \"w\", \"instructions\": []}";
    assert_eq!(data(&page(&format!("a table\n{row}\n")).unwrap())["measured"], json!({"file": "my.times", "json": row}));
    assert_eq!(page("a table\n").unwrap_err(), Error::NoTimes { file: "my.times".to_string() });
}

/// Only the estimate with overlap knows which communication is not hidden behind computing.
#[test]
fn not_hidden() {
    let speeds = Basic::parse(r#"muls_per_s 1e14
memory_bytes_per_s 2e12
bytes_per_s.load 1e11
latency.nvswitch 1e-6
latency.ib 1e-6"#).unwrap();
    let page = Page::new("plan", &system(PLAN)).unwrap().speeds("in my.constants", &speeds).html().unwrap();
    let data = data(&page);
    let clocks = &data["clocks"];
    let at: Vec<_> = clocks[1]["exposed"].as_array().unwrap().iter().map(|e| (&data["lines"][e["line"].as_u64().unwrap() as usize]["at"], e["seconds"].as_f64().unwrap() > 0.0)).collect();
    assert_eq!(at, [(&json!("nvswitch:ar1"), true), (&json!("ib:sd1"), true)]);
    assert!(clocks[0]["exposed"].is_null() && clocks[2]["exposed"].is_null());
}

/// What only one placement has is known if all placements are.
#[test_case(Some("place net on G:\n  # small\n  chip: h\n"), json!([["chip: h"], []]); "both placements")]
#[test_case(None, json!([null, null]); "one is not known")]
fn several_plans(placement: Option<&str>, own: Value) {
    let (one, two) = (system(PLAN), system(&PLAN.replace("order=[0 1]", "order=[1 0]")));
    let first = Page::new("out/a.system.moonlet", &one).unwrap();
    let pages = [if let Some(p) = placement { first.placement(p) } else { first }, Page::new("out/b.system.moonlet", &two).unwrap().placement("place net on G:")];
    let page = side_by_side(&pages).unwrap();
    let all: Value = serde_json::from_str(json(&page)).unwrap();
    assert_eq!(json!([all[0]["name"], all[1]["name"]]), json!(["a", "b"]));
    assert_eq!(json!([all[0]["own"], all[1]["own"]]), own);
    assert!(page.contains("<title>out/a.system.moonlet and out/b.system.moonlet</title>") && page.contains("<h1>a and b</h1>"));
}

/// Two plans of one model can load it in other pieces, but they read and return the same.
#[test_case("W", "V" => "a and b are not plans of the same model: only a reads `W`"; "another tensor")]
#[test_case("return y", "return y, W" => "a and b are not plans of the same model: only b returns `W : {h:4, o:2}`"; "one more result")]
#[test_case("o:2}", "o:3}" => "a and b are not plans of the same model: only a returns `y : {tok:8, o:2}`"; "another size")]
#[test_case("order=[0 1]", "order=[1 0]" => ""; "another order")]
fn same_model(is: &str, becomes: &str) -> String {
    assert!(PLAN.contains(is));
    let (one, two) = (system(PLAN), system(&PLAN.replace(is, becomes)));
    side_by_side(&[Page::new("a", &one).unwrap(), Page::new("b", &two).unwrap()]).err().map_or(String::new(), |e| e.to_string())
}

/// Names of files, reasons and printed times are text. Nothing of them can end the script, and nothing takes the place of another part.
#[test]
fn text_stays_text() {
    let system = system(PLAN);
    let bad = "</script><img src=x onerror=alert(1)><!--&\"";
    let printed = format!("{{\"warning\": \"{bad}");
    let page = Page::new(bad, &system).unwrap().measured(bad, &printed).placement(bad).why([("nvswitch:ar1".to_string(), bad.to_string())]).html().unwrap();
    assert!(!page.contains("<img") && !page.contains("&\""));
    assert_eq!((page.matches("</script>").count(), page.matches("<script").count()), (2, 2));
    assert!(json(&page).contains("\\u003cimg") && !json(&page).contains(['<', '>', '&']));
    assert_eq!(find(&data(&page), "lines", "at", "nvswitch:ar1")["why"], bad);
    assert!(page.contains("<title>&lt;/script&gt;&lt;img"));
}

#[test]
fn what_the_page_is_called() {
    let page = Page::new("my.system.moonlet", &system(PLAN)).unwrap().html().unwrap();
    assert!(page.contains("<h1>my.system.moonlet</h1><p>4 chips: 2 nodes × 2 chips. 5 lines</p>"), "{}", &page[page.find("<header>").unwrap()..][..300]);
}

#[test]
fn a_file_by_itself() {
    let page = Page::new("plan", &system(PLAN)).unwrap().html().unwrap();
    assert!(page.contains("content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:\""));
    let addresses: Vec<&str> = page.match_indices("://").map(|(k, _)| &page[k..page.len().min(k + 21)]).collect();
    assert_eq!(addresses, ["://www.w3.org/2000/sv"], "only the name of SVG");
    assert!(["<link", " src=", "@import", "url(http", "fetch(", "innerHTML"].iter().all(|w| !page.contains(w)));
}

fn repeated(rounds: usize) -> String {
    format!("  chip:ld1: load x ← ext → x : {{h:4}} f32 ^
  chip:lp1: loop l:{rounds} carry a=x → y : {{h:4}} f32 ^  after(chip:ld1)
    chip:e1@l: silu a[h] → b@l : {{h:4}} f32 ^
    yield b@l
  return y
")
}

/// One more than the rounds: the load.
#[test_case(3 => Ok(4); "written out")]
#[test_case(24_999 => Ok(25_000); "as many as there can be")]
#[test_case(25_000 => Err("the plan has 25001 lines if the rounds of its loops are written out, and a page can show at most 25000. For a page, compile the model with fewer layers".to_string()); "too many")]
fn rounds(n: usize) -> Result<usize, String> {
    let system = system(&repeated(n));
    let page = Page::new("plan", &system).map_err(|e| e.to_string())?.html().unwrap();
    Ok(data(&page)["lines"].as_array().unwrap().len())
}

const IN_ROUNDS: &str = "  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^
  chip:lp1: loop i:2 ahead=1 → y : {tok:8, h:4} f32 ^, z.p : {h:4} f32 ^node +chip  after(chip:ld1)
    chip:e1: silu x[tok/(i·chip), h] → a : {tok:8/(i·chip), h:4} f32 ^node
    nvswitch:ag1: all_gather a group=chip axis=tok order=[0 1] → b : {tok:8/i, h:4} f32 ^  after(chip:e1)
    chip:r1: sum a[tok/(i·chip), h] over=tok → c : {h:4} f32 +i +chip ^node  after(chip:e1)
    yield b, c
  nvswitch:ar1: all_reduce z.p group=chip op=sum order=[0 1] → z : {h:4} f32 ^  after(chip:lp1)
  return y, z
";

#[test_case("a", 1, json!([[4, 6], null, [6, 8], null]); "divided over rounds, then chips")]
#[test_case("c", 1, json!([[0, 4], [2, 4], [0, 4], [3, 4]]); "a part of a sum over rounds and chips")]
#[test_case("y", 0, json!([[0, 8], null]); "what the loop puts together")]
fn pieces_of_rounds(value: &str, round: usize, is: Value) {
    let page = Page::new("plan", &system(IN_ROUNDS)).unwrap().html().unwrap();
    let data = data(&page);
    let v = data["values"].as_array().unwrap().iter().filter(|v| v["name"] == value).nth(round).unwrap();
    let has: Vec<Value> = v["has"].as_array().unwrap().iter().flat_map(|h| [h["cells"][0].clone(), h["part"].clone()]).collect();
    assert_eq!(json!(has), is, "{v}");
    assert_eq!(data["along"], "tok");
}

#[test]
fn lines_of_rounds() {
    let page = Page::new("plan", &system(IN_ROUNDS)).unwrap().html().unwrap();
    assert!(page.contains("8 lines"), "without the loop");
    let data = data(&page);
    let lines = data["lines"].as_array().unwrap();
    let e1: Vec<_> = lines.iter().filter(|l| l["at"] == "chip:e1").map(|l| (&l["piece"], &l["rounds"])).collect();
    assert_eq!(e1, [(&json!(0), &json!([[8, 0]])), (&json!(1), &json!([[8, 1]]))]);
    let of = &lines[8];
    assert_eq!((&of["does"], &of["loop"]["count"], &of["loop"]["ahead"], &of["after"], &of["bytes"]), (&json!("loop"), &json!(2), &json!(1), &json!([0]), &json!(144)));
}
