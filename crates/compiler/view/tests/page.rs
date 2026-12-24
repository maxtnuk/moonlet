//! What is counted for the page, and what is put around it. What the script draws of it is not tested here.

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_view::{side_by_side, Error, Page};
use test_case::test_case;

const CHIPS: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n";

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

/// The JSON of a page.
fn data(page: &str) -> &str {
    page.split_once("<script type=\"application/json\" id=\"data\">").unwrap().1.split_once("</script>").unwrap().0
}

/// The line of the JSON that begins like this.
fn row<'a>(page: &'a str, what: &str) -> &'a str {
    data(page).lines().find(|l| l.contains(what)).unwrap_or_else(|| panic!("no {what} in {}", data(page)))
}

#[test_case("x", r#"[{"devices": [0], "cells": [[0, 8], [0, 2]], "part": null, "bytes": 64}, {"devices": [1], "cells": [[0, 8], [2, 4]], "part": null, "bytes": 64}]"#; "a piece each, and node 1 has nothing")]
#[test_case("y.p", r#"[{"devices": [0], "cells": [[0, 8], [0, 2]], "part": [0, 2], "bytes": 64}, {"devices": [1], "cells": [[0, 8], [0, 2]], "part": [1, 2], "bytes": 64}]"#; "parts of a sum")]
#[test_case("y", r#"[{"devices": [2, 3], "cells": [[0, 8], [0, 2]], "part": null, "bytes": 64}]"#; "all of it, on the other node")]
fn who_has_what(value: &str, has: &str) {
    let system = system(PLAN);
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    let row = row(&page, &format!("{{\"name\": \"{value}\", \"type\""));
    assert!(row.contains(&format!("\"has\": {has}")), "{row}");
}

/// Every communication says over which level it is, and which devices are in a group: the first two, then the next two.
#[test_case("ib:sd1", r#""level": "node""#, r#""devices": [0, 2, 1, 3], "group": 2"#; "a send")]
#[test_case("nvswitch:ar1", r#""level": "chip", "order": "[0 1]""#, r#""devices": [0, 1], "group": 2"#; "a sum")]
fn groups(line: &str, level: &str, devices: &str) {
    let system = system(PLAN);
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    let row = row(&page, &format!("\"at\": \"{line}\""));
    assert!(row.contains(level) && row.contains(devices), "{row}");
}

/// By these the script knows how long a value is there. The values are x, W, y.p, y.s and y.
#[test]
fn what_is_read() {
    let page = Page::new("plan", &system(PLAN)).unwrap().html().unwrap();
    assert!(row(&page, "\"at\": \"chip:m1\"").contains(r#""reads": [0, 1], "makes": [2]"#));
    assert!(data(&page).contains("\"returns\": [4]"));
}

/// Where a piece is in the axis that was cut.
#[test]
fn pieces() {
    let system = system("  chip:ld1: load x ← ext → x : {tok:8, h:4} f32 ^
  chip:e1: cut x[tok, h] tok→t:2 from=0 → a : {t:2, h:4} f32 ^  after(chip:ld1)
  chip:e2: cut x[tok, h] tok→t:2 from=6 → b : {t:2, h:4} f32 ^  after(chip:ld1)
  chip:e3: silu b[t, h] → c : {t:2, h:4} f32 ^  after(chip:e2)
  return a, c
");
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    assert!(data(&page).contains("\"along\": \"tok\""));
    assert!(row(&page, "{\"name\": \"c\"").contains(r#""window": ["tok", 6, 8]"#));
    assert!(row(&page, "\"at\": \"chip:e3\"").contains("\"piece\": 1"));
}

#[test]
fn times() {
    let system = system(PLAN);
    let page = |constants: &str| {
        let speeds = Basic::parse(&format!("muls_per_s 1e14\nmemory_bytes_per_s 2e12\nbytes_per_s.load 1e11\n{constants}")).unwrap();
        Page::new("plan", &system).unwrap().speeds("my.constants", &speeds).html()
    };
    let all = page("latency.nvswitch 1e-6\nlatency.ib 1e-6").unwrap();
    assert_eq!(data(&all).matches("{\"id\": \"estimate\", \"speeds\": \"my.constants\"").count(), 2);
    let missing = page("latency.nvswitch 1e-6").unwrap_err();
    assert!(matches!(&missing, Error::NoTime { line, .. } if line == "ib:sd1"), "{missing}");
    // without speeds, there is only the order
    let page = Page::new("plan", &system).unwrap().html().unwrap();
    assert!(data(&page).contains("{\"id\": \"order\"") && !data(&page).contains("estimate"));
}

#[test]
fn measured() {
    let system = system(PLAN);
    let page = |printed: &str| Page::new("plan", &system).unwrap().measured("my.times", printed).html();
    let row = "{\"warning\": \"w\", \"instructions\": []}";
    assert!(data(&page(&format!("a table\n{row}\n")).unwrap()).contains(r#""file": "my.times", "json": "{\"warning\""#));
    assert_eq!(page("a table\n").unwrap_err(), Error::NoTimes { file: "my.times".to_string() });
}

/// Why a line is not hidden is what `moonlet-cost` says, and only the estimate with overlap knows it.
#[test]
fn not_hidden() {
    let speeds = Basic::parse("muls_per_s 1e14\nmemory_bytes_per_s 2e12\nbytes_per_s.load 1e11\nlatency.nvswitch 1e-6\nlatency.ib 1e-6").unwrap();
    let page = Page::new("plan", &system(PLAN)).unwrap().speeds("my.constants", &speeds).html().unwrap();
    let clock = |what: &str| row(&page, what).to_string();
    let found = clock("\"id\": \"estimate\", \"speeds\": \"my.constants\", \"overlap\": true");
    assert!(found.contains("\"exposed\": [{\"at\": \"nvswitch:ar1\", \"seconds\": ") && found.contains("{\"at\": \"ib:sd1\""), "{found}");
    for other in ["\"overlap\": false", "\"id\": \"order\""] {
        assert!(clock(other).contains("\"exposed\": null"), "{other}");
    }
}

/// Every plan has its own data, in the order in which they were given, with the placement that it was made from.
#[test]
fn several_plans() {
    let (one, two) = (system(PLAN), system(&PLAN.replace("order=[0 1]", "order=[1 0]")));
    let pages = [Page::new("a", &one).unwrap().placement("place net on G:\n  chip: h\n"), Page::new("b", &two).unwrap()];
    let page = side_by_side(&pages).unwrap();
    let places: Vec<_> = data(&page).lines().filter(|l| l.contains("\"file\": ") || l.starts_with("\"placement\"")).map(|l| l.trim_start_matches('[')).collect();
    assert_eq!(places, ["{\"file\": \"a\",", "\"placement\": \"place net on G:\\u000a  chip: h\\u000a\",", "{\"file\": \"b\",", "\"placement\": null,"]);
    assert!(page.contains("<title>a and b</title>"));
}

/// Two plans of one model can load it in other pieces, but they read and return the same.
#[test_case("W", "V" => "a and b are not plans of the same model: only a reads W"; "another tensor")]
#[test_case("return y", "return y, W" => "a and b are not plans of the same model: only b returns W : {h:4, o:2}"; "one more result")]
#[test_case("o:2}", "o:3}" => "a and b are not plans of the same model: only a returns y : {tok:8, o:2}"; "another size")]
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
    let bad = "</script><img src=x onerror=alert(1)>/*SCRIPT*/<!--TITLE-->&\"";
    let printed = format!("{{\"warning\": \"{bad}");
    let page = Page::new(bad, &system).unwrap().measured(bad, &printed).placement(bad).why([("nvswitch:ar1".to_string(), bad.to_string())]).html().unwrap();
    assert!(!page.contains("<img") && !page.contains("&\""));
    assert_eq!((page.matches("</script>").count(), page.matches("<script").count()), (2, 2));
    assert!(row(&page, "\"at\": \"nvswitch:ar1\"").contains("\\u003cimg"));
    assert!(page.contains("<title>&lt;/script&gt;&lt;img"));
}

/// The page may ask for nothing from outside.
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

/// The load and one line for each round.
#[test_case(3 => Ok(4); "written out")]
#[test_case(9999 => Ok(10000); "as many as there can be")]
#[test_case(10000 => Err("the plan has 10001 lines if the rounds of its loops are written out, and a page can show at most 10000. For a page, compile the model with fewer layers".to_string()); "too many")]
fn rounds(n: usize) -> Result<usize, String> {
    let system = system(&repeated(n));
    let page = Page::new("plan", &system).map_err(|e| e.to_string())?.html().unwrap();
    Ok(data(&page).matches("\"at\": ").count())
}
