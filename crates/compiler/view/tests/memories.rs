//! Plans with values in several memories.

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_view::Page;
use serde_json::{json, Value};

fn system() -> System {
    System::parse("rounds", include_str!("../../../moonlet/tests/corpus/memory/rounds.system.moonlet")).unwrap()
}

fn data(page: &str) -> Value {
    let json = page.split_once("<script id=\"data\" type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0;
    serde_json::from_str::<Value>(json).unwrap()[0].take()
}

/// The numbers of `moonlet check --memory`.
#[test]
fn the_most_is_that_of_the_check() {
    let system = system();
    let data = data(&Page::new("rounds", &system).unwrap().html().unwrap());
    let peaks: Vec<_> = system.verify().unwrap().peaks.iter().map(|p| json!([p.memory.to_string(), p.size, p.bytes])).collect();
    let shown: Vec<_> = data["memories"]["all"].as_array().unwrap().iter().map(|m| {
        let most = m["each"][0]["bytes"].as_array().unwrap().iter().filter_map(Value::as_u64).max();
        json!([m["name"], m["size"], most])
    }).collect();
    assert_eq!(shown, peaks);
}

/// Also a load, which has no step in other plans.
#[test]
fn every_line_has_a_step_of_its_own() {
    let data = data(&Page::new("rounds", &system()).unwrap().html().unwrap());
    let clocks = data["clocks"].as_array().unwrap();
    let begins: Vec<_> = clocks[0]["spans"].as_array().unwrap().iter().map(|s| s[0][0].as_f64().unwrap() as usize).collect();
    assert_eq!((clocks.len(), begins), (1, (0..16).collect()));
}

#[test]
fn no_times() {
    let system = system();
    let page = Page::new("rounds", &system).unwrap();
    let speeds = Basic::parse("muls_per_s 1e14\nmemory_bytes_per_s 2e12\nbytes_per_s.load 1e11\nlatency.noc 1e-6").unwrap();
    for asked in [page.clone().speeds("my.constants", &speeds), page.measured("my.times", "{\"warning\": \"w\", \"instructions\": []}")] {
        assert_eq!(asked.html().unwrap_err().to_string(), "W.s is in scratch, and only values in the default memory are supported");
    }
}
