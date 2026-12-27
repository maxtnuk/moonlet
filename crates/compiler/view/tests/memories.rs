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
    let shown: Vec<_> = data["memories"].as_array().unwrap().iter().zip(data["clocks"][0]["filled"]["of"].as_array().unwrap()).map(|(m, of)| {
        let most = data["clocks"][0]["filled"]["each"][of.as_array().unwrap()[0].as_u64().unwrap() as usize]["bytes"].as_array().unwrap().iter().filter_map(Value::as_u64).max();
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

/// Every clock has its own times for what is in the memories.
#[test]
fn times() {
    let system = system();
    let page = Page::new("rounds", &system).unwrap();
    let speeds = |more: &str| Basic::parse(&format!("muls_per_s 1e14\nmemory_bytes_per_s 2e12\nbytes_per_s.load 1e11\nlatency.noc 1e-6\n{more}")).unwrap();
    let data = data(&page.clone().speeds("in my.constants", &speeds("memory_bytes_per_s.scratch 1e13")).html().unwrap());
    for c in data["clocks"].as_array().unwrap() {
        let begins: Vec<f64> = c["spans"].as_array().unwrap().iter().flat_map(|s| s.as_array().unwrap()).flat_map(|s| [s[0].as_f64().unwrap(), s[1].as_f64().unwrap()]).collect();
        let changes = c["filled"]["each"].as_array().unwrap().iter().flat_map(|f| f["at"].as_array().unwrap());
        assert!(changes.map(|t| t.as_f64().unwrap()).all(|t| begins.contains(&t)));
    }
    let missing = page.speeds("in my.constants", &speeds("")).html().unwrap_err().to_string();
    assert_eq!(missing, "`core:m1` has no time: the constants have no `memory_bytes_per_s.scratch`, how much a device reads and writes there in a second: add the line `memory_bytes_per_s.scratch <bytes per second>`");
}

#[test]
fn measured_times_are_of_other_memories() {
    let system = system();
    let e = Page::new("rounds", &system).unwrap().measured("my.times", "{\"warning\": \"w\", \"instructions\": []}").html().unwrap_err();
    assert!(e.to_string().starts_with("the times in my.times do not go with this plan: it has several memories"), "{e}");
}
