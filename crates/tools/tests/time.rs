//! `moonlet time`: it points at the instruction that takes long, and at the device that others wait for.

mod common;

use common::*;
use std::path::Path;
use std::process::Command;
use test_case::test_case;

/// The last line, which is JSON.
fn time(test: &str, args: &[&str]) -> String {
    let tmp = folder(&format!("time-tmp-{test}"));
    let o = Command::new(MOONLET).arg("time").args(args).env("TMPDIR", &tmp).output().unwrap();
    let (out, err) = (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap());
    assert!(o.status.success() && err.is_empty(), "{out}{err}");
    assert!(out.starts_with("These are times of this computer") && out.contains("not the times of the hardware"), "{out}");
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0);
    out.lines().last().unwrap().to_string()
}

/// What stands after the first `key` that comes after `start`, up to a comma or bracket.
#[track_caller]
fn field<'a>(json: &'a str, start: &str, key: &str) -> &'a str {
    let rest = json.split_once(start).unwrap_or_else(|| panic!("{start}: {json}")).1;
    let rest = rest.split_once(&format!("\"{key}\": ")).unwrap_or_else(|| panic!("{key}: {json}")).1;
    let rest = rest.strip_prefix("{\"median\": ").unwrap_or(rest);
    rest.split([',', '}']).next().unwrap()
}

fn number(json: &str, start: &str, key: &str) -> f64 {
    field(json, start, key).parse().unwrap()
}

fn row(device: usize, instruction: &str) -> String {
    format!("{{\"device\": {device}, \"instruction\": \"{instruction}\", \"op\"")
}

/// Device 0 multiplies, device 1 multiplies the result, and device 0 gets it back.
#[test]
fn the_long_instruction_and_who_waits_for_it_are_named() {
    let dir = folder("time-long");
    let file = dir.join("system.moonlet");
    for (sizes, long, waits) in [
        (["tok:200", "a:4", "b:200", "c:200"], (1, "chip:m2"), (0, "nvswitch:sd2")),
        (["tok:200", "a:200", "b:200", "c:6"], (0, "chip:m1"), (1, "nvswitch:sd1")),
    ] {
        let text = ["tok:8", "a:4", "b:5", "c:6"].iter().zip(sizes).fold(system("there-and-back"), |t, (from, to)| t.replace(from, to));
        std::fs::write(&file, text).unwrap();
        let json = time("long", &[s(&file), "--random", "1", "--repeat", "3"]);
        assert_eq!((field(&json, "\"longest\"", "device"), field(&json, "\"longest\"", "instruction")), (long.0.to_string().as_str(), format!("\"{}\"", long.1).as_str()), "{json}");
        let took = number(&json, &row(long.0, long.1), "own_us");
        let waited = number(&json, &row(waits.0, waits.1), "waiting_us");
        assert!(waited > took / 2.0, "waited {waited} for {took}: {json}");
        assert_eq!(field(&json, &row(waits.0, waits.1), "waits_for"), long.0.to_string());
        assert!(number(&json, "", "whole_us") >= took && number(&json, "", "whole_without_clocks_us") > 0.0, "{json}");
    }
}

/// The ids are numbers of rows, or the run would stop.
#[test]
fn a_lookup_has_a_time() {
    let dir = folder("time-lookup");
    let file = dir.join("system.moonlet");
    std::fs::write(&file, VOCAB).unwrap();
    let json = time("lookup", &[s(&file), "--random", "1", "--repeat", "2"]);
    assert!(number(&json, &row(3, "chip:e1"), "time_us") > 0.0, "{json}");
}

/// A folder of `moonlet split` and the system file give the same lines, also with named programs.
#[test]
fn every_instruction_of_every_device_has_a_time() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let (file, dir) = (examples.join("prep-2-chips.system.moonlet"), folder("time-prep"));
    let parts = split(&dir, &std::fs::read_to_string(&file).unwrap());
    for system in [&file, &parts] {
        let json = time("every", &[s(system), "--random", "1", "--repeat", "2"]);
        for (device, instruction, does) in [
            (0, "train/pcie:mv1", "receive"),
            (0, "train/chip:ld1", "read file"),
            (0, "train/chip:m1", "compute"),
            (1, "train/nvswitch:ar1", "collective"),
            (2, "prep/cpu:m1", "compute"),
            (2, "train/pcie:mv1", "send"),
        ] {
            assert_eq!(field(&json, &row(device, instruction), "does"), format!("\"{does}\""));
            assert!(number(&json, &row(device, instruction), "time_us") > 0.0, "{json}");
        }
        assert_eq!(json.matches("\"does\"").count(), 12);
        // the CPU holds raw 8 × 6, P 6 × 4 and x 8 × 4 at once
        assert_eq!(field(&json, "{\"device\": 2, \"all_us\"", "value_bytes_peak"), ((48 + 24 + 32) * 8).to_string());
        #[cfg(target_os = "linux")]
        assert!(number(&json, "{\"device\": 2, \"all_us\"", "process_bytes_peak") > 1e5);
    }
    // stages, padding and 18 devices
    for case in ["stage-2", "hidden-ffn-rack3"] {
        std::fs::write(dir.join("case.system.moonlet"), system(case)).unwrap();
        time("every", &[s(&dir.join("case.system.moonlet")), "--random", "1", "--repeat", "1"]);
    }
}

#[test_case(&["time"], 2; "nothing else")]
#[test_case(&["time", "x"], 2; "no inputs")]
#[test_case(&["time", "x", "--random", "1,2"], 2; "two seeds")]
#[test_case(&["time", "x", "--random", "1", "--repeat", "0"], 2; "no repeats")]
#[test_case(&["run", "x", "--inputs", "i", "--results", "o", "--values", "v"], 2; "values of a run")]
#[test_case(&["time", "/no/such/file", "--random", "1"], 1; "a file that is not there")]
fn wrong_use_is_an_error(args: &[&str], code: i32) {
    assert_eq!(Command::new(MOONLET).args(args).output().unwrap().status.code(), Some(code));
}
