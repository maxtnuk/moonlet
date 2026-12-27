//! `moonlet run --times`: it points at the instruction that takes long, and at the device that others wait for.

mod common;

use common::*;
use std::path::Path;
use std::process::Command;
use test_case::test_case;

/// Runs `moonlet run --times`. Returns the last line, which is JSON.
fn time(test: &str, args: &[&str]) -> String {
    let tmp = folder(&format!("time-tmp-{test}"));
    let o = Command::new(MOONLET).args(["run", "--times"]).args(args).env("TMPDIR", &tmp).output().unwrap();
    let (out, err) = (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap());
    assert!(o.status.success() && err.is_empty(), "{out}{err}");
    assert!(out.starts_with("These are times of this computer") && out.contains("not the times of the hardware"), "{out}");
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0);
    let json = out.lines().last().unwrap().to_string();
    from_one_run(&json);
    json
}

/// When each line began and ended is from a single run: a line begins after the one before it on the same device, and the first one at 0.
fn from_one_run(json: &str) {
    let mut last = std::collections::HashMap::new();
    let mut first = f64::MAX;
    for row in json.split("{\"device\": ").filter(|r| r.contains("\"middle_run_us\": ")) {
        let device = row.split(',').next().unwrap();
        let (began, ended) = row.split_once("\"middle_run_us\": [").unwrap().1.split_once(']').unwrap().0.split_once(", ").unwrap();
        let (began, ended): (f64, f64) = (began.parse().unwrap(), ended.parse().unwrap());
        assert!(last.insert(device, ended).unwrap_or(0.0) <= began && began <= ended, "{row}\n{json}");
        first = first.min(began);
    }
    assert!(!last.is_empty() && first >= 0.0, "{json}");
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

#[test_case(&["--times"], "the inputs are missing: `--inputs` or `--random`"; "no inputs")]
#[test_case(&["--times", "--random", "1,2"], "`--times` takes one seed"; "two seeds")]
#[test_case(&["--times", "--random", "1", "--repeat", "0"], "`--repeat` needs a number of runs: 0"; "no repeats")]
#[test_case(&["--times", "--random", "1", "--built", "b"], "`--built` does not go with `--times`"; "times of executables")]
#[test_case(&["--random", "1", "--results", "o"], "`--random` is only for `--times`"; "random inputs without times")]
#[test_case(&["--inputs", "i", "--results", "o", "--repeat", "3"], "`--repeat` is only for `--times`"; "several runs without times")]
#[test_case(&["--inputs", "i", "--results", "o", "--values", "v"], "these options do not go together"; "values of a run")]
#[test_case(&["--times", "--random", "1"], "x.system.moonlet: No such file"; "a file that is not there")]
fn wrong_use_is_an_error(args: &[&str], says: &str) {
    let dir = folder(&format!("time-wrong-{}", args.concat()));
    let file = dir.join("x.system.moonlet");
    if !says.contains("No such file") {
        std::fs::write(&file, system("hidden-chip")).unwrap();
    }
    let (code, out, err) = moonlet(&[&["run", s(&file)], args].concat());
    assert!(code == 2 && out.is_empty() && err.contains(says), "{code}: {out}{err}");
}

/// The exit code is 2, as for `split` and `compile`: this is wrong use, and no run that failed.
#[test_case(&["--inputs", "i", "--results", "there"]; "results")]
#[test_case(&["--inputs", "i", "--results", "new", "--record", "there"]; "a recording")]
#[test_case(&["--times", "--random", "1", "--results", "there"]; "results with times")]
fn a_folder_that_is_there_is_not_written(args: &[&str]) {
    let dir = folder(&this_test());
    std::fs::write(dir.join("x.system.moonlet"), system("hidden-chip")).unwrap();
    std::fs::create_dir(dir.join("there")).unwrap();
    let (code, out, err) = output(tool(&[&["run", "x.system.moonlet"], args].concat()).current_dir(&dir));
    assert!(code == 2 && out.is_empty() && err.contains("there already exists"), "{code}: {out}{err}");
}

/// The results are those of a run without clocks.
#[test]
fn the_results_can_be_kept() {
    let c = Case::new("time-results", &system("hidden-chip"), 1);
    let file = s(&c.parts.join("system.moonlet")).to_string();
    let new = |n: &str| s(&c.dir.join(n)).to_string();
    let (once, timed) = (new("once"), new("timed"));
    let (code, _, err) = moonlet(&["run", &file, "--inputs", s(&c.inputs), "--results", &once]);
    assert_eq!(code, 0, "{err}");
    time("results", &[&file, "--inputs", s(&c.inputs), "--results", &timed, "--repeat", "2"]);
    let y = |dir: &str| std::fs::read(Path::new(dir).join("y.npy")).unwrap();
    assert!(y(&once) == y(&timed));
}
