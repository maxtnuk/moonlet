//! `moonlet run` with several programs in one file, for different kinds of devices.

mod common;

use common::*;
use moonlet_runtime::{npy, Format};
use std::path::{Path, PathBuf};
use std::process::Command;
use test_case::test_case;

/// Exit code, standard output, standard error.
fn moonlet(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(MOONLET).args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
}

struct Case {
    dir: PathBuf,
    parts: PathBuf,
    inputs: PathBuf,
    matrices: Vec<(String, moonlet_runtime::Tensor)>,
}

fn case(name: &str, text: &str, seed: u64) -> Case {
    let dir = folder(&format!("sections-{name}"));
    let (inputs, matrices) = inputs(&dir, text, seed);
    Case { parts: split(&dir, text), inputs, matrices, dir }
}

impl Case {
    fn run(&self, more: &[&str]) -> (i32, String, String) {
        let out = self.dir.join("out");
        moonlet(&[&["run", s(&self.parts), "--inputs", s(&self.inputs), "--results", s(&out)][..], more].concat())
    }
    fn alone(&self, device: &str, recording: &Path) -> (i32, String, String) {
        moonlet(&["run", s(&self.parts), "--inputs", s(&self.inputs), "--results", s(&self.dir.join("alone")), "--device", device, "--replay", s(recording)])
    }
}

/// Three processes: the two chips are devices 0 and 1, the CPU is device 2.
#[test]
fn a_cpu_prepares_what_two_chips_use() {
    for seed in 1..=5 {
        let c = case("prep-train", PREP_TRAIN, seed);
        let recording = c.dir.join("recording");
        let (code, out, err) = c.run(&["--record", s(&recording)]);
        assert_eq!((code, err.as_str()), (0, ""), "{out}");
        assert!(out.starts_with("3 devices, one process each: "), "{out}");
        compare(&npy::read(&c.dir.join("out/y.npy"), &[8, 16], &Format::f64()).unwrap(), &c.matrices, &["raw", "P", "W"]).unwrap();

        // every device alone; the CPU, the only device of its program, receives nothing
        for device in ["0", "1"] {
            let (code, _, err) = c.alone(device, &recording);
            assert_eq!(code, 0, "{err}");
            let file = format!("y.device{device}.npy");
            assert!(std::fs::read(c.dir.join("alone").join(&file)).unwrap() == std::fs::read(c.dir.join("out").join(&file)).unwrap());
        }
        let received: Vec<_> = std::fs::read_dir(recording.join("device2")).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(received, ["recording.txt"]);
        let (code, out, err) = c.alone("2", &recording);
        assert!(code == 0 && out.contains("device 2 returns nothing"), "{out}{err}");
        assert!(recording.join("device0/train.pcie.mv1.npy").exists());
        std::fs::remove_dir_all(&c.dir).unwrap();
    }
}

#[test]
fn two_programs_that_send_to_each_other_end() {
    let c = case("there-and-back", THERE_AND_BACK, 3);
    let (code, out, err) = c.run(&["--timeout", "5"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    compare(&npy::read(&c.dir.join("out/z.npy"), &[8, 6], &Format::f64()).unwrap(), &c.matrices, &["p", "A", "B", "C"]).unwrap();
}

#[test]
fn inputs_are_looked_for_in_the_folder_of_the_program() {
    let c = case("inputs", PREP_TRAIN, 1);
    std::fs::rename(c.inputs.join("train/W.npy"), c.inputs.join("W.npy")).unwrap();
    let (code, _, err) = c.run(&[]);
    assert!(code == 1 && err.contains("train/W.npy: No such file"), "{err}");
}

#[test_case(&["--device-program", "gpu=x"], 1, "no device of this run is a gpu"; "a kind that no device has")]
#[test_case(&["--device-program", "cpu"], 2, "--device-program needs <kind>=<file>: cpu"; "no file")]
#[test_case(&["--device-program", "cpu=x", "--device-program", "cpu=y"], 2, "names the same kind twice"; "a kind twice")]
#[test_case(&["--device-program", "cpu=/no/such/file"], 1, "cannot start device 2 (/no/such/file): No such file"; "a file that is not there")]
#[test_case(&["--device-program", "cpu=false"], 1, "the run failed: device "; "a program that fails")]
fn device_programs_are_checked(args: &[&str], code: i32, why: &str) {
    let c = case(&this_test(), PREP_TRAIN, 1);
    let (got, _, err) = c.run(args);
    assert!(got == code && err.contains(why), "{got}: {err}");
    assert!(!c.dir.join("out").exists());
}

#[test]
fn device_programs_are_for_a_run_of_all_devices() {
    let c = case("programs-one", PREP_TRAIN, 1);
    let (code, _, err) = c.run(&["--device-program", "cpu=x", "--device", "2", "--join", "127.0.0.1:1"]);
    assert!(code == 2 && err.starts_with("usage:"), "{err}");
}

/// The same program as the built-in one, for one kind.
#[test]
fn a_device_program_for_one_kind() {
    let c = case("programs", PREP_TRAIN, 1);
    let (code, _, err) = c.run(&["--device-program", &format!("cpu={MOONLET}")]);
    assert_eq!(code, 0, "{err}");
}

/// The CPU is busy for a long time when it, or a chip that waits for it, is killed.
#[cfg(target_os = "linux")]
#[test_case(2, &["train/pcie:mv1: device 2 closed its connection", "device 2 (signal: 9 (SIGKILL))"]; "the cpu that computes")]
#[test_case(0, &["device 0 (signal: 9 (SIGKILL))"]; "a chip that waits")]
fn if_a_device_of_one_program_is_killed_the_other_program_stops(victim: usize, whys: &[&str]) {
    use std::io::{BufRead, BufReader, Read};
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let text = PREP_TRAIN.replace("tok:8", "tok:2000").replace("feat:6", "feat:2000").replace("hidden:4", "hidden:2000");
    let runs = |pid: &str| std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.rsplit(')').next().unwrap().trim().starts_with('Z'));
    let c = case(&this_test(), &text, 1);
    let mut run = Command::new(MOONLET)
        .args(["run", s(&c.parts), "--inputs", s(&c.inputs), "--results", s(&c.dir.join("out"))])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(run.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let ids: Vec<_> = line.trim().split_once("each: ").unwrap().1.split(' ').map(str::to_string).collect();
    // the devices meet within a moment, and then the CPU multiplies for much longer than this
    std::thread::sleep(Duration::from_millis(1500));
    assert!(run.try_wait().unwrap().is_none() && ids.iter().all(|p| runs(p)), "too fast for this test");
    assert!(Command::new("kill").args(["-KILL", &ids[victim]]).status().unwrap().success());
    let start = Instant::now();
    while run.try_wait().unwrap().is_none() {
        assert!(start.elapsed() < Duration::from_secs(5), "the rest did not stop");
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut err = String::new();
    run.stderr.take().unwrap().read_to_string(&mut err).unwrap();
    whys.iter().for_each(|w| assert!(err.contains(w), "{w}: {err}"));
    assert!(!ids.iter().any(|p| runs(p)) && !c.dir.join("out").exists());
    std::fs::remove_dir_all(&c.dir).unwrap();
}
