//! `moonlet run`: one process per device, with real communication between them.

mod common;

use common::*;
use moonlet::System;
use moonlet_runtime::{npy, whole_shape, Format, Tensor};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};
use test_case::test_case;

/// One test at a time, so that there are never more processes than devices of one or two runs.
fn alone() -> MutexGuard<'static, ()> {
    static GATE: Mutex<()> = Mutex::new(());
    GATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn case(name: &str, text: &str, seed: u64) -> Case {
    Case::new(&format!("run-{name}-{seed}"), text, seed)
}

impl Case {
    /// Arguments for all devices.
    fn args<'a>(&'a self, results: &'a Path) -> Vec<&'a str> {
        vec!["run", s(&self.parts), "--inputs", s(&self.inputs), "--results", s(results), "--timeout", PATIENCE]
    }

    /// Starts one device by itself, as a cluster manager would.
    fn device(&self, device: &str, at: &str, timeout: &str) -> Child {
        let out = self.dir.join("devices");
        let mut args = self.args(&out);
        args.pop();
        args.extend([timeout, "--device", device, "--join", at]);
        Command::new(MOONLET).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
    }
}

/// A process that has to end is given so long. It never takes that long: a computer that is busy with other programs does.
const SOON: Duration = Duration::from_secs(30);

/// The address that device 0 prints. Leaves its output open.
fn address(host: &mut Child) -> (String, impl Read + use<>) {
    let mut out = BufReader::new(host.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    (line.trim().strip_prefix("device 0 listens at ").unwrap_or_else(|| panic!("{line}")).to_string(), out)
}

/// Waits for a process that must fail, and returns its errors.
#[track_caller]
fn fails(mut c: Child) -> String {
    let start = Instant::now();
    loop {
        if let Some(status) = c.try_wait().unwrap() {
            let mut err = String::new();
            c.stderr.take().unwrap().read_to_string(&mut err).unwrap();
            assert!(!status.success(), "{err}");
            return err;
        }
        if start.elapsed() > SOON {
            c.kill().unwrap();
            c.wait().unwrap();
            panic!("still running after {SOON:?}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[track_caller]
fn runs(name: &str, seed: u64) {
    let text = system(name);
    let c = case(name, &text, seed);
    let results = c.dir.join("out");
    let (code, out, err) = moonlet(&c.args(&results));
    assert_eq!((code, err.as_str()), (0, ""), "{name}: {out}");
    let devices = std::fs::read_to_string(c.parts.join("devices.txt")).unwrap().lines().filter(|l| l.starts_with("device ")).count();
    let processes = out.lines().next().unwrap().strip_prefix(&format!("{devices} devices, one process each: ")).unwrap_or_else(|| panic!("{out}"));
    assert_eq!(processes.split(' ').collect::<std::collections::HashSet<_>>().len(), devices);
    let sys = System::parse(name, &text).unwrap();
    let ty = &sys.program.instrs.iter().map(|p| &p.instr.out).find(|v| v.name == sys.returns[0]).unwrap().ty;
    let y = npy::read(&results.join(format!("{}.npy", sys.returns[0])), &whole_shape(ty).unwrap(), &Format::f64()).unwrap();
    compare(&y, &c.matrices, factors(name)).unwrap_or_else(|e| panic!("{name}, seed {seed}: {e}"));
    std::fs::remove_dir_all(&c.dir).unwrap();
}

#[test]
fn two_processes_compute_the_undivided_product() {
    let _g = alone();
    (1..=5).for_each(|seed| runs("hidden-chip", seed));
}

#[test]
fn every_small_case_computes_the_undivided_product() {
    let _g = alone();
    for name in PRODUCTS {
        [7, 42].iter().for_each(|seed| runs(name, *seed));
    }
}

#[test]
fn devices_with_different_programs_send_and_receive() {
    let _g = alone();
    for name in PIPELINES {
        assert!(moonlet_split::split(&system(name)).unwrap().contains_key("p1.prog"));
        [7, 42].iter().for_each(|seed| runs(name, *seed));
    }
}

/// y = rmsnorm(x) · w, where the 6 cells of `hidden` are padded to 8 and split over two levels, as the compiler writes it.
#[test]
fn a_norm_over_a_split_axis() {
    let _g = alone();
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler/compile/tests/systems/norm.system.moonlet")).unwrap();
    // in f64, so that the results can be compared with these to the last digits
    let text = text.replace("} f32", "} f64");
    assert!(["sumsq", "rmsnorm_apply", "hidden:6▹8/(node·chip)"].iter().all(|t| text.contains(t)));
    for (seed, eps) in [(7, "1e-5"), (42, "1e-5"), (8, "1e-6"), (9, "0.1")] {
        let c = case("norm", &text.replace("eps=1e-5", &format!("eps={eps}")), seed);
        let (code, _, err) = moonlet(&c.args(&c.dir.join("out")));
        assert_eq!((code, err.as_str()), (0, ""));
        let y = npy::read(&c.dir.join("out/norm.npy"), &[8, 6], &Format::f64()).unwrap();
        let [x, w] = ["x", "w"].map(|n| c.matrices.iter().find(|m| m.0 == n).unwrap().1.data());
        for (tok, row) in x.chunks(6).enumerate() {
            let mean = row.iter().map(|x| x * x).sum::<f64>() / 6.0;
            for h in 0..6 {
                let (got, want) = (y.data()[tok * 6 + h], row[h] * w[h] / (mean + eps.parse::<f64>().unwrap()).sqrt());
                assert!((got - want).abs() <= 1e-14, "seed {seed}, cell [{tok}, {h}]: {got} instead of {want}");
            }
        }
        std::fs::remove_dir_all(&c.dir).unwrap();
    }
}

/// Without the launcher: each device is started by hand with the address where they meet.
#[test]
fn devices_can_be_started_one_by_one() {
    let _g = alone();
    let c = case("by-hand", &system("hidden-chip-3"), 3);
    let mut host = c.device("0", "127.0.0.1:0", PATIENCE);
    let (at, _out) = address(&mut host);
    let rest = ["2", "1"].map(|d| c.device(d, &at, PATIENCE));
    for mut child in rest.into_iter().chain([host]) {
        assert!(child.wait().unwrap().success());
    }
    let bytes = |d| std::fs::read(c.dir.join(format!("devices/y.device{d}.npy"))).unwrap();
    assert!(bytes(0) == bytes(1) && bytes(1) == bytes(2));
    compare(&npy::read(&c.dir.join("devices/y.device0.npy"), &[8, 16], &Format::f64()).unwrap(), &c.matrices, &["x", "W"]).unwrap();
}

#[test]
fn a_device_that_never_appears_is_an_error() {
    let _g = alone();
    let c = case("absent", &system("hidden-chip-3"), 1);
    // long enough for device 1 to start, also on a busy computer
    let mut host = c.device("0", "127.0.0.1:0", "3");
    let (at, _out) = address(&mut host);
    let one = c.device("1", &at, PATIENCE);
    let e = fails(host);
    assert!(e.contains("device 0: these devices did not appear within 3s: 2"), "{e}");
    let e = fails(one);
    assert!(e.contains("device 1: the run was stopped by device 0: these devices did not appear within 3s: 2"), "{e}");
    // nobody listens at the address any more
    let e = fails(c.device("2", &at, "1"));
    assert!(e.contains(&format!("device 2: device 0 did not answer at {at} within 1s")), "{e}");
}

#[test]
fn devices_that_do_not_belong_together_are_an_error() {
    let _g = alone();
    let (a, b, three) = (case("mix-a", &system("hidden-chip"), 1), case("mix-b", &system("x-hidden-chip"), 1), case("mix-3", &system("hidden-chip-3"), 1));
    let meet = |host: &Case, others: &[(&Case, &str)], why: &str| {
        let mut zero = host.device("0", "127.0.0.1:0", PATIENCE);
        let (at, _out) = address(&mut zero);
        let others: Vec<_> = others.iter().map(|(c, d)| c.device(d, &at, PATIENCE)).collect();
        for child in others.into_iter().chain([zero]) {
            let e = fails(child);
            assert!(e.contains(why), "{e}");
        }
    };
    meet(&a, &[(&b, "1")], "device 1 runs a program of another plan: its fingerprint is fnv1a64:");
    meet(&three, &[(&three, "1"), (&three, "1")], "device 1 appeared twice");
    let e = fails(a.device("1", "192.168.0.1:4000", PATIENCE));
    assert!(e.contains("not a loopback address"), "{e}");
    let e = fails(a.device("2", "127.0.0.1:4000", PATIENCE));
    assert!(e.contains("device 2: there is no such device; there are 2"), "{e}");
}

/// Nothing is started, and nothing is written.
#[track_caller]
fn refused(c: &Case, why: &[&str]) {
    let out = c.dir.join("out");
    let (code, stdout, err) = moonlet(&c.args(&out));
    assert_eq!((code, stdout.as_str()), (1, ""), "{err}");
    why.iter().for_each(|w| assert!(err.contains(w), "{err}"));
    assert!(!out.exists());
}

#[test]
fn mistakes_are_found_before_anything_starts() {
    let _g = alone();
    let text = system("hidden-chip");
    let c = case("inputs", &text, 1);
    let (x, w) = (c.inputs.join("x.npy"), c.inputs.join("W.npy"));
    std::fs::remove_file(&x).unwrap();
    npy::write(&x, &Tensor::full(vec![4, 8], 1.0), &Format::f64()).unwrap();
    std::fs::remove_file(&w).unwrap();
    refused(&c, &["2 inputs cannot be used", "x.npy: the shape is [4, 8], the program needs [8, 4]", "W.npy: No such file"]);

    // the IR is right, but this backend cannot run it
    refused(&case("unknown", &unknown_at_the_end(), 1), &["device 0: 1 instructions cannot run on the backend 'cpu':\n  chip:h1: hop: not implemented"]);

    // one device reduces in the wrong order: made by hand, because split never writes it
    let c = case("order", &system("two-reductions"), 1);
    let at = |f: &str| c.parts.join(f);
    let (p, plan) = (std::fs::read_to_string(at("p0.prog")).unwrap(), std::fs::read_to_string(at("devices.txt")).unwrap());
    let ar1 = p.lines().find(|l| l.contains("ar1: ")).unwrap();
    std::fs::write(at("other.prog"), p.replace(&format!("{ar1}\n"), "").replace("  return", &format!("{ar1}\n  return"))).unwrap();
    std::fs::write(at("devices.txt"), plan.replace("chip:1 runs p0", "chip:1 runs other")).unwrap();
    refused(&c, &["other.prog: nvswitch:ar1 is not in the order of system.moonlet"]);
    // a device started by itself checks the folder too
    let e = fails(c.device("1", "127.0.0.1:4000", PATIENCE));
    assert!(e.contains("nvswitch:ar1 is not in the order"), "{e}");
}

#[test]
fn a_folder_with_old_names_has_to_be_split_again() {
    let _g = alone();
    let c = case("old-name", &system("hidden-chip"), 1);
    let old_system = c.parts.join("system.ir");
    std::fs::rename(c.parts.join("system.moonlet"), &old_system).unwrap();
    let again = format!("Split it again: moonlet split {}", old_system.display());
    refused(&c, &["it has system.ir instead of system.moonlet", &again]); // OLD_SYSTEM
    // what the message says works: a command reads a file with any name
    let (code, _, err) = moonlet(&["split", s(&old_system), "-o", s(&c.dir.join("again"))]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(c.dir.join("again/system.moonlet").exists());
    std::fs::rename(&old_system, c.parts.join("system.moonlet")).unwrap();
    std::fs::rename(c.parts.join("devices.txt"), c.parts.join("run-plan")).unwrap();
    let again = format!("Split the plan again: moonlet split {}", c.parts.join("system.moonlet").display());
    refused(&c, &["there is no devices.txt, which says which program each device runs", &again]);
}

#[test]
fn results_are_not_overwritten() {
    let _g = alone();
    let c = case("again", &system("hidden-chip"), 1);
    let out = c.dir.join("out");
    assert_eq!(moonlet(&c.args(&out)).0, 0);
    let (code, _, err) = moonlet(&c.args(&out));
    assert!(code == 2 && err.contains("already exists"), "{err}");
    assert!(out.join("y.npy").exists());
}

/// s = q · k, where k is kc with one other row, and n.s = silu(n). Each has a file for the whole value.
#[test]
fn several_results() {
    let _g = alone();
    let c = case("several", SEVERAL_RESULTS, 3);
    std::fs::remove_file(c.inputs.join("slot.npy")).unwrap();
    npy::write(&c.inputs.join("slot.npy"), &Tensor::new(vec![1], vec![4.0]), &Format::standard("i32")).unwrap();
    let out = c.dir.join("out");
    let (code, said, err) = moonlet(&c.args(&out));
    assert_eq!((code, err.as_str()), (0, ""));
    let lines: Vec<_> = said.lines().skip(1).map(|l| l.split(" : ").next().unwrap()).collect();
    assert_eq!(lines, ["s", "kc.new", "n.s"]);
    let read = |folder: &Path, name: &str, shape: &[usize]| npy::read(&folder.join(format!("{name}.npy")), shape, &Format::f64()).unwrap();
    let given = |name: &str, shape: &[usize]| read(&c.inputs, name, shape);
    let (mut table, row, q, n) = (given("kc", &[6, 4, 2]), given("k", &[1, 4, 2]), given("q", &[1, 4, 2]), given("n", &[1]));
    table.data_mut()[4 * 8..5 * 8].copy_from_slice(row.data());
    assert_eq!(read(&out, "kc.new", &[6, 4, 2]), table);
    let s = read(&out, "s", &[1, 4, 6]);
    for (k, found) in s.data().iter().enumerate() {
        let (kv, ctx) = (k / 6, k % 6);
        let want: f64 = (0..2).map(|h| q.data()[kv * 2 + h] * table.data()[(ctx * 4 + kv) * 2 + h]).sum();
        assert!((found - want).abs() < 1e-14, "{found} {want}");
    }
    let x = n.data()[0];
    assert!((read(&out, "n.s", &[1]).data()[0] - x / (1.0 + (-x).exp())).abs() < 1e-14);
    // only the first node has n.s
    assert!(out.join("n.s.device1.npy").exists() && !out.join("n.s.device2.npy").exists());
}

/// The piece of `y` on device 0 and the whole of the other value would have one name.
#[test]
fn a_result_does_not_replace_a_piece_of_another() {
    let _g = alone();
    let text = system("hidden-chip").replace("  return y\n", "  chip:e1: silu y[tok, ffn] → y.device0 : {tok:8, ffn:16} f64 ^  after(nvswitch:ar1)\n  return y, y.device0\n");
    let c = case("names", &text, 1);
    let out = c.dir.join("out");
    let (code, _, err) = moonlet(&c.args(&out));
    assert!(code == 1 && err.contains("y.device0.npy already exists") && !out.exists(), "{err}");
}

/// A program that starts itself for every device, and does not see that it is one, would start more and more. Here the second one
/// would be a device, so this test starts no more than a run even if nothing stops it.
#[test]
fn a_device_does_not_start_the_devices() {
    let _g = alone();
    let c = case("nested", &system("hidden-chip"), 1);
    let (code, out, err) = output(Command::new(MOONLET).args(c.args(&c.dir.join("out"))).env("MOONLET_STOP_ON_EOF", "1"));
    assert!((code, out.as_str()) == (1, "") && err.contains("this process was started as one device") && !c.dir.join("out").exists(), "{out}{err}");
}

#[test_case(&["run"]; "nothing else")]
#[test_case(&["run", "x", "--inputs", "i"]; "no folder for the results")]
#[test_case(&["run", "x", "--inputs", "i", "--results", "o", "--device", "1"]; "one device and nobody to join")]
#[test_case(&["run", "x", "--inputs", "i", "--results", "o", "--join", "127.0.0.1:1"]; "an address without a device")]
fn wrong_use_is_an_error(args: &[&str]) {
    assert_eq!(moonlet(args).0, 2);
}

/// Device 1 multiplies for longer than [`SOON`], about 100 s, while device 0 waits for the result.
#[cfg(target_os = "linux")]
fn long_run(name: &str) -> (Case, Child, Vec<String>) {
    let text = system("there-and-back").replace("tok:8", "tok:2000").replace("b:5", "b:2000").replace("c:6", "c:2000");
    let c = case(name, &text, 1);
    let out = c.dir.join("out");
    let recording = c.dir.join("recording");
    let args = [c.args(&out), vec!["--record", s(&recording)]].concat();
    let mut launcher = Command::new(MOONLET).args(args).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(launcher.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let ids: Vec<_> = line.trim().split_once("each: ").unwrap_or_else(|| panic!("{line}")).1.split(' ').map(|p| p.to_string()).collect();
    // from the moment when device 1 has recorded y, device 0 has nothing to do but wait for z
    let (received, start) = (recording.join("device1/nvswitch.sd1.npy"), Instant::now());
    while !received.exists() {
        assert!(start.elapsed() < Duration::from_secs(120), "device 1 did not receive y");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(launcher.try_wait().unwrap().is_none() && ids.iter().all(|p| runs_now(p)));
    (c, launcher, ids)
}

#[cfg(target_os = "linux")]
fn kill(signal: &str, pid: &str) {
    assert!(Command::new("kill").args([signal, pid]).status().unwrap().success());
}

#[cfg(target_os = "linux")]
#[test]
fn if_a_device_is_killed_the_others_stop() {
    let _g = alone();
    let (c, launcher, ids) = long_run("killed");
    kill("-KILL", &ids[1]);
    let e = fails(launcher);
    assert!(e.contains("device 0: nvswitch:sd2: device 1 closed its connection"), "{e}");
    assert!(e.contains("the run failed: device ") && e.contains("device 1 (signal: 9 (SIGKILL))"), "{e}");
    assert!(!ids.iter().any(|p| runs_now(p)) && !c.dir.join("out").exists() && !c.dir.join("recording").exists());
    std::fs::remove_dir_all(&c.dir).unwrap();

    // now the one that waits; the other one is busy and has to be stopped
    let (c, launcher, ids) = long_run("killed");
    kill("-KILL", &ids[0]);
    let e = fails(launcher);
    assert!(e.contains("the run failed: device 0 (signal: 9 (SIGKILL))"), "{e}");
    assert!(!ids.iter().any(|p| runs_now(p)));
    std::fs::remove_dir_all(&c.dir).unwrap();
}

/// A device that takes no notice of the others is ended two seconds after the first failure.
#[cfg(target_os = "linux")]
#[test]
fn a_device_that_hangs_is_ended() {
    use std::os::unix::fs::PermissionsExt;
    let _g = alone();
    let c = case("hangs", &system("hidden-chip"), 1);
    let (file, id) = (c.dir.join("device"), c.dir.join("id"));
    // it reads nothing, so it does not see either that its standard input ends
    let script = format!("#!/bin/sh\ncase \"$*\" in *\"--device 1 \"*) echo $$ > '{}'; exec sleep 300;; esac\nexec '{MOONLET}' \"$@\"\n", s(&id));
    std::fs::write(&file, script).unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o755)).unwrap();
    let (out, program) = (c.dir.join("out"), format!("chip={}", s(&file)));
    let mut args = c.args(&out);
    args.pop();
    args.extend(["1", "--device-program", &program]);
    let start = Instant::now();
    let (code, _, err) = moonlet(&args);
    assert!(code == 1 && err.contains("the run failed: device 0 (exit status: 1)"), "{err}");
    assert!(start.elapsed() < Duration::from_secs(60) && !out.exists());
    assert!(!runs_now(std::fs::read_to_string(&id).unwrap().trim()));
}

/// Ctrl-C reaches all processes of a terminal, but a signal to the launcher alone must not leave the devices behind either.
#[cfg(target_os = "linux")]
// not INT: a shell lets what it starts in the background ignore it, and then the launcher would run to its end
#[test_case("-TERM"; "SIGTERM")]
#[test_case("-KILL"; "SIGKILL")]
fn if_the_launcher_is_killed_no_device_is_left(signal: &str) {
    let _g = alone();
    let (c, mut launcher, ids) = long_run("orphans");
    kill(signal, &launcher.id().to_string());
    launcher.wait().unwrap();
    let start = Instant::now();
    while ids.iter().any(|p| runs_now(p)) {
        assert!(start.elapsed() < SOON, "devices are left");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::fs::remove_dir_all(&c.dir).unwrap();
}

/// A place for output whose reader has gone: every write fails with a broken pipe.
fn closed() -> Stdio {
    let (end, reader) = std::os::unix::net::UnixStream::pair().unwrap();
    drop(reader);
    std::os::fd::OwnedFd::from(end).into()
}

/// `moonlet … | head -1`: every command does its work and ends as it always does.
#[test]
fn output_that_nobody_reads_is_no_error() {
    let _g = alone();
    let c = case("closed", &system("hidden-chip"), 1);
    let from = |p: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(p).to_str().unwrap().to_string();
    let [again, topology, model] = ["again", "again/one-node.topo.moonlet", "mlp/mlp.logical.moonlet"].map(|f| from(&format!("compiler/compile/examples/{f}")));
    let bad = c.dir.join("bad.system.moonlet");
    std::fs::write(&bad, system("hidden-chip").replace("+chip", "^")).unwrap();
    let (whole, parts) = (c.parts.join("system.moonlet"), s(&c.parts));
    let new = |name: &str| s(&c.dir.join(name)).to_string();
    let (split, built, results) = (new("split"), new("built"), new("results"));
    let commands: [(&[&str], i32); 16] = [
        (&["check", s(&whole)], 0),
        (&["check", s(&bad)], 1),
        (&["show", &topology], 0),
        (&["show", &model], 0),
        (&["compile", &again, "-o", "-"], 0),
        (&["show", &again], 0),
        (&["compile", "--list-passes"], 0),
        (&["compile", "--print-after", "all", "--times", &again, "-o", "-"], 0),
        (&["compile", "missing"], 2),
        (&["split", s(&whole), "-o", &split], 0),
        (&["show", parts, "--text"], 0),
        (&["build", parts, "-o", &built], 0),
        (&["run", parts, "--inputs", s(&c.inputs), "--results", &results], 0),
        (&["same", s(&whole), s(&whole), "--random", "1"], 0),
        (&["run", "--times", s(&whole), "--random", "1", "--repeat", "2"], 0),
        (&[], 2),
    ];
    let run = |args: &[&str], out: Stdio, err: Stdio| {
        let o = tool(args).stdout(out).stderr(err).output().unwrap();
        (o.status.code(), String::from_utf8(o.stderr).unwrap())
    };
    for (args, code) in commands {
        let (got, err) = run(args, closed(), Stdio::piped());
        // some say what is wrong only on the output that was closed
        assert!(got == Some(code) && !err.contains("panicked"), "{args:?}: {got:?} {err}\nonce more, with an output: {:?}", moonlet(args));
    }
    assert!(Path::new(&results).join("y.npy").exists() && Path::new(&built).join("p0").exists());
    // the same for errors, as with `2>&1 | head -1`
    for (args, code) in commands.iter().filter(|(args, _)| args.first().is_none_or(|c| *c == "compile")) {
        assert_eq!(run(args, closed(), closed()).0, Some(*code), "{args:?}\nonce more, with an output: {:?}", moonlet(args));
    }
    // any other failure is one
    for args in [&["compile", &again, "-o", "-"][..], &["check", s(&whole)], &["show", parts]] {
        let (got, err) = run(args, std::fs::File::create("/dev/full").unwrap().into(), Stdio::piped());
        assert!(got != Some(0) && err.contains("No space left on device"), "{args:?}: {got:?} {err}");
    }
    std::fs::remove_dir_all(&c.dir).unwrap();
}
