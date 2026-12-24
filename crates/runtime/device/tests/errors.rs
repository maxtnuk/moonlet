//! What is wrong with a run can be matched, without a look at the text.

use moonlet_device::{Error, Folders, Options, OptionsError, Parts};
use moonlet_runtime::{npy, Compute, Format, Kernels, NpyReason, Ready, Reason, Tensor, Transport};
use moonlet_split::{split, DeviceProgram, Files, Fingerprint};
use moonlet_tcp::{Host, Run, Tcp, TcpError};
use std::collections::BTreeMap;
use std::error::Error as _;
use std::path::PathBuf;
use std::time::Duration;

fn files() -> Files {
    split("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2} f64 ^\n  chip:e1: silu x[t] → y : {t:2} f64 ^  after(chip:ld1)\n  return y\n").unwrap()
}

fn program() -> DeviceProgram {
    DeviceProgram::parse("p0.prog", &files()["p0.prog"]).unwrap()
}

fn folder(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("errors-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    dir
}

/// Never asked for anything.
struct Alone;

impl Transport for Alone {
    fn send(&mut self, _: &moonlet_runtime::Call, _: &Tensor) -> Result<(), Reason> {
        Err("nobody is here".into())
    }
    fn recv(&mut self, _: &moonlet_runtime::Call, _: &[usize]) -> Result<Tensor, Reason> {
        Err("nobody is here".into())
    }
    fn stop(&mut self, _: &str) {}
}

/// What a backend of its own says when it fails.
#[derive(Debug, PartialEq, thiserror::Error)]
#[error("out of memory: {bytes} bytes")]
struct Memory {
    bytes: usize,
}

fn backend(run: fn(&Compute, &[&Tensor]) -> Result<Vec<Tensor>, Reason>) -> Kernels {
    let mut all = Kernels::new("test");
    all.add_fn(moonlet::ops::find("silu").unwrap(), run).unwrap();
    all
}

#[test]
fn errors_before_and_during_a_run() {
    let (p, inputs) = (program(), folder("run"));
    let e = Ready::new(&p, 0, &Kernels::new("none"), &inputs).err().unwrap();
    assert!(matches!(&e, moonlet_runtime::Error::Unsupported { lines, .. } if lines.len() == 1 && lines[0].line.to_string() == "chip:e1"));

    let fails = backend(|_, _| Err(Memory { bytes: 9 }.into()));
    let e = Ready::new(&p, 0, &fails, &inputs).err().unwrap();
    assert!(matches!(&e, moonlet_runtime::Error::Inputs { wrong } if matches!(wrong[0].reason, NpyReason::Io(_))));
    npy::write(&inputs.join("x.npy"), &Tensor::full(vec![3], 1.0), &Format::f64()).unwrap();
    assert!(matches!(Ready::new(&p, 0, &fails, &inputs), Err(moonlet_runtime::Error::Inputs { wrong }) if wrong.len() == 1));

    // the error of the backend itself comes back, not only its text
    std::fs::remove_file(inputs.join("x.npy")).unwrap();
    npy::write(&inputs.join("x.npy"), &Tensor::full(vec![2], 1.0), &Format::f64()).unwrap();
    let e = Ready::new(&p, 0, &fails, &inputs).unwrap().run(&mut Alone).unwrap_err();
    assert_eq!(e.to_string(), "chip:e1: out of memory: 9 bytes");
    assert!(e.source().is_none(), "its text is there already");
    let moonlet_runtime::Error::Line { line, reason } = e else { panic!("{e}") };
    assert_eq!((line.to_string(), reason.downcast_ref()), ("chip:e1".to_string(), Some(&Memory { bytes: 9 })));
}

#[test]
fn errors_of_folders_and_options() {
    let files = files();
    let mut some = files.clone();
    some.remove("p0.prog");
    assert!(matches!(Parts::read("dir", &some), Err(Error::Files { dir, .. }) if dir == "dir"));

    let given = |all: &[(&str, &str)]| Options::read(&all.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<BTreeMap<_, _>>(), "usage").err();
    assert_eq!(given(&[]), Some(OptionsError::Usage("usage".to_string())));
    let device = [("--inputs", "i"), ("--results", "r"), ("--device", "one"), ("--join", "127.0.0.1:1")];
    assert_eq!(given(&device), Some(OptionsError::Device { text: "one".to_string() }));
}

#[test]
fn the_folders_of_a_whole_run_are_new() {
    let there = std::env::temp_dir();
    let new = there.join("moonlet-not-there");
    let folders = |results: &PathBuf, record: Option<&PathBuf>| Folders { inputs: "i".into(), results: results.clone(), record: record.cloned(), limit: Duration::ZERO };
    assert_eq!(folders(&new, None).are_new(), Ok(()));
    assert_eq!(folders(&there, None).are_new(), Err(OptionsError::Exists { path: there.clone() }));
    assert_eq!(folders(&new, Some(&there)).are_new(), Err(OptionsError::Exists { path: there.clone() }));
}

#[test]
fn errors_between_devices() {
    let (run, limit) = (|devices| Run { source: Fingerprint::of("test"), devices }, Duration::from_millis(100));
    let any = || Host::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    assert!(matches!(any().meet(run(3), limit), Err(TcpError::Missing { devices, .. }) if devices == [1, 2]));
    assert!(matches!(Host::bind("10.0.0.1:0".parse().unwrap()), Err(TcpError::NotLoopback { .. })));
    let host = any();
    let at = host.address().unwrap();
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| Tcp::join(at, run(3), 1, 600 * limit).err().unwrap());
        (host.meet(run(2), 600 * limit).err().unwrap(), other.join().unwrap())
    });
    assert!(matches!(a, TcpError::OtherCount { device: 1, theirs: 3, here: 2 }));
    assert!(matches!(b, TcpError::Stopped { reason } if reason.contains(&a.to_string())));
}

/// Rounding on the way to another device is the same error as anywhere else.
#[test]
fn a_number_that_does_not_fit() {
    let e = Format::standard("bf16").encode(&Tensor::full(vec![1], 0.3)).unwrap_err();
    let as_tcp = TcpError::from(e);
    assert!(matches!(&as_tcp, TcpError::Codec(moonlet_runtime::CodecError::Cell { .. })), "{as_tcp:?}");
}
