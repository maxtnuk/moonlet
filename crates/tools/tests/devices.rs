//! Devices as threads of the test, each with its own TCP connections, so that a test can change what they do.

mod common;

use common::*;
use moonlet::{ReduceOp, ReduceOrder};
use moonlet_cpu::Cpu;
use moonlet_runtime::{assemble, Backend, Call, Compute, Reason, Tensor, Transport};
use moonlet_split::Fingerprint;
use moonlet_tcp::Tcp;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use test_case::test_case;

/// Waits a random time before every instruction.
struct Slow<T>(T, Mutex<Random>);

impl<T> Slow<T> {
    fn pause(&self) {
        let ms = self.1.lock().unwrap().next() % 12;
        std::thread::sleep(Duration::from_millis(ms));
    }
}

impl<B: Backend> Backend for Slow<B> {
    fn name(&self) -> &str {
        "slow"
    }
    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        self.0.supports(c)
    }
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        self.pause();
        self.0.run(c, inputs)
    }
}

impl<T: Transport> Transport for Slow<T> {
    fn all_reduce_in(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        self.pause();
        self.0.all_reduce_in(call, order, op, x)
    }
    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        self.pause();
        self.0.all_gather(call, axis, order, x)
    }
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.pause();
        self.0.send(call, x)
    }
    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        self.pause();
        self.0.recv(call, shape)
    }
    fn stop(&mut self, why: &str) {
        self.0.stop(why)
    }
}

/// Messages of up to 16 MB, much more than the buffers of a socket hold.
#[test]
fn large_messages_and_random_delays_do_not_deadlock() {
    let wide = |case: &str, from: &[(&str, &str)]| from.iter().fold(system(case), |t, (a, b)| t.replace(a, b));
    let cases = [
        ("ffn-chip4-3lv", wide("ffn-chip4-3lv", &[("ffn:32", "ffn:131072")])),
        ("hidden-ffn-rack3", wide("hidden-ffn-rack3", &[("ffn:16", "ffn:65536"), ("16→18", "65536→65538"), ("▹18", "▹65538")])),
        ("hidden-node2-chip3", wide("hidden-node2-chip3", &[("ffn:16", "ffn:262144")])),
        ("two-reductions", wide("two-reductions", &[("ffn:16", "ffn:262144")])),
        ("there-and-back", wide("there-and-back", &[("tok:8", "tok:262144")])),
        // small ones need less time, so more delays are tried
        ("ffn-chip4-3lv", system("ffn-chip4-3lv")),
        ("hidden-ffn-rack3", system("hidden-ffn-rack3")),
        ("stage-2", system("stage-2")),
    ];
    for (k, (name, text)) in cases.iter().enumerate() {
        let dir = folder(&format!("large-{k}"));
        let (inputs, matrices) = inputs(&dir, text, 9);
        let programs = programs(text);
        for seed in 0..if k < 5 { 1 } else { 10 } {
            let random = |device: usize| Mutex::new(Random(seed * 1000 + device as u64));
            let pieces = run_threads(&programs, &Slow(Cpu, random(999)), &inputs, |device, net| Slow(net, random(device)));
            compare(&result(&programs, pieces), &matrices, factors(name)).unwrap_or_else(|e| panic!("{name}, delays {seed}: {e}"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// An all_reduce that communicates and then gives every device its own part back.
struct DoesNotAdd(Tcp);

impl Transport for DoesNotAdd {
    fn all_reduce_in(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        self.0.all_reduce_in(call, order, op, x).map(|_| x.clone())
    }
    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        self.0.all_gather(call, axis, order, x)
    }
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.0.send(call, x)
    }
    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        self.0.recv(call, shape)
    }
    fn stop(&mut self, why: &str) {
        self.0.stop(why)
    }
}

/// The comparison that all these tests rely on can fail.
#[test]
fn a_reduction_that_does_not_add_is_noticed() {
    let dir = folder("mutation");
    let text = system("hidden-chip");
    let (inputs, matrices) = inputs(&dir, &text, 1);
    let programs = programs(&text);
    compare(&result(&programs, run_threads(&programs, &Cpu, &inputs, |_, net| net)), &matrices, &["x", "W"]).unwrap();
    let wrong: Vec<_> = run_threads(&programs, &Cpu, &inputs, |_, net| DoesNotAdd(net)).into_iter().enumerate().map(|(d, r)| (d, r.unwrap().unwrap())).collect();
    for (_, y) in &wrong {
        assert!(compare(y, &matrices, &["x", "W"]).unwrap_err().contains("the undivided product has"));
    }
    let p = &programs[0];
    let e = assemble(&p.machine, p.type_of(p.returns.as_ref().unwrap()).unwrap(), &wrong).unwrap_err();
    assert!(e.to_string().contains("devices 0 and 1 should have the same copy"), "{e}");
}

/// `moonlet run` rejects such programs before it starts (see `run.rs`). Here nobody checks them first, and the messages show it.
#[test_case("ffn:16", 1; "messages that fit into the buffers")]
#[test_case("ffn:131072", 2; "messages that do not fit into the buffers")]
fn a_wrong_order_is_an_error_and_not_a_wrong_value(wide: &str, seed: u64) {
    let dir = folder(&format!("order-{seed}"));
    let text = system("two-reductions").replace("ffn:16", wide);
    let (inputs, _) = inputs(&dir, &text, seed);
    let mut programs = programs(&text);
    let at = |id: &str| programs[1].steps.iter().position(|s| s.id().to_string() == id).unwrap();
    let (one, last) = (at("nvswitch:ar1"), programs[1].steps.len() - 1);
    programs[1].steps[one..=last].rotate_left(1); // ar1 comes after ar2
    let start = Instant::now();
    let r = run_threads(&programs, &Cpu, &inputs, |_, net| net);
    assert!(start.elapsed() < Duration::from_secs(5));
    let errors: Vec<_> = r.into_iter().map(|r| r.unwrap_err().to_string()).collect();
    let why = "device 1 sent its message for nvswitch:ar2 while this device is at nvswitch:ar1";
    assert!(errors[0].contains(why), "{errors:?}");
    assert!(errors[1].contains("the run was stopped by device 0") && errors[1].contains(why), "{errors:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A backend that fails on one device. The device tells the others why.
struct Broken;

impl Backend for Broken {
    fn name(&self) -> &str {
        "broken"
    }
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }
    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        // device 2 holds rows 4 … 5 of the padded matrix
        match c.block(c.out)?[0].start {
            4 => Err("out of memory".into()),
            _ => Cpu.run(c, inputs),
        }
    }
}

#[test]
fn the_reason_of_a_failure_reaches_all_devices() {
    let dir = folder("broken");
    let text = system("hidden-chip-3");
    let (inputs, _) = inputs(&dir, &text, 1);
    let programs = programs(&text);
    assert_eq!(programs[0].source, Fingerprint::of(&text));
    let errors: Vec<_> = run_threads(&programs, &Broken, &inputs, |_, net| net).into_iter().map(|r| r.unwrap_err().to_string()).collect();
    assert_eq!(errors[2], "chip:pd2: out of memory");
    for e in &errors[..2] {
        assert_eq!(e, "nvswitch:ar1: the run was stopped by device 2: chip:pd2: out of memory");
    }
}
