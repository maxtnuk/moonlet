//! Devices as threads of the test, each with its own TCP connections, so that a test can change what they do.

mod common;

use common::*;
use moonlet::{ReduceOp, ReduceOrder};
use moonlet_cpu::Cpu;
use moonlet_runtime::{assemble, Backend, Call, Compute, Reason, Tensor, Transport};
use moonlet_split::Fingerprint;
use moonlet_tcp::Tcp;
use std::sync::Mutex;
use std::time::Duration;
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
    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        self.pause();
        self.0.all_reduce_ordered(call, order, op, x)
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
    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        self.0.all_reduce_ordered(call, order, op, x).map(|_| x.clone())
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

/// Counts the bytes that each device sends and receives. The collectives are those of [`Transport`], which are made of `send` and `recv`.
struct Counts<'a>(Tcp, &'a [Mutex<[u64; 2]>]);

impl Counts<'_> {
    fn count(&self, device: usize, way: usize, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.1[device].lock().unwrap()[way] += call.format.encode(x)?.len() as u64;
        Ok(())
    }
}

impl Transport for Counts<'_> {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.count(call.device, 0, call, x)?;
        self.0.send(call, x)
    }
    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        let x = self.0.recv(call, shape)?;
        self.count(call.device, 1, call, &x)?;
        Ok(x)
    }
    fn stop(&mut self, why: &str) {
        self.0.stop(why)
    }
}

/// The bytes of the estimate, next to those that go over TCP: of 4 devices, the first gets 3 values of 1024 bytes and sends 3 sums.
/// For `any` the estimate is that of a ring, which these collectives are not.
#[test_case("[0 1 2 3]" => (3072.0, [3072, 3072]); "a promised order")]
#[test_case("[[0 1] [2 3]]" => (3072.0, [3072, 3072]); "in pairs")]
#[test_case("any" => (1536.0, [3072, 3072]); "no promise")]
fn the_bytes_of_a_sum(order: &str) -> (f64, [u64; 2]) {
    let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=1\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:8, hidden:16/chip}} f64\n  chip:ld2: load W ← ext → W : {{hidden:16/chip, ffn:16}} f64\n  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {{tok:8, ffn:16}} f64 +chip  after(chip:ld1, chip:ld2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order={order} → y : {{tok:8, ffn:16}} f64 ^  after(chip:m1)\n  return y\n");
    let last = moonlet_cost::facts(&moonlet::System::parse("t", &text).unwrap()).unwrap().pop().unwrap();
    let moonlet_cost::Work::Comm(facts) = last.work else { panic!("{last:?}") };
    let estimate = moonlet_cost::CostModel::communication_time(&moonlet_cost::models::Ring, &facts).unwrap() * 1e9; // over 1 GB/s

    let dir = folder(&this_test());
    let (inputs, _) = inputs(&dir, &text, 1);
    let count: Vec<Mutex<[u64; 2]>> = (0..4).map(|_| Mutex::default()).collect();
    run_threads(&programs(&text), &Cpu, &inputs, |_, net| Counts(net, &count)).into_iter().for_each(|r| assert!(!r.unwrap().is_empty()));
    let each: Vec<[u64; 2]> = count.into_iter().map(|c| c.into_inner().unwrap()).collect();
    assert_eq!(each[1..], [[1024; 2]; 3]);
    (estimate.round(), each[0])
}

/// The comparison that all these tests rely on can fail.
#[test]
fn a_reduction_that_does_not_add_is_noticed() {
    let dir = folder("mutation");
    let text = system("hidden-chip");
    let (inputs, matrices) = inputs(&dir, &text, 1);
    let programs = programs(&text);
    compare(&result(&programs, run_threads(&programs, &Cpu, &inputs, |_, net| net)), &matrices, &["x", "W"]).unwrap();
    let wrong: Vec<_> = run_threads(&programs, &Cpu, &inputs, |_, net| DoesNotAdd(net)).into_iter().enumerate().map(|(d, r)| (d, r.unwrap().remove(0))).collect();
    for (_, y) in &wrong {
        assert!(compare(y, &matrices, &["x", "W"]).unwrap_err().contains("the undivided product has"));
    }
    let p = &programs[0];
    let e = assemble(&p.machine, p.type_of(&p.returns[0]).unwrap(), &wrong).unwrap_err();
    assert!(e.to_string().contains("devices 0 and 1 should have the same copy"), "{e}");
}

/// `moonlet run` rejects programs in a wrong order before it starts (see `run.rs`). Here nobody checks them first, and the messages show it.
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
    // without an error, both would wait for ever
    let r = run_threads(&programs, &Cpu, &inputs, |_, net| net);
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
