//! A compiled program that runs once for every token, and keeps its caches on the devices: first on threads, then with a process for each device.

mod common;

use common::*;
use moonlet::sizes::Given;
use moonlet::{Sizes, Type};
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, Parts, Running, Start, StepsError};
use moonlet_runtime::{assemble, npy, whole_shape, Carry, Format, Inputs, Kernels, Needed, Steps, Tensor};
use moonlet_split::DeviceProgram;
use moonlet_tcp::{Caller, Key, Message, TcpError};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use test_case::test_case;

const ALONE: &str = "level chip device\nlevel node = chip × 1  nvswitch bw=900\n";
const NODES: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\n";
const DECODE: &str = include_str!("../../frontend/logical/examples/decode.logical.moonlet");
const KV: usize = 8;
const G: usize = 4;
const HD: usize = 4;
const CTX: usize = 16;
const TOKENS: usize = 5;

/// The plan of [`DECODE`] for up to five tokens in a run.
fn compiled(dir: &Path, topology: &str, lines: &str) -> String {
    std::fs::write(dir.join("g.topo.moonlet"), topology).unwrap();
    std::fs::write(dir.join("m.logical.moonlet"), DECODE.replace("tok:2", "tok:..5").replace("hd},", "hd} f64,")).unwrap();
    std::fs::write(dir.join("p.place.moonlet"), format!("place attn on G:\n{lines}")).unwrap();
    let (code, system, err) = compiles(&dir.join("p.place.moonlet"), &[]);
    assert_eq!(code, 0, "{err}");
    system
}

fn tokens() -> [Tensor; 3] {
    let mut random = Random(7);
    [&[TOKENS, KV, G, HD][..], &[TOKENS, KV, HD], &[TOKENS, KV, HD]].map(|shape| Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| random.number()).collect()))
}

/// The folder with the inputs for the tokens `first..first + n`. The caches are only there for the first run.
fn folder_of(dir: &Path, first: usize, n: usize) -> PathBuf {
    let folder = dir.join(format!("{first}-{n}"));
    std::fs::create_dir(&folder).unwrap();
    let write = |name: &str, x: &Tensor, format: &str| npy::write(&folder.join(format!("{name}.npy")), x, &Format::standard(format)).unwrap();
    for (name, x) in ["q", "k", "v"].iter().zip(tokens()) {
        let cells: Vec<_> = std::iter::once(first..first + n).chain(x.shape()[1..].iter().map(|n| 0..*n)).collect();
        write(name, &x.block(&cells), "f64");
    }
    write("slot", &Tensor::new(vec![n], (first..first + n).map(|t| t as f64).collect()), "i32");
    if first == 0 {
        ["kc", "vc"].iter().for_each(|c| write(c, &Tensor::full(vec![CTX, KV, HD], 0.0), "f64"));
    }
    folder
}

/// Each number in `runs` is a run with so many tokens. Returns `y` for all of them, and the caches at the end.
fn decode(dir: &Path, programs: &[DeviceProgram], runs: &[usize]) -> Result<[Tensor; 3], String> {
    let dir = dir.join(format!("{runs:?}"));
    std::fs::create_dir(&dir).unwrap();
    let folders: Vec<_> = runs.iter().scan(0, |first, n| { *first += n; Some((folder_of(&dir, *first - n, *n), *n)) }).collect();
    let carry = ["kc", "vc"].map(|c| Carry { input: c.to_string(), result: format!("{c}.new") });
    let done = on_threads(programs, |device, connect| {
        let mut steps = Steps::new(&programs[device], device, &Cpu, &carry, &[]).map_err(|e| e.to_string())?;
        let mut net = connect().unwrap();
        let ys: Vec<Tensor> = folders.iter().map(|(folder, n)| steps.run(&sizes(*n), Inputs::Folder(folder), &mut net).unwrap().remove(0)).collect();
        Ok::<_, String>((ys, ["kc", "vc"].map(|c| steps.read(c).unwrap().remove(0))))
    });
    let done = done.into_iter().collect::<Result<Vec<_>, _>>()?;
    let whole = |p: &DeviceProgram, name: &str, piece: &dyn Fn(usize) -> Tensor| {
        let v = p.returns.iter().find(|v| v.to_string() == name).unwrap();
        assemble(&p.machine, p.type_of(v).unwrap(), &(0..done.len()).map(|d| (d, piece(d))).collect::<Vec<_>>()).unwrap()
    };
    let y: Vec<f64> = folders.iter().enumerate().flat_map(|(k, (_, n))| whole(&programs[0].with_sizes(&sizes(*n)).unwrap(), "y", &|d| done[d].0[k].clone()).data().to_vec()).collect();
    let cache = |c: usize, name: &str| whole(&programs[0], name, &|d| done[d].1[c].clone());
    Ok([Tensor::new(vec![TOKENS, KV, G, HD], y), cache(0, "kc.new"), cache(1, "vc.new")])
}

/// However the tokens are taken together, the values are the same.
#[test_case(ALONE, "  chip: kv\n"; "one device")]
#[test_case(NODES, "  node,chip: kv\n  node,chip: kc.new.kv, vc.new.kv\n"; "caches that are divided over four")]
#[test_case(NODES, "  node: g\n"; "caches that every device has")]
fn a_cache_that_stays_on_the_devices(topology: &str, lines: &str) {
    let dir = folder(&this_test());
    let programs = programs(&compiled(&dir, topology, lines));
    let [y, kc, vc] = decode(&dir, &programs, &[5]).unwrap();
    for runs in [&[1, 1, 1, 1, 1][..], &[3, 1, 1]] {
        let found = decode(&dir, &programs, runs).unwrap();
        assert!(found[1].same_bits(&kc) && found[2].same_bits(&vc), "{runs:?}");
        let far = found[0].data().iter().zip(y.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(far < 1e-14, "{runs:?}: {far}");
    }
    // the same without any code of the compiler
    let [q, k, v] = tokens();
    for (n, found) in y.data().iter().enumerate() {
        let (d, b, h, t) = (n % HD, n / HD % G, n / HD / G % KV, n / HD / G / KV);
        let key = |s: usize| (0..HD).map(|d| q.data()[((t * KV + h) * G + b) * HD + d] * k.data()[(s * KV + h) * HD + d]).sum::<f64>().exp();
        let want = (0..=t).map(|s| key(s) * v.data()[(s * KV + h) * HD + d]).sum::<f64>() / (0..=t).map(key).sum::<f64>();
        assert!((found - want).abs() < 1e-13, "{found} {want}");
    }
}

#[test]
fn a_cache_that_is_gathered_cannot_stay() {
    let dir = folder("steps-gathered");
    let programs = programs(&compiled(&dir, NODES, "  node,chip: kv\n"));
    let said = decode(&dir, &programs, &[1]).unwrap_err();
    assert_eq!(said, "`kc.new` cannot be the next `kc`: it has `kv:8` instead of `kv:8/(node·chip)`\n  kc       {ctx:16, kv:8/(node·chip), hd:4} f64\n                    ^^^^^^^^^^^^^^^^\n  kc.new   {ctx:16, kv:8, hd:4} f64 ^\n                    ^^^^\n  help: keep `kc.new` divided too: add `\"kc.new.kv\"` to the list of `\"node,chip\"` in the `Placement`, or in a file the line `node,chip: kc.new.kv`");
}

fn sizes(tok: usize) -> Sizes {
    let ty: Type = "{tok:..5} i32 ^".parse().unwrap();
    Sizes::of_inputs(&[Given { name: "slot".into(), ty: &ty, shape: vec![tok] }], &[]).unwrap()
}

const KEPT: &str = "  node,chip: kv\n  node,chip: kc.new.kv, vc.new.kv\n";

fn parts(dir: &Path, system: &str) -> (String, Parts) {
    let folder = s(&split(dir, system)).to_string();
    let parts = Parts::read(&folder, &read_folder(&folder).unwrap()).unwrap();
    (folder, parts)
}

fn tensors<const N: usize>(all: [(&str, Tensor); N]) -> BTreeMap<String, Tensor> {
    all.into_iter().map(|(name, x)| (name.to_string(), x)).collect()
}

fn empty() -> BTreeMap<String, Tensor> {
    let cache = Tensor::full(vec![CTX, KV, HD], 0.0);
    tensors([("kc", cache.clone()), ("vc", cache)])
}

/// The inputs for the tokens `first..first + n`, without the caches.
fn given(first: usize, n: usize) -> BTreeMap<String, Tensor> {
    let part = |x: &Tensor| x.block(&std::iter::once(first..first + n).chain(x.shape()[1..].iter().map(|n| 0..*n)).collect::<Vec<_>>());
    let [q, k, v] = tokens();
    tensors([("q", part(&q)), ("k", part(&k)), ("v", part(&v)), ("slot", Tensor::new(vec![n], (first..first + n).map(|t| t as f64).collect()))])
}

fn start(dir: &Path, topology: &str, lines: &str) -> Result<Running<'static>, String> {
    let (folder, parts) = parts(dir, &compiled(dir, topology, lines));
    let carry = parts.carried();
    parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), empty(), carry, LIMIT).map_err(|e| e.to_string())
}

const LIMIT: Duration = Duration::from_secs(60);

/// As [`a_cache_that_stays_on_the_devices`], with a process for each device, which is started once.
#[test_case(ALONE, "  chip: kv\n"; "one device")]
#[test_case(NODES, KEPT; "caches that are divided over four")]
fn processes_that_stay(topology: &str, lines: &str) {
    let dir = folder(&this_test());
    let [y, kc, vc] = decode(&dir, &programs(&compiled(&dir, topology, lines)), &[5]).unwrap();
    for runs in [&[1, 1, 1, 1, 1][..], &[3, 1, 1]] {
        let at = dir.join(format!("start-{runs:?}"));
        std::fs::create_dir(&at).unwrap();
        let mut all = start(&at, topology, lines).unwrap();
        assert_eq!(all.returns().map(|v| v.name.to_string()).collect::<Vec<_>>(), ["y"]);
        assert!(all.read("kc").unwrap().data().iter().all(|x| *x == 0.0), "before the first run");
        let (mut first, mut found) = (0, vec![]);
        for n in runs {
            found.extend_from_slice(all.run(&given(first, *n)).unwrap()[0].data());
            first += n;
        }
        assert!(all.read("kc").unwrap().same_bits(&kc) && all.read("vc").unwrap().same_bits(&vc), "{runs:?}");
        let far = found.iter().zip(y.data()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(found.len() == y.data().len() && far < 1e-14, "{runs:?}: {far}");
    }
}

/// Weights are given once, and stay on the devices that need them.
#[test]
fn weights_that_stay() {
    let dir = folder("steps-weights");
    let (folder, all) = parts(&dir, "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2, h:2/chip} f64\n  chip:ld2: load w ← ext → w : {h:2/chip, o:2} f64\n  chip:m1: matmul x[t, h/chip], w[h/chip, o] contract=h → y.p : {t:2, o:2} f64 +chip  after(chip:ld1, chip:ld2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:2, o:2} f64 ^  after(chip:m1)\n  return y\n");
    let square = |cells: [f64; 4]| Tensor::new(vec![2, 2], cells.to_vec());
    let mut all = all.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), tensors([("w", square([1.0, 2.0, 3.0, 4.0]))]), vec![], LIMIT).unwrap();
    for (x, y) in [([1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0]), ([1.0, 1.0, 2.0, 0.0], [4.0, 6.0, 2.0, 4.0])] {
        assert_eq!(all.run(&tensors([("x", square(x))])).unwrap()[0].data(), y);
    }
    assert_eq!(all.read("w").unwrap().data(), [1.0, 2.0, 3.0, 4.0]);
}

/// These mistakes are found before any device starts.
#[test_case(&["kc", "vc"], &[("kc", "kc.new"), ("cache", "vc.new")] => "there is no input `cache`. The inputs are `k`, `kc`, `q`, `slot`, `v`, `vc`"; "no such input")]
#[test_case(&["kc", "vc"], &[("kc", "kc.old")] => "there is no result `kc.old`. The results are `y`, `kc.new`, `vc.new`"; "no such result")]
#[test_case(&["kc", "cv"], &[("kc", "kc.new"), ("vc", "vc.new")] => "there is no input `cv`. The inputs are `k`, `kc`, `q`, `slot`, `v`, `vc`"; "a wrong name of a first value")]
#[test_case(&["kc"], &[("kc", "kc.new"), ("vc", "vc.new")] => "`vc.new` is the next `vc`, but the first run needs `vc` too: give it at the start"; "no first value")]
#[test_case(&["kc", "vc", "w"], &[] => "there is no input `w`. The inputs are `k`, `kc`, `q`, `slot`, `v`, `vc`"; "a value that is no input")]
#[test_case(&["kc", "k"], &[("kc", "kc.new")] => "device 0: `k` has an axis with an upper bound: `{tok:..5, kv:8/(node·chip), hd:4} f64`. What stays from run to run needs a size that does not change"; "a size that can change")]
#[test_case(&["kc", "vc"], &[("kc", "y"), ("vc", "vc.new")] => "device 0: `y` cannot be the next `kc`: it has `tok:..5`, `kv:8`, `g:4` instead of `ctx:16`, `kv:8/(node·chip)`\n  kc   {ctx:16, kv:8/(node·chip), hd:4} f64\n        ^^^^^^  ^^^^^^^^^^^^^^^^\n  y    {tok:..5, kv:8, g:4, hd:4} f64 ^\n        ^^^^^^^  ^^^^  ^^^"; "another type")]
fn a_wrong_start(first: &[&str], carry: &[(&str, &str)]) -> String {
    let dir = folder(&this_test());
    let (folder, parts) = parts(&dir, &compiled(&dir, NODES, KEPT));
    let first = first.iter().map(|n| (n.to_string(), Tensor::full(vec![CTX, KV, HD], 0.0))).collect();
    let carry = carry.iter().map(|(i, r)| Carry { input: i.to_string(), result: r.to_string() }).collect();
    parts.start(&folder, &Cpu, |_| Start::Program("no such program".into()), first, carry, LIMIT).err().unwrap().to_string()
}

/// After a mistake of the caller, the same devices go on.
#[test]
fn a_wrong_input_costs_nothing() {
    let mut all = start(&folder("steps-wrong"), NODES, KEPT).unwrap();
    let with = |name: &str, x: Option<Tensor>| {
        let mut g = given(0, 1);
        g.remove(name);
        g.extend(x.map(|x| (name.to_string(), x)));
        g
    };
    let mut said = |g| all.run(&g).unwrap_err().to_string();
    assert_eq!(said(with("q", None)), "these inputs are missing: `q`");
    assert_eq!(said(with("w", Some(Tensor::full(vec![1], 0.0)))), "there is no input `w`. The inputs are `k`, `kc`, `q`, `slot`, `v`, `vc`");
    assert_eq!(said(with("kc", Some(Tensor::full(vec![1], 0.0)))), "`kc` was given at the start, and stays on the devices");
    assert_eq!(said(with("q", Some(Tensor::full(vec![1, KV, G, 3], 0.0)))), "`q` has the size 3 along `hd` instead of 4\n  given    [1, 8, 4, 3]\n                     ^\n  needed   {tok:1, kv:8, g:4, hd:4}\n                              ^^^^");
    assert!(said(with("slot", Some(Tensor::full(vec![1], 0.5)))).starts_with("`slot`: "));
    assert!(said(with("slot", Some(Tensor::full(vec![6], 0.0)))).contains("tok"));
    assert_eq!(all.read("q").unwrap_err().to_string(), "`q` does not stay on the devices");
    let y = all.run(&given(0, 1)).unwrap();
    assert_eq!(y[0].shape(), [1, KV, G, HD]);
}

/// The reason is that of the device where it began, and not that the others were stopped.
#[test]
fn a_run_that_fails() {
    let mut all = start(&folder("steps-fails"), NODES, KEPT).unwrap();
    all.run(&given(0, 1)).unwrap();
    let mut wrong = given(1, 1);
    wrong.insert("slot".to_string(), Tensor::full(vec![1], 16.0));
    let said = all.run(&wrong).unwrap_err().to_string();
    assert!(said.starts_with("device 0: chip:") && said.contains("is 16, but the table or cache whose entry it names has only the entries 0 to 15"), "{said}");
    #[cfg(target_os = "linux")]
    assert!(!all.processes().iter().any(|p| runs_now(&p.to_string())));
    for again in [all.run(&given(1, 1)).err(), all.read("kc").err()] {
        assert_eq!(again.unwrap().to_string(), format!("the devices were stopped: {said}"));
    }
}

#[cfg(target_os = "linux")]
fn kill(pid: &str) {
    assert!(Command::new("kill").args(["-KILL", pid]).status().unwrap().success());
}

#[cfg(target_os = "linux")]
#[test_case(0; "the first")]
#[test_case(3; "the last")]
fn a_device_that_is_killed(victim: usize) {
    let mut all = start(&folder(&this_test()), NODES, KEPT).unwrap();
    all.run(&given(0, 1)).unwrap();
    let ids: Vec<String> = all.processes().iter().map(|p| p.to_string()).collect();
    kill(&ids[victim]);
    let said = all.run(&given(1, 1)).unwrap_err().to_string();
    assert_eq!(said, format!("device {victim}: its process has ended (signal: 9 (SIGKILL))"));
    assert!(!ids.iter().any(|p| runs_now(p)));
}

/// Device 0 sends x and waits for y. Only device 1 looks at the ids.
const LOOKUP: &str = "topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {row:3} f64 @chip:0
  nvswitch:sd1: send x group=chip from=0 to=1 → x.to1 : {row:3} f64 @chip:1  after(chip:ld1)
  chip:ld2: load ids ← ext → ids : {t:2} i32 @chip:1
  chip:e1: lookup x.to1[row], ids[t] axis=row → y : {t:2} f64 @chip:1  after(chip:ld2, nvswitch:sd1)
  nvswitch:sd2: send y group=chip from=1 to=0 → y.to0 : {t:2} f64 @chip:0  after(chip:e1)
  return y.to0
";

/// Device 0 is asked first, and fails too, but only because device 1 did.
#[test]
fn the_first_reason_is_said() {
    let (folder, parts) = parts(&folder("steps-reason"), LOOKUP);
    let mut all = parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), BTreeMap::new(), vec![], LIMIT).unwrap();
    let mut run = |ids: [f64; 2]| all.run(&tensors([("x", Tensor::new(vec![3], vec![5.0, 6.0, 7.0])), ("ids", Tensor::new(vec![2], ids.to_vec()))]));
    assert_eq!(run([2.0, 0.0]).unwrap()[0].data(), [7.0, 5.0]);
    let said = run([2.0, 3.0]).unwrap_err().to_string();
    assert!(said.starts_with("device 1: chip:e1: ") && said.contains("is 3, but the table or cache whose entry it names has only the entries 0 to 2"), "{said}");
}

/// A device that does not get its inputs tells the others, which may wait for it already. Here the test is the caller.
#[test]
fn a_device_without_its_inputs_stops_the_others() {
    let (folder, _) = parts(&folder("steps-no-inputs"), LOOKUP);
    let caller = Caller::bind().unwrap();
    let mut devices: Vec<_> = ["0", "1"].iter().map(|device| {
        let args = ["run", &folder, "--device", device, "--caller", &caller.address().unwrap().to_string(), "--timeout", "60"];
        let mut c = Command::new(MOONLET).args(args).stdin(Stdio::piped()).spawn().unwrap();
        writeln!(c.stdin.as_mut().unwrap(), "{}", caller.key()).unwrap();
        c
    }).collect();
    let mut talks = caller.wait::<TcpError>(2, LIMIT, || Ok(())).unwrap();
    let say = |what: &str, text: &str| Message::Say { what: what.to_string(), text: text.to_string() };
    let soon = || Some(Instant::now() + Duration::from_secs(20));
    talks.iter_mut().for_each(|t| t.tell(&say("start", "")).unwrap());
    let Message::Say { text: at, .. } = talks[0].hear(soon()).unwrap() else { panic!("no address") };
    talks[1].tell(&say("join", &at)).unwrap();
    for t in &mut talks {
        assert_eq!(t.hear(soon()).unwrap(), say("ready", ""));
        t.tell(&say("run", "")).unwrap();
    }
    talks[0].tell(&Message::Value { name: "x".to_string(), bytes: vec![0; 24] }).unwrap();
    talks[1].tell(&Message::Value { name: "other".to_string(), bytes: vec![0; 8] }).unwrap();
    let said: Vec<_> = talks.iter_mut().map(|t| t.hear(soon()).unwrap()).collect();
    assert!(matches!(&said[..], [Message::Failed { own: false, .. }, Message::Failed { own: true, why }] if why.contains("not the input that comes next")), "{said:?}");
    drop(talks);
    devices.iter_mut().for_each(|c| assert!(c.wait().unwrap().success()));
}

/// A program or a backend that cannot run the plan is found before any device starts.
#[test_case(|| Start::Built(".".into()), "device 0: an executable of `moonlet build` runs its program only once"; "an executable")]
#[test_case(|| Start::Myself(vec![]), "device 1: 1 instruction cannot run on the backend `mine`:\n  chip:e1: lookup: not implemented"; "an instruction that the backend does not have")]
fn devices_that_cannot_run_it(start: fn() -> Start, why: &str) {
    let (folder, parts) = parts(&folder(&this_test()), LOOKUP);
    let said = parts.start(&folder, &Kernels::new("mine"), |_| start(), BTreeMap::new(), vec![], LIMIT).err().unwrap().to_string();
    assert!(said.starts_with(why), "{said}");
}

/// A backend that has no instructions is refused for that, and not because a size is not known yet.
#[test]
fn a_backend_is_asked_with_the_largest_sizes() {
    let dir = folder("steps-largest");
    let (folder, parts) = parts(&dir, &compiled(&dir, NODES, KEPT));
    let carry = parts.carried();
    let said = parts.start(&folder, &Kernels::new("mine"), |_| Start::Myself(vec![]), empty(), carry, LIMIT).err().unwrap().to_string();
    assert!(said.contains("matmul: not implemented") && !said.contains("known only when"), "{said}");
}

#[test]
fn a_program_that_is_no_device() {
    let dir = folder("steps-no-device");
    let (folder, parts) = parts(&dir, &compiled(&dir, ALONE, "  chip: kv\n"));
    let carry = parts.carried();
    let said = parts.start(&folder, &Cpu, |_| Start::Program("true".into()), empty(), carry, LIMIT).err().unwrap().to_string();
    assert_eq!(said, "device 0: its process has ended (exit status: 0)");
}

#[cfg(target_os = "linux")]
#[test]
fn dropping_ends_the_devices() {
    let all = start(&folder("steps-drop"), NODES, KEPT).unwrap();
    let ids: Vec<String> = all.processes().iter().map(|p| p.to_string()).collect();
    assert!(ids.len() == 4 && ids.iter().all(|p| runs_now(p)));
    drop(all);
    assert!(!ids.iter().any(|p| runs_now(p)));
}

/// Device 1 multiplies for a long time, while device 0 waits for the result.
#[cfg(target_os = "linux")]
fn long_run(dir: &Path) -> (Running<'static>, BTreeMap<String, Tensor>) {
    let (folder, parts) = parts(dir, &system("there-and-back").replace("tok:8", "tok:2000").replace("b:5", "b:2000").replace("c:6", "c:2000"));
    let needed = parts.devices.iter().enumerate().flat_map(|(device, d)| Needed::of(&d.program, device, &Sizes::default()).unwrap());
    let inputs = needed.map(|n| (n.input, Tensor::full(whole_shape(&n.ty).unwrap(), 1.0))).collect();
    (parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), BTreeMap::new(), vec![], LIMIT).unwrap(), inputs)
}

/// A device that computes does not look at its connections, so it has to be ended.
#[cfg(target_os = "linux")]
#[test]
fn a_busy_device_is_ended() {
    let (mut all, inputs) = long_run(&folder("steps-busy"));
    let ids: Vec<String> = all.processes().iter().map(|p| p.to_string()).collect();
    let said = std::thread::scope(|s| {
        s.spawn(|| {
            let start = Instant::now();
            while computed(&ids[1]) < 200 && start.elapsed() < Duration::from_secs(60) {
                std::thread::sleep(Duration::from_millis(5));
            }
            kill(&ids[0]);
        });
        all.run(&inputs).unwrap_err().to_string()
    });
    assert_eq!(said, "device 0: its process has ended (signal: 9 (SIGKILL))");
    assert!(!runs_now(&ids[1]));
}

/// Stopped as Ctrl-C does it.
#[cfg(target_os = "linux")]
#[test]
fn stopped_from_another_thread() {
    let (mut all, inputs) = long_run(&folder("steps-stopped"));
    let ids: Vec<String> = all.processes().iter().map(|p| p.to_string()).collect();
    let stopper = all.stopper().unwrap();
    let start = Instant::now();
    let took = std::thread::scope(|s| {
        let stopped = s.spawn(|| {
            while computed(&ids[1]) < 200 && start.elapsed() < Duration::from_secs(60) {
                std::thread::sleep(Duration::from_millis(5));
            }
            stopper.stop();
            Instant::now()
        });
        assert!(matches!(all.run(&inputs), Err(moonlet_device::Error::Steps(StepsError::Stopped))));
        stopped.join().unwrap().elapsed()
    });
    assert!(took < Duration::from_secs(1) && !ids.iter().any(|p| runs_now(p)), "{took:?}");
    assert!(matches!(all.run(&inputs), Err(moonlet_device::Error::Steps(StepsError::Stopped))));
}

const VICTIM: &str = "MOONLET_TEST_CALLER";

/// Not a test, but the program that the next one kills. It starts devices, says which, and never ends them.
#[cfg(target_os = "linux")]
#[test]
fn caller() {
    let Ok(what) = std::env::var(VICTIM) else { return };
    let dir = folder(&format!("steps-caller-{what}"));
    let (mut all, inputs) = long_run(&dir);
    println!("\ndevices {}", all.processes().iter().map(|p| p.to_string()).collect::<Vec<_>>().join(" "));
    if what == "busy" {
        let _ = all.run(&inputs);
    }
    std::thread::sleep(Duration::from_secs(300));
}

/// If the caller is killed, nobody drops the [`Running`], so the devices have to end by themselves.
#[cfg(target_os = "linux")]
#[test_case("idle"; "while they wait")]
#[test_case("busy"; "while they compute")]
fn if_the_caller_is_killed_no_device_is_left(what: &str) {
    let mut caller = Command::new(std::env::current_exe().unwrap()).args(["--exact", "caller", "--nocapture"]).env(VICTIM, what).stdout(Stdio::piped()).spawn().unwrap();
    let mut lines = BufReader::new(caller.stdout.take().unwrap()).lines();
    let ids: Vec<String> = lines.find_map(|l| Some(l.unwrap().strip_prefix("devices ")?.split(' ').map(String::from).collect())).unwrap();
    let start = Instant::now();
    while what == "busy" && ids.iter().all(|p| computed(p) < 200) {
        assert!(start.elapsed() < Duration::from_secs(120), "no device computes");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(ids.iter().all(|p| runs_now(p)));
    // everybody can read this, so the key is not in it
    let line = String::from_utf8(std::fs::read(format!("/proc/{}/cmdline", ids[0])).unwrap()).unwrap();
    assert!(line.contains("--caller") && line.split('\0').all(|a| a.parse::<Key>().is_err()), "{line}");
    kill(&caller.id().to_string());
    caller.wait().unwrap();
    let start = Instant::now();
    while ids.iter().any(|p| runs_now(p)) {
        assert!(start.elapsed() < Duration::from_secs(20), "devices are left");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A cache of 5 rows and 3 columns, which no number of devices here divides. All its numbers are negative, so a padded 0 that takes part in a
/// computation changes every result: it is the largest, and it has a share in `softmax`.
const PADDED: &str = "\
dim ctx:5, h:3, one:1

step(x : {one, h} f64, kc : {ctx, h} f64, slot : {one} i32):
  kc = kc[ctx=slot <- x]
  rows = softmax(kc, over=ctx)
  columns = softmax(kc, over=h)
  top = amax(kc, over=ctx)
  low = amax(kc * -1, over=h)
  return rows, columns, top, low, kc
";

fn padded(dir: &Path, topology: &str, lines: &str) -> String {
    std::fs::write(dir.join("g.topo.moonlet"), topology).unwrap();
    std::fs::write(dir.join("m.logical.moonlet"), PADDED).unwrap();
    std::fs::write(dir.join("p.place.moonlet"), format!("place step on G:\n{lines}")).unwrap();
    let (code, out, err) = compiles(&dir.join("p.place.moonlet"), &[]);
    assert_eq!(code, 0, "{err}");
    out
}

/// Row `t` of the cache, as a run writes it.
fn row(t: usize) -> Tensor {
    Tensor::new(vec![1, 3], (0..3).map(|h| -1.0 - ((t * 5 + h * 7) % 11) as f64 / 8.0).collect())
}

/// The cache after so many runs, and the results of the last one, without any code of the compiler.
fn after(runs: usize) -> [Tensor; 5] {
    let mut kc = Tensor::full(vec![5, 3], -4.0);
    (0..runs).for_each(|t| kc.put(&[t, 0], &row(t)));
    let at = |t: usize, h: usize| kc.data()[t * 3 + h];
    let share = |x: f64, all: &[f64]| x.exp() / all.iter().map(|x| x.exp()).sum::<f64>();
    let (rows, columns) = (|t| (0..3).map(|h| at(t, h)).collect::<Vec<_>>(), |h| (0..5).map(|t| at(t, h)).collect::<Vec<_>>());
    let cells = |f: &dyn Fn(usize, usize) -> f64| Tensor::new(vec![5, 3], (0..15).map(|n| f(n / 3, n % 3)).collect());
    let most = |all: Vec<f64>| all.into_iter().fold(f64::MIN, f64::max);
    let top = Tensor::new(vec![3], (0..3).map(|h| most(columns(h))).collect());
    let low = Tensor::new(vec![5], (0..5).map(|t| most(rows(t).iter().map(|x| -x).collect())).collect());
    [cells(&|t, h| share(at(t, h), &columns(h))), cells(&|t, h| share(at(t, h), &rows(t))), top, low, kc.clone()]
}

#[track_caller]
fn near(found: &[Tensor], want: &[Tensor]) {
    for (a, b) in found.iter().zip(want) {
        assert!(a.shape() == b.shape() && a.data().iter().zip(b.data()).all(|(a, b)| (a - b).abs() < 1e-14), "{a:?}\n{b:?}");
    }
}

const ROWS: &str = "  node: ctx\n  node: kc.new.ctx\n";
const COLUMNS: &str = "  chip: h\n  chip: kc.new.h\n";
const BOTH: &str = "  node: ctx\n  chip: h\n  node: kc.new.ctx\n  chip: kc.new.h\n";
const OVER_FOUR: &str = "  node,chip: ctx\n  node,chip: kc.new.ctx\n";

/// The padded result stays where it is, and is the next input. Its padding is in no result, however often it goes round.
#[test_case(ROWS; "rows")]
#[test_case(COLUMNS; "columns")]
#[test_case(BOTH; "both axes")]
#[test_case(OVER_FOUR; "a device that has only padding")]
fn a_cache_with_padding_stays(lines: &str) {
    let dir = folder(&this_test());
    let (folder, parts) = parts(&dir, &padded(&dir, NODES, lines));
    let carry = parts.carried();
    let mut all = parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), tensors([("kc", Tensor::full(vec![5, 3], -4.0))]), carry, LIMIT).unwrap();
    for t in 0..5 {
        let found = all.run(&tensors([("x", row(t)), ("slot", Tensor::new(vec![1], vec![t as f64]))])).unwrap();
        let want = after(t + 1);
        near(&found, &want[..4]);
        assert!(all.read("kc").unwrap().same_bits(&want[4]), "after run {t}");
    }
}

/// The same through files: `kc.new.npy` has the padding, and is the next `kc.npy`.
#[test_case(ROWS, &[6, 3]; "rows")]
#[test_case(COLUMNS, &[5, 4]; "columns")]
#[test_case(BOTH, &[6, 4]; "both axes")]
#[test_case(OVER_FOUR, &[8, 3]; "a device that has only padding")]
fn a_file_with_padding_is_the_next_input(lines: &str, shape: &[usize]) {
    let dir = folder(&this_test());
    let parts = split(&dir, &padded(&dir, NODES, lines));
    let (inputs, f64s) = (dir.join("in"), Format::f64());
    std::fs::create_dir(&inputs).unwrap();
    let give = |name: &str, x: &Tensor, format: &Format| {
        let _ = std::fs::remove_file(inputs.join(format!("{name}.npy")));
        npy::write(&inputs.join(format!("{name}.npy")), x, format).unwrap();
    };
    give("kc", &Tensor::full(vec![5, 3], -4.0), &f64s);
    for t in 0..5 {
        give("x", &row(t), &f64s);
        give("slot", &Tensor::new(vec![1], vec![t as f64]), &Format::standard("i32"));
        let out = dir.join(format!("out{t}"));
        let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&out)]);
        assert_eq!(code, 0, "{err}");
        let want = after(t + 1);
        let read = |name: &str, shape: &[usize]| npy::read(&out.join(format!("{name}.npy")), shape, &f64s).unwrap();
        near(&["rows", "columns", "top", "low"].iter().zip(&want).map(|(n, w)| read(n, w.shape())).collect::<Vec<_>>(), &want[..4]);
        let mut padded = Tensor::full(shape.to_vec(), 0.0);
        padded.put(&[0, 0], &want[4]);
        let cache = read("kc.new", shape);
        assert_eq!(cache, padded, "after run {t}");
        give("kc", &cache, &f64s);
    }
}

/// An input can have only as much padding as the program itself adds, and only 0 in it.
#[test_case(&[6, 4], Some([5, 0]) => "axis 0 has 6 cells, and those after the first 5 are padding, which must be 0, but one is 2"; "a row")]
#[test_case(&[6, 4], Some([0, 3]) => "axis 1 has 4 cells, and those after the first 3 are padding, which must be 0, but one is 2"; "a column")]
#[test_case(&[6, 4], Some([5, 3]) => "axis 0 has 6 cells, and those after the first 5 are padding, which must be 0, but one is 2"; "the corner")]
#[test_case(&[6, 4], None => ""; "nothing but 0")]
#[test_case(&[6, 3], None => "the shape is [6, 3], the program needs [5, 3]"; "one axis only")]
#[test_case(&[8, 4], None => "the shape is [8, 4], the program needs [5, 3]"; "more than the program adds")]
fn padding_that_is_not_the_programs(shape: &[usize], cell: Option<[usize; 2]>) -> String {
    let dir = folder(&this_test());
    let parts = split(&dir, &padded(&dir, NODES, BOTH));
    let inputs = dir.join("in");
    std::fs::create_dir(&inputs).unwrap();
    let mut kc = Tensor::full(shape.to_vec(), 0.0);
    cell.iter().for_each(|at| kc.put(at, &Tensor::full(vec![1, 1], 2.0)));
    for (name, x, format) in [("kc", &kc, "f64"), ("x", &row(0), "f64"), ("slot", &Tensor::full(vec![1], 0.0), "i32")] {
        npy::write(&inputs.join(format!("{name}.npy")), x, &Format::standard(format)).unwrap();
    }
    let (code, _, err) = moonlet(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join("out"))]);
    let said = err.lines().find_map(|l| l.split_once("kc.npy: ")).map_or("", |(_, why)| why).to_string();
    assert_eq!(code == 0, said.is_empty(), "{err}");
    // the same for a value that is given when the devices start
    let (folder, parts) = { let text = std::fs::read_to_string(parts.join("system.moonlet")).unwrap(); let at = dir.join("again"); std::fs::create_dir(&at).unwrap(); self::parts(&at, &text) };
    let carry = parts.carried();
    let started = parts.start(&folder, &Cpu, |_| Start::Program(MOONLET.into()), tensors([("kc", kc)]), carry, LIMIT);
    match started {
        Ok(mut all) => assert!(said.is_empty() && all.read("kc").unwrap().shape() == [5, 3]),
        Err(e) if cell.is_some() => assert_eq!(e.to_string(), "the cells that padding adds to `kc` must be 0: `{ctx:5▹6/node, h:3▹4/chip} f64`"),
        Err(e) => assert!(!said.is_empty() && e.to_string().starts_with(&format!("`kc` has the size {} along `ctx` instead of 5", shape[0])), "{e}"),
    }
    said
}
