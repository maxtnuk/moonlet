//! The definitions against what is computed, the three models on two processes against a computation written here a second time, and the
//! numbers in the README.

use moe::{backend, experts, top_softmax, Weights, EXPERTS, TOP_SOFTMAX};
use moonlet::{Op, System};
use moonlet_cost::Work;
use moonlet_runtime::{check_rules, npy, random, Format, Outcome, Tensor};
use std::path::{Path, PathBuf};
use std::process::Command;

const HERE: &str = env!("CARGO_MANIFEST_DIR");
const NAMES: [&str; 3] = ["all", "chosen", "fetched"];
const TOK: usize = 6;
const HIDDEN: usize = 8;
const FFN: usize = 12;
const EXPERT: usize = 8;

/// What `moonlet` of the workspace around this example prints, on both streams.
fn moonlet(args: &[&str]) -> String {
    let manifest = format!("{HERE}/../../Cargo.toml");
    let out = Command::new(env!("CARGO")).args(["run", "--quiet", "--manifest-path", &manifest, "--bin", "moonlet", "--"]).args(args).env("SHOW_WORK", "1").output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "moonlet {args:?}: {text}");
    text
}

fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn input(name: &str, shape: &[usize]) -> Tensor {
    npy::read(&Path::new(HERE).join(format!("inputs/{name}.npy")), shape, &Format::standard("f32")).unwrap()
}

/// The two best experts of every token by sorting, and their Mlp cell by cell.
fn expected() -> Tensor {
    let [x, router] = [input("x", &[TOK, HIDDEN]), input("p_router", &[EXPERT, HIDDEN])];
    let [gate, up] = ["p_experts_gate", "p_experts_up"].map(|n| input(n, &[EXPERT, FFN, HIDDEN]));
    let down = input("p_experts_down", &[EXPERT, HIDDEN, FFN]);
    let mut y = Tensor::full(vec![TOK, HIDDEN], 0.0);
    for t in 0..TOK {
        let along = |w: &Tensor, row: usize| (0..HIDDEN).map(|h| x.data()[t * HIDDEN + h] * w.data()[row * HIDDEN + h]).sum::<f64>();
        let mut scores: Vec<(f64, usize)> = (0..EXPERT).map(|e| (along(&router, e), e)).collect();
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        let all = scores[0].0.exp() + scores[1].0.exp();
        for (score, e) in &scores[..2] {
            for f in 0..FFN {
                let (g, u) = (along(&gate, e * FFN + f), along(&up, e * FFN + f));
                let wide = score.exp() / all * g / (1.0 + (-g).exp()) * u;
                (0..HIDDEN).for_each(|h| y.data_mut()[t * HIDDEN + h] += wide * down.data()[(e * HIDDEN + h) * FFN + f]);
            }
        }
    }
    y
}

/// Compiles a model and runs it on two processes: its system, what the run says, and its result.
fn run(name: &str) -> (String, String, Tensor) {
    let dir = folder(name);
    let at = |file: &str| dir.join(file).to_str().unwrap().to_string();
    moonlet(&["compile", &format!("{HERE}/{name}.place.moonlet"), "-o", &at("system.moonlet")]);
    moonlet(&["split", &at("system.moonlet"), "-o", &at("parts")]);
    let device = format!("chip={}", env!("CARGO_BIN_EXE_moe"));
    let said = moonlet(&["run", &at("parts"), "--inputs", &format!("{HERE}/inputs"), "--results", &at("out"), "--device-program", &device]);
    let y = npy::read(&dir.join(format!("out/{name}.npy")), &[TOK, HIDDEN], &Format::standard("f32")).unwrap();
    (std::fs::read_to_string(at("system.moonlet")).unwrap(), said, y)
}

/// Multiplications of one device in lines that `moonlet-cost` can count, and the bytes that it gives to others.
fn counted(system: &str) -> (u64, u64) {
    let (mut muls, mut bytes) = (0, 0);
    for i in moonlet_cost::facts(&System::parse("system.moonlet", system).unwrap()).unwrap() {
        match i.work {
            Work::Compute(c) => muls += c.muls.unwrap_or(0),
            Work::Comm(c) => bytes += c.bytes_in,
        }
    }
    (muls, bytes)
}

/// The same values three times, and the table of the README: pairs and multiplications for each device, and bytes.
#[test]
fn three_models_on_two_processes() {
    let (want, page) = (expected(), std::fs::read_to_string(format!("{HERE}/README.md")).unwrap());
    let router = (TOK * HIDDEN * EXPERT) as u64;
    let pair = (3 * HIDDEN * FFN + 2 * FFN) as u64;
    for name in NAMES {
        let (system, said, y) = run(name);
        for (a, b) in y.data().iter().zip(want.data()) {
            assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{name}: {a} instead of {b}");
        }
        let (muls, bytes) = counted(&system);
        let mut lines: Vec<&str> = said.lines().filter(|l| l.starts_with("experts ")).collect();
        lines.sort();
        let pairs: Vec<u64> = match name {
            // the router is all that is counted, and the instruction says the rest
            "chosen" => { assert_eq!(muls, router); lines.iter().map(|l| l.split(' ').nth(4).unwrap().parse().unwrap()).collect() }
            _ => { assert!(lines.is_empty() && (muls - router).is_multiple_of(pair)); vec![(muls - router) / pair; 2] }
        };
        assert_eq!(pairs.len(), 2, "{said}");
        let row = format!("| `{name}` | {}, {} | {}, {} | {bytes} |", pairs[0], pairs[1], pairs[0] * pair, pairs[1] * pair);
        assert!(page.contains(&row), "not in the README: {row}");
    }
}

/// What the devices compute alone, put together as the definitions say, is the undivided result.
#[test]
fn the_rules_are_right() {
    for def in [TOP_SOFTMAX, EXPERTS] {
        moonlet::ops::register(def.parse::<moonlet::OpDef>().unwrap()).unwrap();
    }
    let tried = |op: &str, inputs: &[(&str, Tensor)]| {
        let inputs: Vec<_> = inputs.iter().map(|(ty, x)| (ty.parse().unwrap(), x.clone())).collect();
        let tried = check_rules(&op.parse::<Op>().unwrap(), &inputs, &backend()).unwrap();
        let [mut same, mut refused] = [vec![], vec![]];
        for t in tried {
            let to = if t.outcome == Outcome::Same { &mut same } else { assert!(matches!(t.outcome, Outcome::Refused(_))); &mut refused };
            if !to.contains(&t.axis.to_string()) { to.push(t.axis.to_string()) }
        }
        (same, refused)
    };
    let scores = random(&[2, 3, 4], 1);
    let (same, refused) = tried("top_softmax x[b, tok, e] over=e n=2", &[("{b:2, tok:3, e:4} f64", scores.clone())]);
    assert_eq!((same, refused), (vec!["b".into(), "tok".into()], vec!["e".into()]));

    let w = |seed, shape| random(shape, seed);
    let given = [("{b:2, tok:3, e:4} f64", top_softmax(&scores, 2, 2)), ("{b:2, tok:3, h:5} f64", w(2, &[2, 3, 5])), ("{e:4, f:6, h:5} f64", w(3, &[4, 6, 5])), ("{e:4, f:6, h:5} f64", w(4, &[4, 6, 5])), ("{e:4, h:5, f:6} f64", w(5, &[4, 5, 6]))];
    let (mut same, mut refused) = tried("experts s[b, tok, e], x[b, tok, h], g[e, f, h], u[e, f, h], d[e, h, f] over=e hid=h wide=f", &given);
    same.sort();
    refused.sort();
    assert_eq!((same, refused), (vec!["b".into(), "e".into(), "f".into(), "tok".into()], vec!["h".into()]));
}

#[test]
fn equal_scores_choose_the_first() {
    let y = top_softmax(&Tensor::new(vec![2, 3], vec![1.0, 1.0, 1.0, -5.0, 7.0, 7.0]), 1, 2);
    assert_eq!(y.data(), [0.5, 0.5, 0.0, 0.0, 0.5, 0.5]);
}

/// NaN in the weights of an expert would be in the result if anything were computed with them.
#[test]
fn an_expert_that_nobody_chose_is_not_computed() {
    let mut gate = Tensor::full(vec![2, 3, 2], 1.0);
    gate.data_mut()[6..].fill(f64::NAN);
    let (up, down) = (Tensor::full(vec![2, 3, 2], 1.0), Tensor::full(vec![2, 2, 3], 1.0));
    let w = Weights { gate: &gate, up: &up, down: &down };
    let x = Tensor::full(vec![2, 2], 0.5);
    let (y, pairs) = experts(&Tensor::new(vec![2, 2], vec![1.0, 0.0, 0.0, 0.0]), &x, &w);
    let one = 3.0 / (1.0 + (-1.0_f64).exp());
    assert!(pairs == 1 && y.data()[..2].iter().all(|v| (v - one).abs() < 1e-12) && y.data()[2..] == [0.0, 0.0], "{y:?}");
    let (y, pairs) = experts(&Tensor::new(vec![2, 2], vec![0.0, 1.0, 1.0, 0.0]), &x, &w);
    assert!(pairs == 2 && y.data()[0].is_nan() && y.data()[2].is_finite());
}
