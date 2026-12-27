//! Text that nobody would write: no panic, no endless work, and an answer that can be shown.

mod common;
use common::changes::{change, Random, Work};
use common::*;
use moonlet_logical::{flatten, File, Options};
use std::time::Duration;

/// Reads, prints, flattens and shows. What can be read has to print and read back as the same file.
fn all(text: &str) -> Result<String, String> {
    let shown = |p: Vec<moonlet_logical::Problem>| p.iter().map(|p| p.show("x", text)).collect::<String>();
    let file = File::parse(text).map_err(shown)?;
    let printed = file.to_string();
    let again = File::parse(&printed).unwrap_or_else(|p| panic!("{}\n--- from\n{text}\n--- printed\n{printed}", shown(p)));
    assert_eq!(again, file, "{text}");
    assert_eq!(again.to_string(), printed);
    // an error here is not looked at: with very many layers, a program can be too large only if they are written out
    drop(flatten(&file, Options { unroll: true, ..Options::default() }).map_err(shown));
    let (flat, warnings) = flatten(&file, Options::default()).map_err(shown)?;
    shown(warnings);
    // without the comments that say which layer a step belongs to
    let flat: String = flat.to_string().lines().map(|l| format!("{}\n", l.split("  #").next().unwrap())).collect();
    // the flat text is a logical file too, and flattening it changes nothing
    let file = File::parse(&flat).unwrap_or_else(|p| panic!("{p:?}\n{flat}"));
    match flatten(&file, Options::default()) {
        Ok((again, _)) => assert_eq!(again.to_string(), flat, "from\n{text}"),
        Err(p) => panic!("{p:?}\n{flat}"),
    }
    Ok(flat)
}

fn error(text: &str, part: &str) {
    let work = Work::start();
    let e = all(text).expect_err(part);
    assert!(e.contains(part), "{e}");
    assert!(e.len() < 100_000, "{} bytes", e.len());
    assert!(work.so_far() < Duration::from_secs(20), "{part}: {:?}", work.so_far());
}

const HEAD: &str = "dim t:8\nf(x : {t}):\n  return ";

/// Waiting is no work, and computing is.
#[cfg(target_os = "linux")]
#[test]
fn only_work_counts() {
    let (work, clock) = (Work::start(), std::time::Instant::now());
    std::thread::sleep(Duration::from_millis(300));
    assert!(work.so_far() < Duration::from_millis(200), "{:?}", work.so_far());
    while work.so_far() < Duration::from_millis(200) {
        assert!(clock.elapsed() < Duration::from_secs(60), "{:?}", work.so_far());
    }
}

#[test]
fn long_and_deep_lines() {
    error(&format!("{HEAD}{}x{}\n", "(".repeat(100_000), ")".repeat(100_000)), "nested more than 32 deep");
    error(&format!("{HEAD}{}\n", "(".repeat(100_000)), "nested more than 32 deep");
    error(&format!("{HEAD}{}x\n", "silu(".repeat(100_000)), "nested more than 32 deep");
    error(&format!("{HEAD}x{}\n", " + x".repeat(100_000)), "at most 96 operators");
    error(&format!("{HEAD}x{}\n", "[t=1]".repeat(100_000)), "at most 96 operators");
    error(&format!("{HEAD}x{}\n", "⟨π t⟩".repeat(100_000)), "at most 96 operators");
    error(&format!("{HEAD}{}\n", "x".repeat(1_000_000)), "longer than 128 characters");
    error(&format!("{HEAD}x {}\n", "y ".repeat(500_000)), "expected the end of the line");
    error(&format!("{HEAD}silu({}x)\n", "x, ".repeat(100_000)), "takes one value");
    error(&format!("{HEAD}x.{}y\n", "y.".repeat(100_000)), "is not a group of weights");
    error(&format!("dim t:{}\n", "9".repeat(100_000)), "too large");
    error(&")".repeat(100_000), "closes nothing");
    error(&"f(\n".repeat(100_000), "never closed");
    error(&" \u{feff}x\n".repeat(100_000), "is indented");
    let axes: Vec<String> = (0..10_000).map(|n| format!("a{n}:2")).collect();
    error(&format!("f(x : {{{}}}):\n  return x\n", axes.join(", ")), "at most 64 axes");
    // as deep as is allowed
    let deep = format!("{}x{}", "silu(".repeat(32), ")".repeat(32));
    all(&format!("{HEAD}{deep}{}\n", " + x".repeat(96))).unwrap();
}

#[test]
fn files_that_ask_for_too_much() {
    // every function calls the next one twice
    let twice = |n: usize| (0..n).map(|k| format!("f{k}(x):\n  return f{}(x) + f{}(x)\n", k + 1, k + 1)).collect::<String>();
    error(&format!(r#"dim t:8
f(x : {{t}}):
  return f0(x)
{}f40(x):
  return x + x
"#, twice(40)), "too large");
    let long = "y".repeat(120);
    let named = twice(40).replace('f', &long);
    error(&format!(r#"dim t:8
f(x : {{t}}):
  return {long}0(x)
{named}{long}40(x):
  return x + x
"#), "too large");
    let deep = (0..20_000).map(|k| format!("f{k}(x):\n  return f{}(x)\n", k + 1)).collect::<String>();
    error(&format!(r#"dim t:8
f(x : {{t}}):
  return f0(x)
{}"#, deep), "deep");
}

#[test]
fn deep_expressions_in_deep_calls() {
    let deep = |inner: String| format!("{}{inner}{}{}", "silu(".repeat(30), ")".repeat(30), " + x".repeat(60));
    let chain: String = (0..40).map(|k| format!("f{k}(x):\n  return {}\n", deep(format!("f{}(x)", k + 1)))).collect();
    error(&format!(r#"dim t:8
f(x : {{t}}):
  return f0(x)
{chain}f40(x):
  return x
"#), "nested more than 250 deep");
}

#[test]
fn large_groups_of_weights() {
    // groups of weights that contain two of the next one, or themselves
    let groups: String = (0..30).map(|k| format!("params G{k}:\n  a, b : G{}\n", k + 1)).collect();
    error(&format!(r#"dim t:8
{groups}params G30:
  a : {{t}}
f(p : G0):
  return p.a
"#), "too large");
    error(r#"dim t:8
params G:
  a : G
f(p : G):
  return p.a
"#, "Does `G` contain itself?");
}

#[test]
fn very_many_layers_and_lines() {
    // more layers than anyone has
    let layers = r#"g(x, y, w):
  return x + w, y
f(x : {t}, p : {n, t}):
  a, b = repeat g over n (x, x ; p)
  return a + b
"#;
    error(&format!("dim t:8, n:999999999999\n{layers}"), "too large");
    let same: String = (0..20_000).map(|_| "  x = x + x\n").collect();
    all(&format!("dim t:8\nf(x : {{t}}):\n{same}  return x\n")).unwrap();
}

#[test]
fn very_many_mistakes() {
    // many mistakes: only the first ones are kept
    error(&format!("dim t:8\nf(x : {{t}}):\n{}  return x\n", "  y = z\n  y = x -\n".repeat(50_000)), "a value to subtract");
    error(&format!("dim t:8\nf(x : {{t}}):\n{}  return x\n", "  y = z\n".repeat(50_000)), "there is no value `z`");
}

/// Example files, and how many of them, at the start, have no mistakes.
fn samples() -> (Vec<String>, usize) {
    let all = |dir: &str| files(&root().join(dir), ".moonlet").into_iter().filter(|p| !p.ends_with("mistakes.logical.moonlet")).map(|p| text(&p));
    let mut samples: Vec<String> = all("examples").chain(all("tests/older")).collect();
    let valid = samples.len();
    samples.extend(files(&root().join("tests/mistakes"), ".txt").iter().flat_map(|f| cases(&text(f)).1).map(|c| c.shared + &c.lines));
    (samples, valid)
}

const PIECES: [&str; 65] = [
    "(", ")", "[", "]", "{", "}", "*", "*[", "+", "·", "⊙", "⟨π hd⟩", "→", "->", "<-", "←", "<=", "≤", "=", ":", ",", ".", ";", "#", "\n", "\n  ", "\t", " ", "\r\n", "\u{feff}",
    "0", "1", "99999999999999999999", "-", "/", "@", "x", "p", "hidden", "tok", "layer", "ffn=wide", "over", "repeat ", "rename ", "shift(", "return ", "params ", "dim ", "where ", "and ",
    "same ", "layer[0..1]", "..", "'", "\"", "é", "\u{d55c}", "🦀", "softmax(x, over=t)", "eps=1e-6", "0.5", " bf16", " i32", "convert(x, to=f32)",
];

/// `CHANGES=50000 cargo test --release -p moonlet-logical --test robust changed` tries more, in each of four threads.
#[test]
fn changed_files() {
    let (samples, valid) = samples();
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(default);
    let (n, first) = (number("CHANGES", 1500), number("SEED", 1));
    let samples = &samples;
    let part = move |seed: usize| {
        let mut r = Random(seed as u64);
        let (mut good, mut read, mut slowest) = (0, 0, Duration::ZERO);
        for k in 0..n {
            // mostly from files without mistakes
            let from = if k % 4 == 0 { &samples[..] } else { &samples[..valid] };
            let text = change(&from[k / 4 % from.len()], &PIECES, &mut r);
            let work = Work::start();
            let result = std::panic::catch_unwind(|| all(&text)).unwrap_or_else(|_| panic!("change {k} of seed {seed}:\n{text}"));
            read += File::parse(&text).is_ok() as usize;
            good += result.is_ok() as usize;
            slowest = slowest.max(work.so_far());
        }
        println!("seed {seed}: {n} texts, {read} could be read, {good} accepted, slowest {slowest:?}");
        assert!(read > n / 5 && good > n / 50 && good < read, "{read} and {good} of {n}");
        assert!(slowest < Duration::from_secs(10), "{slowest:?}");
    };
    std::thread::scope(|s| (first..first + 4).for_each(|seed| drop(s.spawn(move || part(seed)))));
}
