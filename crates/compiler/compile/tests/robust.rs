//! Texts that nobody would write: no panic, no endless work, and an answer that can be shown.

mod common;
use common::changes::{change, Random, Work};
use common::*;
use moonlet::Topology;
use moonlet_compile::{Placement, MAX_PROBLEMS};
use moonlet_logical::Flat;
use std::time::Duration;

/// Reads, prints and binds. What can be read has to print and read back as the same placement. Gives how far it came.
fn all(text: &str, models: &[Flat], topologies: &[Topology]) -> usize {
    let p = match Placement::parse(text) {
        Ok(p) => p,
        Err(all) => {
            assert!(!all.is_empty() && all.len() <= MAX_PROBLEMS + 1, "{text}");
            shown(&all, text);
            return 0;
        }
    };
    let printed = p.to_string();
    let again = Placement::parse(&printed).unwrap_or_else(|e| panic!("{}\n--- from\n{text}\n--- printed\n{printed}", shown(&e, &printed)));
    assert_eq!(again, p, "{text}");
    assert_eq!(again.to_string(), printed);
    let mut fits = false;
    for (m, t) in models.iter().flat_map(|m| topologies.iter().map(move |t| (m, t))) {
        match p.bind(m, t) {
            Ok((plan, warnings)) => {
                fits = true;
                assert!(!plan.to_string().is_empty());
                shown(&warnings, text);
                // the canonical text means the same
                assert_eq!(again.bind(m, t).unwrap().0, plan);
            }
            Err(all) => {
                assert!(!all.is_empty() && all.len() <= MAX_PROBLEMS, "{text}");
                shown(&all, text);
            }
        }
    }
    1 + fits as usize
}

fn models() -> (Vec<Flat>, Vec<Topology>) {
    let read = |file: &str| text(&root().join(file));
    let models = ["tests/logical/llama", "examples/mlp/mlp"].map(|f| flat(&read(&format!("{f}.logical.moonlet"))));
    let topologies = ["tests/topology/chips-4", "tests/topology/chips-12", "tests/topology/pods-2x3x8", "tests/topology/uneven", "examples/mlp/one-node", "examples/mlp/two-nodes"];
    (models.into(), topologies.map(|f| topology(&read(&format!("{f}.topo.moonlet")))).into())
}

/// Every kind of line, and a comment everywhere.
const ALL_LINES: &str = "# every kind of line
use llama.logical.moonlet  # the model
use pods.topo.moonlet
# before the head
place model on G:  # after the head
  # before a line
  pod: layer (4·2)
  chip: (kv:4 · g)
  node,chip: layers.up.ffn, layers.down.ffn
  chip: vocab  # an order
  block.q, ids → whole  # a value
  head → chip: vocab
# at the end
";

#[test]
fn long_texts() {
    let (m, t) = models();
    let head = "place model on G:\n";
    let texts = [
        format!("{head}  chip: {}\n", "(".repeat(300_000)),
        format!("{head}  chip: ({})\n", vec!["kv"; 50_000].join(" · ")),
        format!("{head}  chip: ({})\n", vec!["kv:4294967296"; 50_000].join(" · ")),
        format!("{head}  node: layer ({})\n", vec!["18446744073709551615"; 50_000].join("·")),
        format!("{head}  {}: kv\n", vec!["chip"; 50_000].join(",")),
        format!("{head}  chip: {}x\n", "x.".repeat(50_000)),
        format!("{head}  chip: {}\n", "x".repeat(1_000_000)),
        format!("{head}{}", "  chip: kv\n".repeat(50_000)),
        format!("{head}{}", "  chip: nothing\n".repeat(50_000)),
        format!("{head}{}", "  kv → (chip)\n".repeat(50_000)),
        format!("{head}{}", "  ids → whole\n".repeat(50_000)),
        format!("{head}  {} → whole\n", vec!["ids"; 50_000].join(", ")),
        format!("{head}  {} → whole\n", vec!["x"; 50_000].join(".")),
        head.repeat(50_000),
        "use x\n".repeat(50_000),
        "#\n".repeat(50_000),
        ")\n".repeat(50_000),
    ];
    for text in &texts {
        let work = Work::start();
        assert!(all(text, &m, &t) < 2, "{:.80}", text);
        assert!(work.so_far() < Duration::from_secs(20), "{:.80}: {:?}", text, work.so_far());
    }
}

const PIECES: [&str; 49] = [
    "(", ")", "·", "→", "->", "*", ":", ",", ".", "#", "\n", "\n  ", "\t", " ", "\r\n", "\u{feff}", "0", "1", "2", "3", "4", "8", "24", "99999999999999999999", "18446744073709551615", "chip", "node", "pod", "kv", "g", "ffn",
    "layer", "layers.up.ffn", "kv:4 · g", "(kv · g)", "layer (3·3)", "kv → (chip·node)", "place ", "use ", " on ", "z → chip: h", "z → chip: whole", "whole", "attention.k", "layer.y, z → whole", "é", "\u{d55c}", "🦀", "return",
];

/// `CHANGES=50000 cargo test --release -p moonlet-compile --test robust changed` tries more, in each of four threads.
#[test]
fn changed_files() {
    let mut samples: Vec<String> = files(&root().join("examples"), "").iter().flat_map(|d| placements(d)).collect::<Vec<_>>().iter().map(|p| text(p)).collect();
    samples.extend(files(&root().join("tests/mistakes"), ".txt").iter().flat_map(|f| cases(&text(f)).1).map(|c| c.uses + &c.lines));
    samples.push(ALL_LINES.to_string());
    samples.push("place model on G:\n  pod,node: layer\n  chip: (kv:4 · g)\n  chip: ffn\n  chip: vocab # shared\n".to_string());
    let number = |name: &str, default: usize| std::env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(default);
    let (n, first) = (number("CHANGES", 3000), number("SEED", 1));
    let (samples, (m, t)) = (&samples, &models());
    let part = move |seed: usize| {
        let mut r = Random(seed as u64);
        let (mut reached, mut slowest) = ([0; 3], Duration::ZERO);
        for k in 0..n {
            let text = change(&samples[k % samples.len()], &PIECES, &mut r);
            let work = Work::start();
            reached[std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| all(&text, m, t))).unwrap_or_else(|_| panic!("change {k} of seed {seed}:\n{text}"))] += 1;
            slowest = slowest.max(work.so_far());
        }
        println!("seed {seed}: {n} texts, {} not read, {} read, {} of them fit, slowest {slowest:?}", reached[0], n - reached[0], reached[2]);
        assert!(reached.iter().all(|k| *k > n / 50), "{reached:?} of {n}");
        assert!(slowest < Duration::from_secs(10), "{slowest:?}");
    };
    std::thread::scope(|s| (first..first + 4).for_each(|seed| drop(s.spawn(move || part(seed)))));
}
