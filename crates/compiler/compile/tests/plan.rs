//! What a placement means: which piece of an axis every device has.

mod common;
use common::changes::Random;
use common::*;
use moonlet::{Digit, Size};
use moonlet_compile::{Placement, Plan};
use std::collections::HashMap;

const LLAMA: &str = include_str!("logical/llama.logical.moonlet");
const PODS: &str = include_str!("topology/pods-2x3x8.topo.moonlet");

fn plan(function: &str, lines: &str) -> Plan {
    let text = format!("place {function} on G:\n{lines}");
    let p = Placement::parse(&text).unwrap_or_else(|p| panic!("{}", shown(&p, &text)));
    assert_eq!(p.to_string(), text);
    p.bind(&flat(LLAMA), &topology(PODS)).unwrap_or_else(|p| panic!("{}", shown(&p, &text))).0
}

fn axes(p: &Plan) -> Vec<String> {
    p.axes().iter().map(|a| a.to_string()).collect()
}

fn input(p: &Plan, function: &str, name: &str) -> String {
    p.inputs(function).unwrap().iter().find(|(n, _)| *n == name).unwrap().1.to_string()
}

#[test]
fn divisions() {
    // the outer level counts most, unless a line says otherwise
    let p = plan("model", "  node,chip: ffn\n");
    assert_eq!(axes(&p), ["ffn:32▹48/(node·chip)"]);
    assert_eq!(input(&p, "model", "layers_up"), "{layer:6, hidden:16, ffn:32▹48/(node·chip)} f32 ^pod");
    assert_eq!(input(&p, "block", "p_up"), "{hidden:16, ffn:32▹48/(node·chip)} f32 ^pod");
    assert_eq!(input(&p, "block", "p_q"), "{hidden:16, kv:8, g:4, hd:4} f32 ^");
    assert_eq!(axes(&plan("model", "  node,chip: ffn\n  ffn → (chip·node)\n")), ["ffn:32▹48/(chip·node)"]);
    // the parts of a level stay together
    let p = plan("model", "  chip: (kv:4 · g)\n  node,chip: ffn\n  ffn → (chip·node)\n");
    assert_eq!(axes(&p)[2], "ffn:32▹48/(chip.a·chip.b·node)");
    // several axes share the devices, and a level is cut where one of them ends
    let p = plan("model", "  chip: (kv:4 · g)\n  chip: ffn\n");
    assert_eq!(axes(&p), ["kv:8/chip.a", "g:4/chip.b", "ffn:32/(chip.a·chip.b)"]);
    assert_eq!(p.splits().iter().map(|s| s.to_string()).collect::<Vec<_>>(), ["split chip = chip.a:4 × chip.b:2"]);
    assert_eq!(input(&p, "block", "p_k"), "{hidden:16, kv:8/chip.a, hd:4} f32 ^pod ^node ^chip.b");
    // one piece is not a division
    assert_eq!(axes(&plan("model", "  chip: (kv:8 · g:1)\n")), ["kv:8/chip", "g:4"]);
}

/// They say nothing about the inputs, and the plan writes them as the placement does.
#[test]
fn single_values() {
    let lines = "  node: tok\n  ids, head → whole\n  block.q → chip: kv\n  h → chip: tok\n";
    let p = plan("model", lines);
    let changed: Vec<String> = p.to_string().lines().filter_map(|l| l.strip_prefix("changed: ").map(String::from)).collect();
    assert_eq!(changed, ["ids → whole", "head → whole", "block.q → chip: kv", "h → chip: tok"]);
    assert_eq!(input(&p, "model", "head"), "{hidden:16, vocab:32} f32 ^");
}

#[test]
fn single_inputs() {
    let p = plan("model", "  chip: layers.up.ffn, head.vocab\n");
    assert_eq!(p.axes(), []);
    assert_eq!(input(&p, "model", "layers_up"), "{layer:6, hidden:16, ffn:32/chip} f32 ^pod ^node");
    assert_eq!(input(&p, "model", "layers_down"), "{layer:6, ffn:32, hidden:16} f32 ^");
    assert_eq!(input(&p, "model", "embed"), "{vocab:32, hidden:16} f32 ^");
    assert_eq!(input(&p, "model", "head"), "{hidden:16, vocab:32/chip} f32 ^pod ^node");
}

#[test]
fn layers() {
    let p = plan("model", "  pod,node: layer (1·1·1·1·1·1)\n");
    assert_eq!(p.group_of_layer(4), Some(vec![1, 1]));
    assert_eq!(p.group_of_layer(6), None);
    // the last block and the first ones are smaller
    let b = plan("model", "  chip: hidden\n  pod,node: layer\n").blocks().unwrap();
    assert_eq!(b.sizes, [1; 6]);
    let p = plan("model", "  node: layer (1·2·3)\n");
    assert_eq!((0..6).map(|l| p.group_of_layer(l).unwrap()[0]).collect::<Vec<_>>(), [0, 1, 1, 2, 2, 2]);
    // layers are not in types
    assert_eq!(p.axes(), []);
    assert_eq!(input(&p, "model", "layers_up"), "{layer:6, hidden:16, ffn:32} f32 ^");
}

/// The value of every digit on every device, by its name.
fn digits(levels: &[(String, usize)], parts: &HashMap<String, Vec<usize>>, device: usize) -> HashMap<String, usize> {
    let (mut rest, mut all) = (device, HashMap::new());
    for (name, count) in levels.iter().rev() {
        let mut here = rest % count;
        rest /= count;
        all.insert(name.clone(), here);
        for (letter, n) in ('a'..='z').zip(parts.get(name).into_iter().flatten()).collect::<Vec<_>>().into_iter().rev() {
            all.insert(format!("{name}.{letter}"), here % n);
            here /= n;
        }
    }
    all
}

/// Random lines `a,b: (x · y · z)`, compared with a plain calculation of the piece from the number of the device.
#[test]
fn pieces_of_every_device() {
    let mut r = Random(7);
    let (mut good, mut cut, mut padded) = (0, 0, 0);
    for _ in 0..4000 {
        let levels: Vec<(String, usize)> = ["pod", "node", "chip"][r.below(3)..].iter().map(|n| (n.to_string(), [2, 3, 4, 6, 8, 12][r.below(6)])).collect();
        let mut topo = "level chip device\n".to_string();
        for (k, (name, n)) in levels.iter().enumerate().rev() {
            let above = if k == 0 { "all" } else { &levels[k - 1].0 };
            topo += &format!("level {above} = {name} × {n}  ib bw=1\n");
        }
        let used: Vec<&(String, usize)> = levels.iter().filter(|_| r.below(3) > 0).collect();
        let sizes: Vec<usize> = (0..1 + r.below(3)).map(|_| [2, 3, 4, 6, 8, 16, 30][r.below(7)]).collect();
        if used.is_empty() {
            continue;
        }
        let axis = |k: usize| ["a", "b", "c"][k];
        let list = |all: Vec<String>, by: &str| all.join(by);
        let logical = format!("f(x : {{{}}}):\n  return x\n", list(sizes.iter().enumerate().map(|(k, n)| format!("{}:{n}", axis(k))).collect(), ", "));
        let what = list((0..sizes.len()).map(|k| axis(k).to_string()).collect(), " · ");
        let place = format!("place f on G:\n  {}: ({what})\n", list(used.iter().map(|l| l.0.clone()).collect(), ","));
        let Ok((p, _)) = place.parse::<Placement>().unwrap().bind(&flat(&logical), &topology(&topo)) else { continue };
        good += 1;
        let parts: HashMap<String, Vec<usize>> = p.splits().iter().map(|s| (s.level.to_string(), s.parts.clone())).collect();
        cut += !parts.is_empty() as usize;
        let count = |d: &Digit| d.part.map_or_else(|| levels.iter().find(|l| l.0 == d.level.as_str()).unwrap().1, |p| parts[d.level.as_str()][p.place()]);
        let mut step: usize = used.iter().map(|l| l.1).product();
        let all: usize = levels.iter().map(|l| l.1).product();
        for (axis, size) in p.axes().iter().zip(&sizes) {
            let pieces: usize = axis.split.iter().map(count).product();
            let full = match axis.size {
                Size::Exact(n) => n,
                Size::Padded { actual, to } => {
                    padded += 1;
                    assert_eq!(actual, *size);
                    assert!(to > actual && to - actual < pieces, "{place}");
                    to
                }
                Size::Unknown | Size::UpTo(_) | Size::PaddedUpTo { .. } => panic!("{place}"),
            };
            assert_eq!(full % pieces, 0);
            step /= pieces;
            for device in 0..all {
                let now = digits(&levels, &parts, device);
                // the number of the device among those that the line tells apart
                let number = used.iter().fold(0, |n, l| n * l.1 + now[&l.0]);
                let piece = axis.split.iter().fold(0, |n, d| n * count(d) + now[&d.to_string()]);
                assert_eq!(piece, number / step % pieces, "device {device}: {axis}\n{topo}{logical}{place}");
            }
        }
    }
    println!("{good} plans, {cut} with cut levels, {padded} padded axes");
    assert!(good > 1500 && cut > 200 && padded > 200, "{good} {cut} {padded}");
}

/// Everything public can go to another thread, and has no lifetime.
#[test]
fn threads() {
    fn all<T: Send + Sync + 'static>() {}
    use moonlet_compile::placement::*;
    all::<(Placement, Line, LineKind, LevelRef)>();
    all::<(What, Part, InputAxis)>();
    all::<(Plan, moonlet_compile::Blocks, moonlet_compile::Problem)>();
}
