//! Facts and times of small examples equal those counted by hand. The arithmetic is written next to the expected values.

use moonlet_cost::models::{Basic, ModelError, Ring};
use moonlet_cost::{facts, json, schedule, table, Across, CommFacts, ComputeFacts, CostModel, Error, Fact, LinkUse, Loaded, NoTime, Seconds, Shape, Work};
use moonlet::{dtype::Precision, ops::Instructions, DType, System};
use test_case::test_case;

const NODE_CHIP: &str = include_str!("ir/ffn-node-chip.system.moonlet");
const CHIP_NODE: &str = include_str!("ir/ffn-chip-node.system.moonlet");
/// Three stages within one level, on a topology with nvlink, nvswitch and pcie links.
const G3: &str = include_str!("ir/g3.system.moonlet");

fn try_facts(text: &str) -> Result<Vec<Fact>, Error> {
    facts(&System::parse("x", text).unwrap_or_else(|e| panic!("{e}")))
}

fn work(text: &str, at: &str) -> Work {
    try_facts(text).unwrap().into_iter().find(|f| f.at == at).unwrap_or_else(|| panic!("no {at}")).work
}

fn comm(text: &str, at: &str) -> CommFacts {
    match work(text, at) {
        Work::Comm(c) => c,
        w => panic!("{w:?}"),
    }
}

fn compute(text: &str, at: &str) -> ComputeFacts {
    match work(text, at) {
        Work::Compute(c) => c,
        w => panic!("{w:?}"),
    }
}

fn link(kind: &str, bw: impl Into<Option<u64>>, sharing: usize, count: usize) -> LinkUse {
    LinkUse { kind: kind.to_string(), bw: bw.into().map(|b| b.to_string().parse().unwrap()), sharing, count }
}

fn system(topology: &[&str], program: &[&str]) -> String {
    let lines = |ls: &[&str]| ls.iter().map(|l| format!("  {l}\n")).collect::<String>();
    format!("topology\n{}\nprogram\n{}", lines(topology), lines(program))
}

/// The facts of a loop are those of its rounds: 3 × 2 cells on each chip.
#[test]
fn every_round_of_a_loop_counts() {
    let topology = ["level chip device", "level node = chip × 2  nvswitch bw=900"];
    let ty = "{a:4/chip} f64";
    let text = |lines: &[String]| system(&topology, &lines.iter().map(|l| l.as_str()).collect::<Vec<_>>());
    let load = format!("chip:ld1: load x ← ext → x : {ty}");
    let loops = text(&[load.clone(), format!("chip:lp1: loop l:3 carry h=x → y : {ty}  after(chip:ld1)"), format!("  chip:e1@l: silu h[a/chip] → b@l : {ty}"), "  yield b@l".into(), "return y".into()]);
    let e = |k: usize, x: &str, y: &str, after: &str| format!("chip:e1@{k}: silu {x}[a/chip] → {y} : {ty}  after(chip:{after})");
    let flat = text(&[load, e(0, "x", "b@0", "ld1"), e(1, "b@0", "b@1", "e1@0"), e(2, "b@1", "y", "e1@1"), "return y".into()]);
    let facts = try_facts(&loops).unwrap();
    assert_eq!(facts.iter().filter(|f| f.at.starts_with("chip:e1@")).count(), 3);
    assert_eq!(format!("{facts:?}"), format!("{:?}", try_facts(&flat).unwrap()));
}

/// In a round, x[t/i, h/j] has 2 × 2 of the 4 × 6 cells. The loop over j is in every round of the one over i.
#[test]
fn rounds_of_a_loop_over_pieces() {
    let text = system(&["level chip device", "level node = chip × 2  nvswitch bw=900"], &[
        "chip:ld1: load x ← ext → x : {t:4, h:6} f64 ^",
        "chip:lp1: loop i:2 → y : {t:4, h:6} f64 ^  after(chip:ld1)",
        "  chip:lp2: loop j:3 → z : {t:4/i, h:6} f64 ^",
        "    chip:e1: silu x[t/i, h/j] → a : {t:4/i, h:6/j} f64 ^",
        "    yield a",
        "  chip:e2: silu z[t/i, h] → b : {t:4/i, h:6} f64 ^  after(chip:lp2)",
        "  yield b",
        "chip:e3: silu y[t, h] → c : {t:4, h:6} f64 ^  after(chip:lp1)",
        "return c",
    ]);
    let all = try_facts(&text).unwrap();
    let bytes = |f: &Fact| if let Work::Compute(c) = &f.work { c.bytes_written } else { 0 };
    let said: Vec<String> = all.iter().map(|f| format!("{} {} {:?}", f.name(), bytes(f), f.after)).collect();
    assert_eq!(said, [
        "chip:ld1 192 []",
        "chip:e1 in round 0, 0 32 [0]", "chip:e1 in round 0, 1 32 [1]", "chip:e1 in round 0, 2 32 [2]", "chip:e2 in round 0 96 [3]",
        "chip:e1 in round 1, 0 32 [4]", "chip:e1 in round 1, 1 32 [5]", "chip:e1 in round 1, 2 32 [6]", "chip:e2 in round 1 96 [7]",
        "chip:e3 192 [8]",
    ]);
    let table = table::instrs("f", &all, &[]);
    assert!(table.contains("| chip:e1 ×6 | silu | 32 | 32 |") && table.contains("| chip:e2 ×2 |") && table.matches("| chip:e").count() == 3, "{table}");
    assert!(json::facts(&[("f".into(), all)]).contains("{\"at\": \"chip:e1\", \"rounds\": [1, 2], \"binary\": \"chip\""));
    let long = text.replace("t:4", "t:100000").replace("i:2", "i:100000");
    assert_eq!(try_facts(&long).unwrap_err(), Error::TooLong { most: 100_000 });
}

fn near(a: Result<Seconds, NoTime>, b: f64) {
    let a = a.unwrap();
    assert!((a - b).abs() <= 1e-12 * b, "{a} ≠ {b}");
}

#[test]
fn compute_by_hand() {
    // piece of x 8·4 = 32, piece of W 4·(16/4) = 16 → reads 48 cells. Output 8·4 = 32 cells. Multiplications: tok 8 · hidden 4 · ffn 4 = 128
    let want = ComputeFacts { kind: "matmul", bytes_read: 48 * 2, bytes_written: 32 * 2, muls: Some(128), steps: 0, bytes_permuted: 0, ..Default::default() };
    assert_eq!(compute(NODE_CHIP, "chip:m1"), want);
    let want = ComputeFacts { kind: "load", bytes_read: 0, bytes_written: 16 * 4, muls: Some(0), steps: 0, bytes_permuted: 0, ..Default::default() };
    assert_eq!(compute(&NODE_CHIP.replace("bf16", "f32"), "chip:ld2"), want);
}

#[test]
fn comm_by_hand() {
    // node 2 × chip 2. Across chips: 2 groups; each of the 4 devices goes out and in through its own switch → 8 directions, one group each
    let ag1 = comm(NODE_CHIP, "nvswitch:ag1");
    assert_eq!(ag1, CommFacts { kind: "all_gather", bytes_in: 64, bytes_out: 128, group_size: 2, groups: 2, links: vec![link("nvswitch", 900, 1, 8)], shape: Some(Shape::Switch), order: None });
    // across nodes: both groups cross sw.node ↔ sw.pod (2 ib links, 4 directions)
    let ag2 = comm(NODE_CHIP, "ib:ag2");
    assert_eq!((ag2.bytes_in, ag2.bytes_out, ag2.group_size, ag2.groups), (128, 256, 2, 2));
    assert_eq!(ag2.links, [link("ib", 50, 2, 4), link("nvswitch", 900, 1, 8)]);
}

/// With S bytes, the three stages take S/450, S/64 and S/25 ns, 0.0578 S in total.
#[test]
fn s44_example() {
    let s = 512.0; // 4 · 16 cells × 8 bytes
    let (a, b, c) = (comm(G3, "nvlink:ar1"), comm(G3, "pcie:ar2"), comm(G3, "ib:ar3"));
    assert_eq!([&a, &b, &c].map(|f| (f.bytes_in, f.group_size, f.groups)), [(512, 2, 4); 3]);
    // number of links (twice as many directions): stage 1, 4 direct nvlinks; stage 2, 8 of chip — sw.node; stage 3, 8 of chip — nic and 2 between nics (two groups each)
    assert_eq!(a.links, [link("nvlink", 450, 1, 8)]);
    assert_eq!(b.links, [link("pcie", 64, 1, 16)]);
    assert_eq!(c.links, [link("ib", 50, 2, 4), link("pcie", 64, 1, 16)]);
    near(Ring.communication_time(&a), s / 450.0 * 1e-9);
    near(Ring.communication_time(&b), s / 64.0 * 1e-9);
    near(Ring.communication_time(&c), s / 25.0 * 1e-9);
    let sum = [a, b, c].iter().map(|f| Ring.communication_time(f).unwrap()).sum::<f64>();
    assert_eq!(format!("{:.4}", sum / s * 1e9), "0.0578");
}

#[test]
fn basic_is_s44_plus_latency() {
    let m = Basic::parse("muls_per_s 1e12\nmemory_bytes_per_s 1e9 # comment\nlatency.nvswitch 1e-6\nlatency.ib 5e-6\n").unwrap();
    // 1/2 · 256 bytes, two groups sharing 50 GB/s; latency is the larger of the two
    near(m.communication_time(&comm(NODE_CHIP, "ib:ag2")), 5e-6 + 128.0 * 2.0 / 50e9);
    // 160 bytes ÷ 1e9 > 128 multiplications ÷ 1e12
    near(m.compute_time(&compute(NODE_CHIP, "chip:m1")), 160e-9);
    assert!(m.compute_time(&compute(NODE_CHIP, "chip:ld1")).is_err());
    assert!(m.communication_time(&comm(G3, "nvlink:ar1")).unwrap_err().to_string().contains("latency.nvlink"));
}

/// Only the instructions named have a speed of their own. It counts in place of the 128 multiplications and 160 bytes. A `load` has no time without it.
#[test]
fn an_instruction_with_its_own_speed() {
    let m = |more: &str| Basic::parse(&format!("muls_per_s 1e12\nmemory_bytes_per_s 1e9\nlatency.ib 5e-6\nlatency.nvswitch 1e-6\n{more}")).unwrap();
    let (matmul, load, gather) = (compute(NODE_CHIP, "chip:m1"), compute(NODE_CHIP, "chip:ld2"), comm(NODE_CHIP, "ib:ag2"));
    near(m("bytes_per_s.matmul 4e9").compute_time(&matmul), 40e-9); // faster than the memory
    near(m("bytes_per_s.load 1e8").compute_time(&matmul), 160e-9);
    near(m("bytes_per_s.load 1e8").compute_time(&load), 32.0 / 1e8);
    assert!(m("bytes_per_s.matmul 1").compute_time(&load).unwrap_err().to_string().contains("bytes_per_s.load"));
    near(m("bytes_per_s.load 1").communication_time(&gather), 5e-6 + 128.0 * 2.0 / 50e9);
    assert!(m("bytes_per_s.all_gather 1").communication_time(&gather).unwrap_err().to_string().contains("links"));
}

const BIG: [&str; 3] = ["level chip device", "level node = chip × 8  nvswitch bw=900", "level pod = node × 2  ib bw=50"];

/// If the partial sum covers only one of the two digits of chip, groups have the size of that digit.
#[test]
fn group_is_the_partial_digits() {
    let t = system(
        &BIG[..2],
        &[
            "split chip = chip.a:4 × chip.b:2",
            "chip:ld1: load x ← ext → x : {tok:4, kv:8/chip.a} f64 ^chip.b",
            "chip:ld2: load W ← ext → W : {kv:8/chip.a, hidden:4} f64 ^chip.b",
            "chip:m1: matmul x[tok, kv/chip.a], W[kv/chip.a, hidden] contract=kv → y.p : {tok:4, hidden:4} f64 +chip.a ^chip.b  after(chip:ld1, chip:ld2)",
            "nvswitch:ar1: all_reduce y.p group=chip.a op=sum order=[0 1 2 3] → y : {tok:4, hidden:4} f64 ^  after(chip:m1)",
            "return y",
        ],
    );
    let f = comm(&t, "nvswitch:ar1");
    assert_eq!((f.group_size, f.groups, f.links), (4, 2, vec![link("nvswitch", 900, 1, 16)]));
}

/// Padding counts: 16 padded to 18 and split in three gives 6 cells each.
#[test]
fn padded_size() {
    let t = system(
        &["level chip device", "level node = chip × 3  nvswitch bw=900"],
        &[
            "chip:ld1: load y ← ext → y : {tok:2, ffn:16} f64 ^",
            "chip:pd1: pad y axis=ffn 16→18 → y.s : {tok:2, ffn:16▹18/chip} f64  after(chip:ld1)",
            "nvswitch:ag1: all_gather y.s group=chip axis=ffn order=[0 1 2] → y.g : {tok:2, ffn:16▹18} f64 ^  after(chip:pd1)",
            "chip:tr1: trim y.g axis=ffn → y.t : {tok:2, ffn:16} f64 ^  after(nvswitch:ag1)",
            "return y.t",
        ],
    );
    assert_eq!(compute(&t, "chip:pd1"), ComputeFacts { kind: "pad", bytes_read: 12 * 8, bytes_written: 12 * 8, muls: Some(0), steps: 0, bytes_permuted: 0, ..Default::default() });
    assert_eq!(compute(&t, "chip:tr1"), ComputeFacts { kind: "trim", bytes_read: 32 * 8, bytes_written: 32 * 8, muls: Some(0), steps: 0, bytes_permuted: 0, ..Default::default() });
    let f = comm(&t, "nvswitch:ag1");
    assert_eq!((f.bytes_in, f.bytes_out, f.group_size, f.groups), (12 * 8, 36 * 8, 3, 1));
}

/// Instructions run by owners only, and a one-way send: the 8 chips of node 0 send to the same chips of node 1.
#[test]
fn owner_and_send() {
    let t = system(
        &BIG,
        &[
            "chip:ld1: load x ← ext → x : {tok:4, hidden:8/chip} f64 @node:0",
            "chip:ld2: load W ← ext → W : {hidden:8/chip, ffn:4} f64 @node:0",
            "chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:4, ffn:4} f64 +chip @node:0  after(chip:ld1, chip:ld2)",
            "nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3 4 5 6 7] → y : {tok:4, ffn:4} f64 ^chip @node:0  after(chip:m1)",
            "ib:sd1: send y group=node from=0 to=1 → y.to1 : {tok:4, ffn:4} f64 ^chip @node:1  after(nvswitch:ar1)",
            "return y.to1",
        ],
    );
    let f = comm(&t, "nvswitch:ar1");
    assert_eq!((f.group_size, f.groups, f.links), (8, 1, vec![link("nvswitch", 900, 1, 16)]));
    let f = comm(&t, "ib:sd1");
    assert_eq!((f.group_size, f.groups), (2, 8));
    // the eight share sw.node[0] → sw.pod → sw.node[1]; the 16 directions on the chip side are used by one each
    assert_eq!(f.links, [link("ib", 50, 8, 2), link("nvswitch", 900, 1, 16)]);
    let e = Ring.communication_time(&f).unwrap_err();
    assert_eq!(e.downcast_ref(), Some(&ModelError::NoFormula { instruction: "send" }), "{e}");
}

#[test]
fn a_bandwidth_need_not_be_whole() {
    let t = NODE_CHIP.replace("nvswitch bw=900", "nvswitch bw=0.125");
    let (f, whole) = (comm(&t, "nvswitch:ag1"), comm(NODE_CHIP, "nvswitch:ag1"));
    assert_eq!(f.links[0].bw.unwrap().bytes_per_s(), 125e6);
    // 7200 times as slow
    near(Ring.communication_time(&f), Ring.communication_time(&whole).unwrap() * 7200.0);
    let out = json::facts(&[("a".to_string(), try_facts(&t).unwrap())]);
    assert!(out.contains(r#"{"kind": "nvswitch", "bw": 0.125, "sharing": 1, "count": 8}"#), "{out}");
}

/// A link written without a bandwidth gives `None`, and models cannot determine a time.
#[test]
fn missing_bw_stays_missing() {
    let t = NODE_CHIP.replace("nvswitch bw=900", "nvswitch");
    let f = comm(&t, "nvswitch:ag1");
    assert_eq!(f.links, [link("nvswitch", None, 1, 8)]);
    assert!(Ring.communication_time(&f).unwrap_err().to_string().contains("is unknown"));
    let out = json::facts(&[("a".to_string(), try_facts(&t).unwrap())]);
    assert!(out.contains(r#"{"kind": "nvswitch", "bw": null, "sharing": 1, "count": 8}"#), "{out}");
}

#[test]
fn stops_with_a_reason() {
    let uneven = NODE_CHIP.replace("  level pod = node × 2  ib bw=50\n", "  level pod = node × 2  ib bw=50\n  level node[1] = chip × 4  nvswitch bw=900\n");
    assert!(try_facts(&uneven).unwrap_err().to_string().contains("groups differ in size"));
    let wrong = NODE_CHIP.replace("y : {tok:8, ffn:16} bf16 ^", "y : {tok:8, ffn:16/node} bf16 ^chip");
    assert!(try_facts(&wrong).unwrap_err().to_string().contains("violation"));
}

/// Two chips with three memories. A cell has 4 bytes.
fn in_memories(lines: &str, result: &str) -> String {
    format!("topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory hbm of chip  dram size=1GiB
  memory sram of chip  scratchpad size=1MiB  from hbm bw=2
  memory regs of chip  scratchpad size=1MiB  from sram bw=8
  compute matmul in sram, regs

program
  chip:ld1: load x ← ext → x : {{t:10, h:20}} f32 ^
  chip:ld2: load w ← ext → w : {{h:20, o:5}} f32 ^
{lines}
  return {result}
")
}

const PRODUCT: &str = "  chip:cp1: copy x[t, h] → x.s : {t:10, h:20} f32 ^ in sram  after(chip:ld1)
  chip:cp2: copy w[h, o] → w.s : {h:20, o:5} f32 ^ in sram  after(chip:ld2)
  chip:cp3: copy w.s[h, o] → w.r : {h:20, o:5} f32 ^ in regs  after(chip:cp2)
  chip:m1: matmul x.s[t, h], w.r[h, o] contract=h → y.s : {t:10, o:5} f32 ^ in sram  after(chip:cp1, chip:cp3)
  chip:cp4: copy y.s[t, o] → y : {t:10, o:5} f32 ^  after(chip:m1)
  chip:e1: silu y[t, o] → z : {t:10, o:5} f32 ^  after(chip:cp4)";

/// x has 800 bytes, w 400 and y 200. A GB/s is a byte in a ns.
#[test_case("chip:cp1", "" => 400; "into sram")]
#[test_case("chip:cp3", "" => 50; "from sram on, by the bandwidth between those two")]
#[test_case("chip:cp4", "" => 100; "back")]
#[test_case("chip:cp4", "start 1e-7" => 200; "a copy begins like all that a device computes")]
#[test_case("chip:m1", "" => 100; "the 1000 bytes in sram take longer than the 400 in regs and the 1000 multiplications")]
#[test_case("chip:m1", "muls_per_s 5e9" => 200; "the multiplications take longer")]
#[test_case("chip:m1", "memory_bytes_per_s.regs 2e9" => 200; "the other memory is slower")]
#[test_case("chip:m1", "bytes_per_s.matmul 2e9" => 700; "a speed of its own for all 1400 bytes")]
#[test_case("chip:e1", "" => 400; "in the default memory")]
fn time_in_several_memories(at: &str, other: &str) -> u64 {
    let all = "muls_per_s 1e12\nmemory_bytes_per_s 1e9\nmemory_bytes_per_s.sram 1e10\nmemory_bytes_per_s.regs 1e11";
    let name = other.split(' ').next().unwrap();
    let constants: String = all.lines().filter(|l| l.split(' ').next() != Some(name)).chain([other]).map(|l| format!("{l}\n")).collect();
    let time = Basic::parse(&constants).unwrap().compute_time(&compute(&in_memories(PRODUCT, "z"), at)).unwrap();
    (time * 1e9).round() as u64
}

#[test_case("chip:m1", "", "" => "the constants have no `memory_bytes_per_s.regs`, how much a device reads and writes there in a second: add the line `memory_bytes_per_s.regs <bytes per second>`"; "no speed of a memory")]
#[test_case("chip:cp4", "", " bw=2" => "the topology does not say how fast values get from `hbm` to `sram` and back: write `from hbm bw=<GB/s>` at the end of the line of `memory sram`"; "no bandwidth")]
#[test_case("chip:cp1", "bytes_per_s.copy 1", "" => "`bytes_per_s.copy` is not used: the time of a copy follows from the `bw=` between the two memories, which the topology has"; "a speed of copy")]
fn no_time_in_several_memories(at: &str, more: &str, left_out: &str) -> String {
    let text = in_memories(PRODUCT, "z");
    let text = if left_out.is_empty() { text } else { text.replacen(left_out, "", 1) };
    Basic::parse(&format!("muls_per_s 1\nmemory_bytes_per_s 1\nmemory_bytes_per_s.sram 1\n{more}")).unwrap().compute_time(&compute(&text, at)).unwrap_err().to_string()
}

/// The last of the 6 cells is padding, which comes from nowhere.
#[test]
fn padding_on_the_way_to_another_memory() {
    let pad = compute(&in_memories("  chip:pd1: pad w axis=o 5→6 → w.s : {h:20, o:5▹6} f32 ^ in sram  after(chip:ld2)", "x, w"), "chip:pd1");
    assert_eq!(pad.across, Some(Across { memory: "sram".to_string(), from: "hbm".to_string(), bw: Some("2".parse().unwrap()), bytes: 20 * 5 * 4 }));
    assert_eq!(pad.elsewhere, [("sram".to_string(), 480)].into());
}

/// 400 bytes go over 2 GB/s in 200 ns, and 880 are read and written.
#[test_case("" => 200; "no speed of its own")]
#[test_case("bytes_per_s.pad 8.8e9" => 200; "its own speed is faster than the way between the memories")]
#[test_case("bytes_per_s.pad 1e9" => 880; "its own speed is slower")]
#[test_case("bytes_per_s.pad 1e9\nstart 1e-7" => 980; "and it begins like all that a device computes")]
fn padding_with_a_speed_of_its_own(more: &str) -> u64 {
    let pad = compute(&in_memories("  chip:pd1: pad w axis=o 5→6 → w.s : {h:20, o:5▹6} f32 ^ in sram  after(chip:ld2)", "x, w"), "chip:pd1");
    let basic = Basic::parse(&format!("muls_per_s 1\nmemory_bytes_per_s 1\n{more}")).unwrap();
    (basic.compute_time(&pad).unwrap() * 1e9).round() as u64
}

/// 1600 bytes for the softmax, and as many to put the 800 in order before it, all in sram.
#[test]
fn softmax_in_another_memory() {
    let f = ComputeFacts { kind: "softmax", bytes_read: 800, bytes_written: 800, bytes_permuted: 800, elsewhere: [("sram".to_string(), 1600)].into(), ..Default::default() };
    let basic = Basic::parse("muls_per_s 1e12\nmemory_bytes_per_s 1\nmemory_bytes_per_s.sram 1e10").unwrap();
    near(Ok(basic.compute_time(&f).unwrap()), 320e-9);
}

/// Every round copies its own piece: 2 of the 10 rows, 160 bytes.
#[test]
fn copies_in_a_loop() {
    let text = in_memories("  chip:lp1: loop i:5 → y : {t:10, h:20} f32 ^  after(chip:ld1)
    chip:cp1: copy x[t/i, h] → p.s : {t:10/i, h:20} f32 ^ in sram
    chip:e1: silu p.s[t/i, h] → q.s : {t:10/i, h:20} f32 ^ in sram  after(chip:cp1)
    chip:cp2: copy q.s[t/i, h] → q : {t:10/i, h:20} f32 ^  after(chip:e1)
    yield q", "y, w");
    let all = try_facts(&text).unwrap();
    let basic = Loaded(Basic::parse("muls_per_s 1e12\nmemory_bytes_per_s 1\nmemory_bytes_per_s.sram 1e10").unwrap());
    let seconds: Vec<_> = all.iter().map(|f| f.work.time(&basic).unwrap()).collect();
    // a round takes 80 + 32 + 80 ns, and a copy is in the lane for computing, so nothing overlaps
    let s = schedule(&all, &seconds);
    near(Ok(s.one_by_one), 5.0 * 192e-9);
    near(Ok(s.overlapped), 5.0 * 192e-9);
}

#[test]
fn memories_in_json() {
    let out = json::facts(&[("a".to_string(), try_facts(&in_memories(PRODUCT, "z")).unwrap())]);
    for part in [
        r#""bytes_permuted": 0, "elsewhere": {"regs": 400, "sram": 1000}, "across": null}"#,
        r#""bytes_permuted": 0, "elsewhere": {"sram": 800}, "across": {"memory": "sram", "from": "hbm", "bw": 2, "bytes": 800}}"#,
        r#""kind": "silu", "bytes_read": 200, "bytes_written": 200, "muls": null, "steps": 0, "bytes_permuted": 0}"#,
    ] {
        assert!(out.contains(part), "{part}\n{out}");
    }
}

/// The same topology and expression, only the digit order of ffn differs. Crossing the slow ib with small pieces gathers faster.
#[test]
fn compare_two_placements() {
    let files: Vec<_> = [("node·chip", NODE_CHIP), ("chip·node", CHIP_NODE)].map(|(n, t)| (n.to_string(), try_facts(t).unwrap())).into();
    let out = table::compare(&files, &[("ring", &Ring)]);
    // (1) ag1 64 B ÷ 900 · ag2 128 B × 2 ÷ 50  (2) ag1 64 B × 2 ÷ 50 · ag2 128 B ÷ 900
    assert!(out.contains("| nvswitch | all_gather | 1 | 1 | 7.111e-11 | 1.422e-10 |"), "{out}");
    assert!(out.contains("| ib | all_gather | 1 | 1 | 5.120e-9 | 2.560e-9 |"), "{out}");
    assert!(out.contains("| total |  | 5 | 5 | 5.191e-9 (+ 3 without a time) | 2.702e-9 (+ 3 without a time) |"), "{out}");
}

#[test]
fn constants_file() {
    let example = Basic::parse(include_str!("../example.constants")).unwrap();
    assert_eq!(example.latency["ib"], 5e-6);
}

#[test_case("muls_per_s 1"; "a constant is missing")]
#[test_case("muls_per_s 1\nmemory_bytes_per_s 0"; "zero")]
#[test_case("muls_per_s 1\nmemory_bytes_per_s 1\nmemory_bytes_per_s.sram 0"; "another memory of zero")]
#[test_case("muls_per_s 1\nmemory_bytes_per_s 1\nlatncy.ib 1"; "an unknown name")]
#[test_case("muls_per_s 1\nmemory_bytes_per_s 1\nbytes_per_s.sofmax 1"; "a speed of no instruction")]
#[test_case("muls_per_s 1\nmemory_bytes_per_s 1\nbytes_per_s.softmax 0"; "a speed of zero")]
#[test_case("muls_per_s x"; "not a number")]
fn constants_that_cannot_be_used(text: &str) {
    assert!(Basic::parse(text).is_err());
}

/// In a 4×4 grid of rings, the groups of a row use only the links of their row, and no link is shared.
#[test]
fn rings_of_a_grid() {
    let t = system(
        &["level core device", "level row = core × 4  wire bw=100  ring", "level grid = row × 4  wire bw=100  ring"],
        &[
            "core:ld1: load x ← ext → x : {tok:4, h:8/core} f64 ^row",
            "core:ld2: load W ← ext → W : {h:8/core, o:4} f64 ^row",
            "core:m1: matmul x[tok, h/core], W[h/core, o] contract=h → y.p : {tok:4, o:4} f64 ^row +core  after(core:ld1, core:ld2)",
            "wire:ar1: all_reduce y.p group=core op=sum order=[0 1 2 3] → y : {tok:4, o:4} f64 ^  after(core:m1)",
            "return y",
        ],
    );
    let ar = comm(&t, "wire:ar1");
    // 4 rows of 4 links, both directions
    assert_eq!((ar.group_size, ar.groups, ar.links), (4, 4, vec![link("wire", 100, 1, 32)]));
}

/// The shape of the level is a fact, and the ring model takes it into account: S = 4 · 4 cells × 4 bytes = 64 bytes over 4 devices.
#[test_case("", "any", Some(Shape::Switch), 96.0; "switch: one ring, 2 · 3/4 · S")]
#[test_case("  line", "any", Some(Shape::Line), 96.0; "line: one ring, back over the same links")]
#[test_case("  ring", "any", Some(Shape::Ring), 48.0; "ring: two rings with half each")]
#[test_case("  full", "any", Some(Shape::Full), 32.0; "full: 2 · S/4 over each link")]
#[test_case("", "[0 1 2 3]", Some(Shape::Switch), 192.0; "switch: the first device gets 3 · S")]
#[test_case("", "[[0 1] [2 3]]", Some(Shape::Switch), 192.0; "any other list too")]
#[test_case("  line", "[0 1 2 3]", Some(Shape::Line), 192.0; "line: all of it over the link at its end")]
#[test_case("  ring", "[0 1 2 3]", Some(Shape::Ring), 128.0; "ring: 2 · S from one side and S from the other")]
#[test_case("  full", "[0 1 2 3]", Some(Shape::Full), 64.0; "full: S over each link")]
fn the_shape_of_a_level(word: &str, order: &str, shape: Option<Shape>, bytes: f64) {
    let t = system(
        &["level core device", &format!("level board = core × 4  wire bw=100{word}")],
        &[
            "core:ld1: load x ← ext → x : {tok:4, h:8/core} f32",
            "core:ld2: load W ← ext → W : {h:8/core, o:4} f32",
            "core:m1: matmul x[tok, h/core], W[h/core, o] contract=h → y.p : {tok:4, o:4} f32 +core  after(core:ld1, core:ld2)",
            &format!("wire:ar1: all_reduce y.p group=core op=sum order={order} → y : {{tok:4, o:4}} f32 ^  after(core:m1)"),
            "return y",
        ],
    );
    let f = comm(&t, "wire:ar1");
    assert_eq!((f.bytes_in, f.shape), (64, shape));
    near(Ring.communication_time(&f), bytes / 100e9);
}

/// Where a list costs what `any` does: S = 2 · 2 cells × 8 bytes = 32 bytes over one direction of 1 GB/s.
#[test_case(2, "all_reduce", "[0 1]" => 32.0; "two devices")]
#[test_case(2, "all_reduce", "any" => 32.0; "two devices without a promise")]
#[test_case(4, "switch_reduce", "[0 1 2 3]" => 32.0; "a switch adds")]
#[test_case(4, "switch_reduce", "any" => 32.0; "a switch adds without a promise")]
#[test_case(4, "all_reduce", "[0 1 2 3]" => 96.0; "the first of four devices adds")]
#[test_case(4, "all_reduce", "any" => 48.0; "four devices without a promise")]
fn the_order_of_a_sum(chips: usize, op: &str, order: &str) -> f64 {
    let t = system(
        &["level chip device", &format!("level node = chip × {chips}  nvswitch bw=1")],
        &[
            "chip:ld1: load x ← ext → x : {tok:2, h:8/chip} f64",
            "chip:ld2: load W ← ext → W : {h:8/chip, o:2} f64",
            "chip:m1: matmul x[tok, h/chip], W[h/chip, o] contract=h → y.p : {tok:2, o:2} f64 +chip  after(chip:ld1, chip:ld2)",
            &format!("SW:ar1: {op} y.p group=chip op=sum order={order} → y : {{tok:2, o:2}} f64 ^  after(chip:m1)").replace("SW", if op == "switch_reduce" { "sw.node" } else { "nvswitch" }),
            "return y",
        ],
    );
    let f = try_facts(&t).unwrap().pop().unwrap();
    assert!(json::facts(&[("a".to_string(), vec![f.clone()])]).contains(&format!("\"order\": \"{order}\"")));
    let Work::Comm(c) = f.work else { panic!("{f:?}") };
    let basic = Basic::parse("muls_per_s 1\nmemory_bytes_per_s 1\nlatency.nvswitch 0").unwrap();
    (basic.communication_time(&c).unwrap() * 1e9).round()
}

/// A part of a level, or a stage, has no shape.
#[test]
fn no_shape_for_a_part() {
    let t = system(
        &BIG[..2],
        &[
            "split chip = chip.a:4 × chip.b:2",
            "chip:ld1: load x ← ext → x : {tok:4, kv:8/chip.a} f64 ^chip.b",
            "chip:ld2: load W ← ext → W : {kv:8/chip.a, hidden:4} f64 ^chip.b",
            "chip:m1: matmul x[tok, kv/chip.a], W[kv/chip.a, hidden] contract=kv → y.p : {tok:4, hidden:4} f64 +chip.a ^chip.b  after(chip:ld1, chip:ld2)",
            "nvswitch:ar1: all_reduce y.p group=chip.a op=sum order=[0 1 2 3] → y : {tok:4, hidden:4} f64 ^  after(chip:m1)",
            "return y",
        ],
    );
    assert_eq!(comm(&t, "nvswitch:ar1").shape, None);
    assert_eq!(comm(G3, "nvlink:ar1").shape, None);
}

/// Every value counts with its own element type, also two that one line reads or makes.
#[test]
fn bytes_of_each_element_type() {
    let t = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nop top_k x{*, over} → {*, k}, {*, k} i32 whole over, k ≤ over\n\nprogram
  chip:ld1: load ids ← ext → ids : {tok:4} i64 ^
  chip:ld2: load E ← ext → E : {vocab:6, h:8} bf16 ^
  chip:e1: lookup E[vocab, h], ids[tok] axis=vocab → x : {tok:4, h:8} bf16 ^  after(chip:ld1, chip:ld2)
  chip:e2: convert x[tok, h] → w : {tok:4, h:8} f32 ^  after(chip:e1)
  chip:e3: top_k w[tok, h] over=h k=best:2 → v : {tok:4, best:2} f32 ^, i : {tok:4, best:2} i32 ^  after(chip:e2)
  return v
";
    let of = |at: &str| (compute(t, at).bytes_read, compute(t, at).bytes_written);
    assert_eq!(of("chip:ld1"), (0, 4 * 8));
    assert_eq!(of("chip:e2"), (32 * 2, 32 * 4));
    assert_eq!(of("chip:e3"), (32 * 4, 8 * 4 + 8 * 4));
    assert_eq!(of("chip:e1"), (32 * 2 + 4 * 8, 32 * 2));
}

/// 16 cells of 4 bits share a scale of one byte. Another crate can add such a type, and its bytes are counted without a change here.
#[test]
fn bytes_of_a_type_with_scales() {
    struct Grouped;
    impl DType for Grouped {
        fn name(&self) -> &str {
            "grouped4"
        }
        fn bytes(&self, cells: u64) -> u64 {
            cells / 16 * 9
        }
        fn block_size(&self) -> usize {
            16
        }
        fn supports_addition(&self) -> bool {
            false
        }
        fn precision(&self) -> Precision {
            Precision::Digits(2)
        }
    }
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Grouped).unwrap();
    let t = system(
        &BIG[..2],
        &[
            "chip:ld1: load x ← ext → x : {tok:4, h:128/chip} grouped4(h)",
            "nvswitch:ag1: all_gather x group=chip axis=h order=[0 1 2 3 4 5 6 7] → y : {tok:4, h:128} grouped4(h) ^  after(chip:ld1)",
            "return y",
        ],
    );
    let all = facts(&System::parse_with("t", &t, &known).unwrap()).unwrap();
    let Work::Comm(ag) = &all[1].work else { panic!("{all:?}") };
    // 4 · 16 cells are 4 groups, and 4 · 128 are 32
    assert_eq!((ag.bytes_in, ag.bytes_out), (4 * 9, 32 * 9));
}

/// Taking an axis apart and putting axes together only moves cells within the memory of a device.
#[test]
fn unflatten_and_flatten_compute_nothing() {
    let text = "topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:8/chip} f64\n  chip:e1: unflatten x[h/chip] h→a:4,b:2 → y : {a:4/chip, b:2} f64  after(chip:ld1)\n  chip:e2: flatten y[a/chip, b] a,b→k → z : {k:8/chip} f64  after(chip:e1)\n  return z\n";
    let found = moonlet_cost::facts(&moonlet::System::parse("t", text).unwrap()).unwrap();
    for (f, kind) in found[1..].iter().zip(["unflatten", "flatten"]) {
        let moonlet_cost::Work::Compute(c) = &f.work else { panic!("{f:?}") };
        assert_eq!((c.kind, c.muls, c.bytes_read, c.bytes_written), (kind, Some(0), 16, 16));
    }
}

/// (Bytes read, bytes written) of a line that reads `x`, 96 cells on each of two chips, and maybe 3 ids.
#[test_case("cut x[t, h] t→u:2 from=1", "{u:2, h:8} f64 ^" => (16 * 8, 16 * 8); "cut: its own cells, not all")]
#[test_case("select x[t, h] axis=t index=3", "{h:8} f64 ^" => (8 * 8, 8 * 8); "select: one entry")]
#[test_case("pad x axis=t 12→14", "{t:12▹14, h:8} f64 ^" => (96 * 8, 112 * 8); "pad: no more than there is")]
#[test_case("lookup x[t, h], i[n] axis=t", "{n:3, h:8} f64 ^" => (24 * 8 + 3 * 4, 24 * 8); "lookup: the rows of the ids")]
#[test_case("lookup x[t/chip, h], i[n] axis=t", "{n:3, h:8} f64 +chip" => (24 * 8 + 3 * 4, 24 * 8); "lookup: a device can have all of them")]
#[test_case("update x[t, h], i[n], v[n, h] axis=t", "{t:12, h:8} f64 ^" => (96 * 8 + 3 * 4 + 24 * 8, 96 * 8); "update: the whole table")]
#[test_case("rotate_half x[t, h] axis=h", "{t:12, h:8} f64 ^" => (96 * 8, 96 * 8); "all of it")]
#[test_case("amax x[t, h] over=t", "{h:8} f64 ^" => (96 * 8, 8 * 8); "all of it for a small result")]
fn a_part_is_read(op: &str, ty: &str) -> (u64, u64) {
    let made = format!("chip:e1: {op} → y : {ty}  after(chip:ld1, chip:ld2, chip:ld3)");
    let t = system(&["level chip device", "level node = chip × 2  nvswitch bw=900"], &[
        "chip:ld1: load x ← ext → x : {t:12, h:8} f64 ^",
        "chip:ld2: load i ← ext → i : {n:3} i32 ^",
        "chip:ld3: load v ← ext → v : {n:3, h:8} f64 ^",
        &made,
        "return v",
    ]);
    let c = compute(&t, "chip:e1");
    (c.bytes_read, c.bytes_written)
}

/// Memory is reserved for the upper bound, padded: ..10▹×4 is 12 cells, so 3 on each chip.
#[test]
fn an_upper_bound_counts_as_the_size() {
    let topology = ["level chip device", "level node = chip × 4  nvswitch bw=900"];
    let bound = system(&topology, &[
        "chip:ld1: load x ← ext → x : {t:..10, h:4} f64 ^",
        "chip:pd1: pad x axis=t ..10→×4 → x.pd : {t:..10▹×4/chip, h:4} f64  after(chip:ld1)",
        "chip:e1: silu x.pd[t/chip, h] → y : {t:..10▹×4/chip, h:4} f64  after(chip:pd1)",
        "return y",
    ]);
    let want = ComputeFacts { kind: "silu", bytes_read: 3 * 4 * 8, bytes_written: 3 * 4 * 8, muls: None, steps: 0, bytes_permuted: 0, ..Default::default() };
    assert_eq!(compute(&bound, "chip:e1"), want);
    let number = bound.replace("..10→×4", "10→12").replace("..10▹×4", "10▹12").replace("..10", "10");
    assert_eq!(try_facts(&bound).unwrap().iter().map(|f| f.work.clone()).collect::<Vec<_>>(), try_facts(&number).unwrap().into_iter().map(|f| f.work).collect::<Vec<_>>());
}
