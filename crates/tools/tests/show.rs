//! `moonlet show`. One device of a small model is in the README, and all devices are in `docs/plan/devices.md`; see `docs.rs`.

mod common;

use common::{folder, moonlet, s, split};
use moonlet_runtime::{npy, Format, Tensor};
use moonlet_split::DeviceList;
use serde_json::Value;
use std::path::{Path, PathBuf};
use test_case::test_case;

const CHIPS: &str = "topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n";

/// A CPU pads a value of which only an upper bound of the size is known, and gives every chip its piece.
const MOVED: &str = "  element cpu[0] device
  edge cpu[0] — chip[c]  pcie bw=64

program prep on cpu[0]
  cpu:ld1: load raw ← ext → raw : {tok:..10, h:4} f64 ^
  cpu:e1: silu raw[tok, h] → s : {tok:..10, h:4} f64 ^  after(cpu:ld1)
  cpu:pd1: pad s axis=tok ..10→×4 → x : {tok:..10▹×4, h:4} f64 ^  after(cpu:e1)

program train on chip[0..3]
  pcie:mv1: move x from=prep → x : {tok:..10▹×4/chip, h:4} f64  after(prep/cpu:pd1)
  chip:e1: silu x[tok/chip, h] → y.s : {tok:..10▹×4/chip, h:4} f64  after(pcie:mv1)
  nvswitch:ag1: all_gather y.s group=chip axis=tok order=[0 1 2 3] → y : {tok:..10▹×4, h:4} f64 ^  after(chip:e1)
  return y
";

/// Every chip has all of `x`, and reads its piece of it.
const PIECES: &str = "
program
  chip:ld1: load x ← ext → x : {h:64} f32 ^
  chip:e1: silu x[h/chip] → y.s : {h:64/chip} f32  after(chip:ld1)
  nvswitch:ag1: all_gather y.s group=chip axis=h order=[0 1 2 3] → y : {h:64} f32 ^  after(chip:e1)
  return y
";

/// Every chip does its part of each round, and `s0` is read again after the loop, so it stays when `s` is another value.
const ROUNDS: &str = "
program
  chip:ld1: load x ← ext → x : {a:8, h:4} f64 ^
  chip:ld2: load s0 ← ext → s0 : {h:4} f64 ^
  chip:lp1: loop i:4 carry s=s0 → s4 : {h:4} f64 ^, y : {a:8, h:4} f64 ^  after(chip:ld1, chip:ld2)
    chip:ld3: load w@i ← ext → w@i : {h:4} f64 ^
    chip:e1: mul x[a/i, h/chip], s[h/chip] → p : {a:8/i, h:4/chip} f64
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → y.i : {a:8/i, h:4} f64 ^  after(chip:e1)
    chip:e2: mul s[h], w@i[h] → s.n : {h:4} f64 ^  after(chip:ld3)
    yield s.n, y.i
  chip:e3: mul y[a, h], s0[h] → z : {a:8, h:4} f64 ^  after(chip:lp1)
  return z
";

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../moonlet/tests/corpus")
}

/// The rounds of a loop overlap: one begins while the sum of the one before is on its way.
const OVERLAPPED: &str = "
program
  chip:ld1: load x ← ext → x : {a:8, h:4} f64 ^
  chip:lp1: loop i:4 ahead=1 → y : {a:8, h:4} f64 ^  after(chip:ld1)
    chip:e1: silu x[a/i, h/chip] → p : {a:8/i, h:4/chip} f64
    nvswitch:ag1: all_gather p group=chip axis=h order=[0 1 2 3] → q : {a:8/i, h:4} f64 ^  after(chip:e1)
    chip:e2: silu q[a/i, h] → y.i : {a:8/i, h:4} f64 ^  after(nvswitch:ag1)
    yield y.i
  return y
";

/// What `moonlet show` prints. For all devices, the first line has the name of the file.
fn shown(name: &str, text: &str, options: &[&str]) -> String {
    let file = folder(&format!("show-{name}")).join("x.system.moonlet");
    std::fs::write(&file, text).unwrap();
    let (code, out, err) = moonlet(&[&["show", s(&file)], options].concat());
    assert_eq!((code, err.as_str()), (0, ""));
    out
}

#[test_case("sender", &format!("{CHIPS}{MOVED}"), "4", "\
device 4  prep cpu:0      4 steps, on no other device
step        from  makes  shape here(whole)      bytes  held
ld1   load        raw    tok:..10 h:4             320   320
e1    silu  ld1   s      tok:..10 h:4             320   640
pd1   pad   e1    x      tok:..12(..10▹×4) h:4    384   704
mv1   move  pd1   x      tok:..12(..10▹×4) h:4    384   384
      └ to 0-3, over pcie
most held: 704, at pd1: x 384, s 320
Sizes with .. are known when the program starts. All bytes are the most that
there can be.
"; "a device that only sends, and an upper bound")]
#[test_case("receiver", &format!("{CHIPS}{MOVED}"), "1", "\
device 1  train chip:1      3 steps, the same on devices 0-3
its cells: tok piece 1 of 4
step              from  makes  shape here(whole)      bytes  held
mv1   move              x      tok:..3(..10▹×4) h:4      96    96
      └ from 4, over pcie
e1    silu        mv1   y.s    tok:..3(..10▹×4) h:4      96   192
ag1   all_gather  e1    y      tok:..12(..10▹×4) h:4    384   480
      └ with 0 2 3, over nvswitch, gives 96 and holds 384
returns y
most held: 480, at ag1: y 384, y.s 96
Sizes with .. are known when the program starts. All bytes are the most that
there can be.
"; "a piece of what another program sends")]
#[test_case("pieces", &format!("{CHIPS}{PIECES}"), "1", "\
device 1  chip:1      3 steps, the same on devices 0-3
its cells: h 16..31 of 64
step              from  makes  shape here(whole)  bytes  held
ld1   load              x      h:64                 256   256
e1    silu        ld1   y.s    h:16(64)              64   384
      └ reads only h:16(64) of x
ag1   all_gather  e1    y      h:64                 256   320
      └ with 0 2 3, over nvswitch, gives 64 and holds 256
returns y
most held: 384, at e1: x 256, the part read of x 64, y.s 64
"; "a line that reads only a piece")]
#[test_case("rounds", include_str!("../../moonlet/tests/corpus/loops/layers.system.moonlet"), "0", "\
device 0  node:0 chip:0      17 steps, the same on devices 0 1
its cells: ffn 0..2 of 6
step               from          makes  shape here(whole)  bytes  held
ld1    load                      x      tok:8 hidden:4       256   256
ld2    load                      c      hidden:4              32   288
-- l = 0..1: these 7 steps 2 times ---------------------------------------------
ld1@l  load                      W@l    hidden:4 ffn:3(6)     96   384
ld2@l  load                      V@l    ffn:3(6) hidden:4     96   480
e1@l   mul         e2@l-1 ld2    n@l    tok:8 hidden:4       256   736
       └ reads x the first time, then r@l-1
m1@l   matmul      e1@l ld1@l    u@l    tok:8 ffn:3(6)       192   928
m2@l   matmul      m1@l ld2@l    d@l.p  tok:8 hidden:4       256   832
ar1@l  all_reduce  m2@l          d@l    tok:8 hidden:4       256   800
       └ with 1, over nvswitch
e2@l   add         e2@l-1 ar1@l  r@l    tok:8 hidden:4       256   800
       └ reads x the first time, then r@l-1
--------------------------------------------------------------------------------
sd1@1  send        e2@1          r@1    tok:8 hidden:4       256   288
       └ to 2, over ib
most held: 928, at m1@0: x 256, n@0 256, u@0 192, W@0 96, V@0 96, and 1 more
"; "layers")]
#[test_case("loop", &format!("{CHIPS}{ROUNDS}"), "2", "\
device 2  chip:2      19 steps, the same on devices 0-3
its cells: h 2..2 of 4
step               from     makes  shape here(whole)  bytes  held
ld1    load                 x      a:8 h:4              256   256
ld2    load                 s0     h:4                   32   288
lp1    loop        ld2 ld1  s4     h:4                   32
                            y      a:8 h:4              256
       └ s is s0 in the first round, then the s.n of the round before
       └ s4 is the s.n of the last round
       └ y is the y.i of all rounds, one after the other along a
       └ most held: 672 in round 0, 704 in rounds 1-3
-- i = 0..3: these 4 steps 4 times, with the bytes of round 0 ------------------
  ld3  load                 w@i    h:4                   32   576
  e1   mul         ld1 lp1  p      a:2(8) h:1(4)         16   616
       └ reads only a:2(8) h:1(4) of x, another piece in every round of i
       └ reads only h:1(4) of s
  ag1  all_gather  e1       y.i    a:2(8) h:4            64   656
       └ with 0 1 3, over nvswitch, gives 16 and holds 64
  e2   mul         lp1 ld3  s.n    h:4                   32   672
--------------------------------------------------------------------------------
e3     mul         lp1 ld2  z      a:8 h:4              256   544
returns z
most held: 704, at e2 in round 1 of i: x 256, y 256, y.i 64, s.n 2×32, s0 32,
    and 1 more
"; "a loop over pieces")]
#[test_case("loops", include_str!("../../moonlet/tests/corpus/pieces/nested.system.moonlet"), "1", "\
device 1  core:1      48 steps, the same on devices 0-3
its cells: tok 64..127 of 256
step              from        makes     shape here(whole)    bytes     held
ld1    load                   x         tok:64(256) h:512  128 KiB  128 KiB
ld2    load                   W         h:512 o:512       1024 KiB 1152 KiB
ld3    load                   c         o:512                2 KiB 1154 KiB
lp1    loop       ld1 ld2 ld3 product   tok:64(256) o:512  128 KiB
       └ product is the twice.i of all rounds, one after the other along tok
-- i = 0..3: these 11 steps 4 times, the same bytes each time ------------------
  lp2  loop       ld1 ld2     product.i tok:16(256) o:512   32 KiB
       └ product.i is the sum of the product.j of all rounds
-- j = 0..7: this step 8 times, the same bytes each time -----------------------
    m1 matmul     ld1 ld2     product.j tok:16(256) o:512   32 KiB 1478 KiB
       └ reads only tok:16(256) h:64(512) of x, another piece in every round of
         i and j
       └ reads only h:64(512) of W, another piece in every round of j
-- i = 0..3, continued ---------------------------------------------------------
  e1   mul        lp2 ld3     scaled.i  tok:16(256) o:512   32 KiB 1346 KiB
  lp3  loop       e1          twice.i   tok:16(256) o:512   32 KiB
       └ a is scaled.i in the first round, then the b of the round before
       └ twice.i is the b of the last round
-- j = 0..1: this step 2 times, the same bytes each time -----------------------
    e2 silu       lp3         b         tok:16(256) o:512   32 KiB 1346 KiB
--------------------------------------------------------------------------------
ag1    all_gather lp1         y         tok:256 o:512      512 KiB  640 KiB
       └ with 0 2 3, over noc, gives 128 KiB and holds 512 KiB
returns y
most held: 1478 KiB, at m1 in round 0 of i and 0 of j: W 1 MiB, x 128 KiB,
    product 128 KiB, the part read of W 128 KiB, product.i 32 KiB, and 3 more
"; "loops in a loop")]
#[test_case("overlap", &format!("{CHIPS}{OVERLAPPED}"), "2", "\
device 2  chip:2      13 steps, the same on devices 0-3
its cells: h 2..2 of 4
step               from  makes  shape here(whole)  bytes  held
ld1    load              x      a:8 h:4              256   256
lp1    loop        ld1   y      a:8 h:4              256
       └ y is the y.i of all rounds, one after the other along a
       └ up to 2 rounds at once: a round can begin before the ones before it are
         over
       └ most held: 720 in rounds 0-2, 704 in round 3
-- i = 0..3: these 3 steps 4 times, with the most bytes of all rounds ----------
  e1   silu        ld1   p      a:2(8) h:1(4)         16   624
       └ reads only a:2(8) h:1(4) of x, another piece in every round of i
  ag1  all_gather  e1    q      a:2(8) h:4            64   672
       └ with 0 1 3, over nvswitch, gives 16 and holds 64
  e2   silu        ag1   y.i    a:2(8) h:4            64   720
--------------------------------------------------------------------------------
returns y
most held: 720, at e2 in round 0 of i: x 256, y 256, q 2×64, y.i 64, p 16
"; "rounds that overlap")]
fn one_device(name: &str, text: &str, device: &str, want: &str) {
    assert_eq!(shown(name, text, &["--device", device]), want);
}

#[test_case("moved", &format!("{CHIPS}{MOVED}"), "80", ": 5 devices, 2 different programs

         devices 0-3 (train)                 device 4 (prep cpu:0)
load     ·                                   1 value, 320
compute  ·                                   2: silu, pad
mv1      move x                              move x
         tok:..3(..10▹×4) h:4, 96            tok:..12(..10▹×4) h:4, 384
         4→0-3                               4→0-3
compute  1: silu                             ·
ag1      all_gather y                        ·
         tok:..12(..10▹×4) h:4, gives 96,
           holds 384
         among 0-3
return   y                                   ·

in all   pcie ×1, gives 0, makes 96          pcie ×1, gives 384, makes 0
         nvswitch ×1, gives 96, makes 384
held     480, at ag1                         704, at pd1
"; "two programs side by side")]
#[test_case("narrow", &format!("{CHIPS}{MOVED}"), "60", ": 5 devices, 2 different programs

         devices 0-3 (train)
mv1      move x  tok:..3(..10▹×4) h:4, 96  4→0-3
compute  1: silu
ag1      all_gather y
         tok:..12(..10▹×4) h:4, gives 96, holds 384
         among 0-3
return   y

in all   pcie ×1, gives 0, makes 96
         nvswitch ×1, gives 96, makes 384
held     480, at ag1

         device 4 (prep cpu:0)
load     1 value, 320
compute  2: silu, pad
mv1      move x  tok:..12(..10▹×4) h:4, 384  4→0-3

in all   pcie ×1, gives 384, makes 0
held     704, at pd1
"; "one below the other")]
#[test_case("loop", &format!("{CHIPS}{ROUNDS}"), "80", ": 4 devices, all do the same

           devices 0-3
load       2 values, 288
i = 0..3   4 times, for s4, y:
  load     1 value, 32
  compute  1: mul
  ag1      all_gather y.i  a:2(8) h:4, gives 16, holds 64  among 0-3
  compute  1: mul
compute    1: mul
return     z

in all     nvswitch ×4, gives 64, makes 256
held       704, at e2 in round 1 of i
"; "a loop over pieces")]
#[test_case("loops", include_str!("../../moonlet/tests/corpus/memory/two-memories.system.moonlet"), "80", ": 4 devices, all do the same

             devices 0-3
load         2 values, 20096
compute      2: copy ×2
i = 0..3     4 times, for product.p:
  compute    1: pad
  j = 0..7   8 times, for product.l2:
    compute  3: copy ×2, matmul
  compute    1: copy
ar1          all_reduce product.w  tok:256(250▹256) o:64, 64 KiB  among 0-3
compute      1: trim
return       product

in all       noc ×1, gives 64 KiB, makes 64 KiB
dram         512 KiB of 16 GiB, at ar1, for 4 devices
l2           88 KiB of 512 KiB, at cp4 in round 0 of i and 0 of j, for 4 devices
l1           6656 of 16 KiB, at m1 in round 0 of i and 0 of j
"; "loops in a loop")]
#[test_case("overlap", &format!("{CHIPS}{OVERLAPPED}"), "80", ": 4 devices, all do the same

           devices 0-3
load       1 value, 256
i = 0..3   4 times, up to 2 rounds at once, for y:
  compute  1: silu
  ag1      all_gather q  a:2(8) h:4, gives 16, holds 64  among 0-3
  compute  1: silu
return     y

in all     nvswitch ×4, gives 64, makes 256
held       720, at e2 in round 0 of i
"; "rounds that overlap")]
fn all_devices(name: &str, text: &str, width: &str, want: &str) {
    let out = shown(&format!("all-{name}"), text, &["--width", width]);
    assert_eq!(out.split_once(".system.moonlet").unwrap().1, want);
}

/// Everything that can be split can be shown, and is not wider than it has to be.
#[test]
fn whatever_can_be_split() {
    let mut files: Vec<PathBuf> = ["valid", "loops/layers.system.moonlet", "memory", "pieces", "sections"].iter().flat_map(|d| {
        let p = corpus().join(d);
        if p.is_dir() { std::fs::read_dir(p).unwrap().map(|e| e.unwrap().path()).collect() } else { vec![p] }
    }).collect();
    files.sort();
    assert!(files.len() > 20, "{files:?}");
    for f in &files {
        let parts = moonlet_split::split(&std::fs::read_to_string(f).unwrap()).unwrap();
        let mut seen = vec![];
        let first = DeviceList::parse("devices.txt", &parts["devices.txt"]).unwrap().devices.into_iter().filter(|d| {
            let new = !seen.contains(&d.program);
            seen.push(d.program.clone());
            new
        });
        let devices: Vec<String> = first.map(|d| d.device.to_string()).collect();
        for options in [vec![]].into_iter().chain(devices.iter().map(|d| vec!["--device", d.as_str()])) {
            let (code, out, err) = moonlet(&[&["show", s(f)], &options[..]].concat());
            assert_eq!((code, err.as_str()), (0, ""), "{}", f.display());
            // the first line for all devices has the name of the file
            let wide = out.lines().skip(1).find(|l| l.chars().count() > 80);
            assert_eq!(wide, None, "{} {options:?}", f.display());
        }
    }
}

#[test]
fn a_folder_of_programs() {
    let dir = folder("show-folder");
    let text = format!("{CHIPS}{PIECES}");
    let parts = split(&dir, &text);
    assert_eq!(moonlet(&["show", s(&parts), "--device", "2"]).1, shown("folder-file", &text, &["--device", "2"]));
    // someone changed a program into another one that could be right
    let program = parts.join("p0.prog");
    let changed = std::fs::read_to_string(&program).unwrap().replace("silu", "copy");
    std::fs::write(&program, changed).unwrap();
    let (code, out, err) = moonlet(&["show", s(&parts)]);
    assert!(code == 1 && out.is_empty() && err.contains("p0.prog"), "{code}: {err}");
}

#[test_case("4", 1, "there is no such device; there are 4"; "a device that is not there")]
#[test_case("one", 2, "`--device` needs the number of a device: one"; "not a number")]
fn no_such_device(device: &str, code: i32, says: &str) {
    let file = folder(&format!("show-none-{device}")).join("x.system.moonlet");
    std::fs::write(&file, format!("{CHIPS}{PIECES}")).unwrap();
    let (found, out, err) = moonlet(&["show", s(&file), "--device", device]);
    assert!(found == code && out.is_empty() && err.contains(says), "{found}: {err}");
}

/// A program with a mistake is not shown as if it were right.
#[test]
fn a_program_with_a_mistake() {
    let (code, out, err) = moonlet(&["show", s(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/matmul-2-chips-broken.system.moonlet"))]);
    assert!(code == 1 && out.is_empty() && err.contains("OP2"), "{err}");
}

fn example(name: &str) -> String {
    s(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(name)).to_string()
}

/// The page itself is tested in `moonlet-view`. Here it gets what the command knows: the speeds, the times, and why a line is there.
#[test]
fn a_page() {
    let dir = folder("show-page");
    let (plan, page, speeds, times) = (dir.join("rack.system.moonlet"), dir.join("rack.html"), dir.join("my.constants"), dir.join("my.times"));
    let from = [&example("small-mlp"), "--topo", "rack", "--place", "rack"].map(String::from);
    let from: Vec<&str> = from.iter().map(String::as_str).collect();
    assert_eq!(moonlet(&[&["compile"], &from[..], &["-o", s(&plan)]].concat()).0, 0);
    std::fs::write(&speeds, r#"muls_per_s 1e14
memory_bytes_per_s 2e12
latency.bus 1e-6
latency.cable 1e-6
"#).unwrap();
    let run = moonlet(&["run", s(&plan), "--times", "--repeat", "1", "--random", "1", "--json"]);
    assert_eq!(run.0, 0, "{}", run.2);
    std::fs::write(&times, run.1).unwrap();
    let (code, out, err) = moonlet(&[&["show", s(&plan), "--html", s(&page), "--constants", s(&speeds), "--times", s(&times), "--from"], &from[..]].concat());
    assert_eq!((code, out), (0, format!("{}: open it in a browser\n", s(&page))), "{err}");
    let page = std::fs::read_to_string(page).unwrap();
    for part in ["begins at", "rack.place.moonlet:2:", "\"id\":\"estimate\"", &format!("\"speeds\":\"in {}\"", s(&speeds)), "middle_run_us"] {
        assert!(page.contains(part), "{part}");
    }
}

fn in_page(page: &str) -> Vec<Value> {
    serde_json::from_str(page.split_once("type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0).unwrap()
}

/// A folder is compiled once for each placement or topology, and nothing is left behind but the page.
#[test_case(&["--topo", "two-chips", "--place", "one-chip", "--place", "two-chips"], &["one-chip", "two-chips"]; "two placements")]
#[test_case(&["--topo", "one-chip", "--topo", "two-chips", "--place", "two-chips"], &["one-chip", "two-chips"]; "two topologies")]
#[test_case(&["--topo", "one-chip", "--topo", "two-chips", "--place", "one-chip", "--place", "two-chips"], &["one-chip-one-chip", "two-chips-two-chips"]; "both")]
#[test_case(&["--topo", "two-chips", "--place", "two-chips"], &["two-chips"]; "one")]
fn a_page_of_a_folder(options: &[&str], names: &[&str]) {
    let dir = folder(&format!("show-folder-{}", options.concat()));
    let (model, page) = (example("llama-mlp"), dir.join("page.html"));
    let (code, _, err) = moonlet(&[&["show", &model, "--html", s(&page)], options].concat());
    assert_eq!(code, 0, "{err}");
    let written = std::fs::read_to_string(&page).unwrap();
    let files: Vec<_> = in_page(&written).iter().map(|p| p["file"].as_str().unwrap().to_string()).collect();
    assert_eq!(files, names.iter().map(|n| format!("{model}/{n}")).collect::<Vec<_>>());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
}

/// Two plans on one page, each with its own placement.
#[test]
fn a_page_of_two_plans() {
    let dir = folder("show-two-plans");
    let (model, page) = (example("llama-mlp"), dir.join("page.html"));
    let plans = ["one-chip", "two-chips"].map(|place| {
        let plan = s(&dir.join(format!("{place}.system.moonlet"))).to_string();
        assert_eq!(moonlet(&["compile", &model, "--topo", "two-chips", "--place", place, "-o", &plan]).0, 0);
        plan
    });
    let two = ["show", &plans[0], &plans[1], "--html", s(&page)];
    let from = ["--from", &model, "--topo", "two-chips", "--place", "one-chip", "--place", "two-chips"];
    let (code, _, err) = moonlet(&[&two[..], &from[..]].concat());
    assert_eq!(code, 0, "{err}");
    let written = std::fs::read_to_string(&page).unwrap();
    let places: Vec<_> = in_page(&written).iter().map(|p| p["own"].to_string()).collect();
    assert_eq!(places, ["[]", "[\"chip: ffn\"]"]);
    for (more, says) in [(&["--times", &plans[0]][..], "--times is for a page with one plan"), (&from[..6], "2 plans need --place or --topo once for each of them")] {
        let (code, _, err) = moonlet(&[&two[..], more].concat());
        assert!(code == 2 && err.contains(says), "{err}");
    }
}

/// Every program with a name is a plan of the page, also from the folder of split, which has the same programs.
#[test]
fn a_page_of_named_programs() {
    let dir = folder("show-programs");
    let (plan, page) = (example("prep-2-chips.system.moonlet"), dir.join("page.html"));
    let parts = split(&dir, &std::fs::read_to_string(&plan).unwrap());
    for given in [&plan[..], s(&parts)] {
        let (code, _, err) = moonlet(&["show", given, "--html", s(&page)]);
        assert_eq!(code, 0, "{err}");
        let written = std::fs::read_to_string(&page).unwrap();
        let names: Vec<_> = in_page(&written).iter().map(|p| p["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(names, ["prep on cpu[0]", "train on chip[0..1]"]);
    }
}

#[test_case(&["llama-mlp", "--topo", "two-chips", "--place", "one-chip", "--place", "two-chips"], 2, "`--place` is there twice, which only goes with `--html`"; "two placements without a page")]
#[test_case(&["llama-mlp", "--html", "x.html", "--topo", "a", "--topo", "b", "--topo", "c", "--place", "a", "--place", "b"], 2, "--topo is there 3 times and --place 2 times"; "three and two")]
#[test_case(&["llama-mlp", "--html", "x.html", "--from", "a"], 2, "--from is for a plan"; "a folder from a folder")]
#[test_case(&["matmul-2-chips.system.moonlet", "llama-mlp", "--html", "x.html"], 2, "is a folder to compile"; "a plan and a folder")]
#[test_case(&["prep-2-chips.system.moonlet", "--html", "x.html", "--constants", "matmul-2-chips.system.moonlet"], 2, "it has named programs, and only their order can be shown"; "times of named programs")]
#[test_case(&["matmul-2-chips.system.moonlet", "two-products.system.moonlet", "--html", "x.html"], 1, "are not plans of the same model"; "two models")]
fn no_page_of_several(args: &[&str], code: i32, says: &str) {
    let args: Vec<String> = args.iter().map(|a| if a.contains("mlp") || a.ends_with(".moonlet") { example(a) } else { a.to_string() }).collect();
    let (found, _, err) = moonlet(&[&["show"], &args.iter().map(String::as_str).collect::<Vec<_>>()[..]].concat());
    assert!(found == code && err.contains(says), "{found}: {err}");
    // no plan is named twice
    assert!(says != "are not plans of the same model" || err.matches("matmul-2-chips").count() == 1, "{err}");
    assert!(!Path::new("x.html").exists());
}

#[test_case(&["--constants", "a"], 2, "`--constants` does not go with a whole plan"; "speeds without a page")]
#[test_case(&["--html", "x.html", "--device", "0"], 2, "`--device` does not go with a page"; "one device")]
#[test_case(&["nvswitch:ar1", "--html", "x.html"], 2, "`--html` does not go with one line"; "one line")]
#[test_case(&["--html", "x.html", "--place", "p"], 2, "`--place` needs `--from <folder>`"; "a placement without its folder")]
#[test_case(&["--html", "x.html", "--constants", "Cargo.toml"], 2, "Cargo.toml: constants file, line 1"; "a file without speeds")]
#[test_case(&["--html", "x.html", "--times", "Cargo.toml"], 1, "Cargo.toml has no times that a page can show\n  help: write them with `--json`: "; "a file without times")]
fn no_page(options: &[&str], code: i32, says: &str) {
    let (found, out, err) = moonlet(&[&["show", &example("matmul-2-chips.system.moonlet")], options].concat());
    assert!(found == code && out.is_empty() && err.contains(says), "{found}: {err}");
    assert!(!Path::new("x.html").exists());
}

/// A folder with these files: the recording of `examples/followed/twice`, and others that are empty.
fn run_and(name: &str, logs: bool, others: &[&str]) -> PathBuf {
    let dir = folder(name);
    for r in (0..2).filter(|_| logs) {
        std::fs::copy(Path::new(&example("followed/twice")).join(format!("rank{r}.rec")), dir.join(format!("rank{r}.rec"))).unwrap();
    }
    others.iter().for_each(|f| std::fs::write(dir.join(f), "").unwrap());
    dir
}

/// Other files that end in `.rec` are not of a rank.
#[test]
fn a_page_of_a_run() {
    let dir = run_and("show-run", true, &["train.rec"]);
    let page = dir.join("run.html");
    let (code, out, err) = moonlet(&["show", s(&dir), "--html", s(&page)]);
    assert!(code == 0 && out == format!("{}: open it in a browser\n", s(&page)), "{err}");
    assert!(!std::fs::read_to_string(&page).unwrap().contains(s(dir.parent().unwrap())));
    let data = in_page(&std::fs::read_to_string(&page).unwrap());
    let found = data[0]["run"]["found"].as_array().unwrap();
    assert!(found.len() == 1 && found[0]["text"].as_str().unwrap().starts_with("matmul.py:27: `all_reduce` adds 2 copies of the same cells"), "{found:?}");
}

/// The traces are next to the recording. A page without times would look as if there were no traces.
#[test_case(&[0, 1], "SILU", 0, ""; "with times")]
#[test_case(&[], "SILU", 0, ""; "without")]
#[test_case(&[1], "SILU", 1, "rank0.trace.json`. For times, every rank needs a trace; without times, remove those that are there"; "only of one rank")]
#[test_case(&[0, 1], "aten::relu", 1, "rank0.trace.json does not have the times of rank 0: line 4 of the recording is `aten::silu` at f.py:3, and there the trace has `aten::relu` of [2]"; "of another run")]
fn a_page_with_times(traces: &[usize], op: &str, code: i32, says: &str) {
    let dir = folder(&format!("show-run-times-{}-{code}", traces.len()));
    for r in 0..2 {
        std::fs::write(dir.join(format!("rank{r}.rec")), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2]&0
aten::silu(self=%0) -> %1:float32[2]&1 @ f.py:3
finished
"#)).unwrap();
    }
    for r in traces {
        let ran = serde_json::json!({"ph": "X", "cat": "cpu_op", "name": op.replace("SILU", "aten::silu"), "tid": 1, "ts": 5, "dur": 2, "args": {"Input Dims": [[2]], "Input type": ["float"]}});
        std::fs::write(dir.join(format!("rank{r}.trace.json")), serde_json::json!({"record_shapes": 1, "distributedInfo": {"rank": r, "world_size": 2}, "traceEvents": [ran]}).to_string()).unwrap();
    }
    let page = dir.join("run.html");
    let (found, out, err) = moonlet(&["show", s(&dir), "--html", s(&page)]);
    assert!(found == code && (out + &err).contains(says), "{found}: {err}");
    assert_eq!(page.exists(), code == 0);
    if code == 0 {
        let clocks = in_page(&std::fs::read_to_string(&page).unwrap())[0]["clocks"].as_array().unwrap().len();
        assert_eq!(clocks, if traces.is_empty() { 1 } else { 2 });
    }
}

/// The first number of `x` on rank 1, whose file says that it has the same cells as rank 0.
#[test_case(1.0, 0; "the same")]
#[test_case(2.0, 1; "another number")]
fn saved_cells_of_a_run(first: f64, found: usize) {
    let dir = folder(&format!("show-run-cells-{found}"));
    for (r, first) in [1.0, first].into_iter().enumerate() {
        std::fs::write(dir.join(format!("rank{r}.rec")), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float64[2]&0 at [0] of [2]
finished
"#)).unwrap();
        npy::write(&dir.join(format!("rank{r}.x.npy")), &Tensor::new(vec![2], vec![first, 3.0]), &Format::f64()).unwrap();
    }
    let page = dir.join("run.html");
    assert_eq!(moonlet(&["show", s(&dir), "--html", s(&page)]).0, 0);
    assert_eq!(in_page(&std::fs::read_to_string(&page).unwrap())[0]["run"]["found"].as_array().unwrap().len(), found);
}

#[test_case(true, &["a.logical.moonlet"], &["show"], &["--html", "x.html"], 2, "is a folder to compile, and has a recording too"; "a model too")]
#[test_case(true, &["system.moonlet"], &["show"], &["--html", "x.html"], 2, "is a folder of split, and has a recording too"; "a plan too")]
#[test_case(false, &["train.rec"], &["show"], &["--html", "x.html"], 2, "has no model, topology and placement to compile, and no rank0.rec of a recording"; "nothing of both")]
#[test_case(true, &[], &["show"], &[], 2, "is only shown as a page: --html <file>"; "no page")]
#[test_case(true, &[], &["show"], &["--html", "x.html", "--constants", "a"], 2, "`--constants` does not go with a run"; "speeds")]
#[test_case(true, &[], &["check"], &[], 2, "moonlet follow compares it with a plan"; "check")]
#[test_case(true, &[], &["same"], &["a.system.moonlet"], 2, "moonlet follow compares it with a plan"; "same")]
fn no_page_of_a_run(logs: bool, others: &[&str], command: &[&str], options: &[&str], code: i32, says: &str) {
    let dir = run_and(&format!("show-run-{}-{}-{logs}", command[0], others.concat() + &options.len().to_string()), logs, others);
    let mut args = [command, &[s(&dir)], options].concat();
    let plan = example("matmul-2-chips.system.moonlet");
    args.iter_mut().filter(|a| **a == "a.system.moonlet").for_each(|a| *a = &plan);
    let (found, _, err) = moonlet(&args);
    assert!(found == code && err.contains(says), "{found}: {err}");
    assert!(!Path::new("x.html").exists());
}

/// Rank 1 wrote nothing, or was not copied.
#[test]
fn a_run_without_one_of_its_logs() {
    let dir = run_and("show-run-half", true, &[]);
    std::fs::remove_file(dir.join("rank1.rec")).unwrap();
    let (code, _, err) = moonlet(&["show", s(&dir), "--html", s(&dir.join("run.html"))]);
    assert!(code == 1 && err.contains("one file for each of the ranks 0 … 1") && !dir.join("run.html").exists(), "{code}: {err}");
}
