//! `moonlet check` and `moonlet show` with every kind of file: a model, a topology, a placement, a system, and a folder of `split`.

mod common;

use common::{compiles, folder, moonlet, output, s, this_test, three, tool};
use std::path::PathBuf;
use test_case::test_case;

const MODEL: &str = r#"# a product
dim tok:8, h:4, o:6

f(x : {tok, h}, w : {h, o}):
  return x *[h] w
"#;
const TOPOLOGY: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
const PLACEMENT: &str = "place f on G:\n  chip: tok\n";

/// A folder with a model, a topology, a placement, the system made of them, and its programs in `parts`.
fn files(name: &str) -> PathBuf {
    let dir = folder(name);
    let put = |file: &str, text: &str| std::fs::write(dir.join(file), text).unwrap();
    put("f.logical.moonlet", MODEL);
    put("two.topo.moonlet", TOPOLOGY);
    put("f.place.moonlet", PLACEMENT);
    assert_eq!(compiles(&dir.join("f.place.moonlet"), &["-o", s(&dir.join("f.system.moonlet"))]).0, 0);
    good(&["split", s(&dir.join("f.system.moonlet")), "-o", s(&dir.join("parts"))]);
    dir
}

fn good(args: &[&str]) -> String {
    let (code, out, err) = moonlet(args);
    assert!(code == 0 && err.is_empty(), "{args:?}: {err}");
    out
}

#[test]
fn all_kinds_are_checked_at_once() {
    let dir = files("kinds-check");
    let at = |f: &str| s(&dir.join(f)).to_string();
    let all = ["f.logical.moonlet", "two.topo.moonlet", "f.place.moonlet", "f.system.moonlet", "parts"].map(at);
    let args: Vec<&str> = ["check"].into_iter().chain(all.iter().map(|a| a.as_str())).collect();
    let said = good(&args).replace(&format!("{}/", s(&dir)), "");
    let lines: Vec<_> = said.lines().collect();
    assert_eq!(lines[..3], ["f.logical.moonlet: 0 mistakes, 0 warnings", "two.topo.moonlet: 3 elements, 2 links, 0 violations", "f.place.moonlet: 0 mistakes, 0 warnings"]);
    assert_eq!((lines[4], lines[5].replace("parts/system.moonlet", "f.system.moonlet")), ("parts: 0 mistakes, 0 warnings", lines[3].to_string()));
    assert_eq!(lines[6..], ["5 files: 0 violations, 0 notes, 0 mistakes, 0 warnings"]);
    // with `--json` this text is on standard error
    let (code, out, err) = moonlet(&[&args[..], &["--json"]].concat());
    assert!(code == 0 && err.replace(&format!("{}/", s(&dir)), "") == said, "{err}");
    assert!(out.starts_with("{\"files\": 5, ") && out.ends_with(", \"mistakes\": 0, \"warnings\": 0}\n") && out.lines().count() == 1, "{out}");
    // a system alone has nothing about the others, and its own line says it all
    let (_, out, err) = moonlet(&["check", &all[3], "--json"]);
    assert!(out.ends_with("\"notes\": {\"n\": 0, \"rules\": {}}}\n") && err.lines().count() == 1, "{out}{err}");
}

/// The file that is checked has the mistake, or needs the one that has it.
#[test_case("f.logical.moonlet", "*[h]", "*[z]", "f.logical.moonlet", "there is no axis `z`", "\"mistakes\": 1"; "a model")]
#[test_case("f.logical.moonlet", "*[h]", "*[z]", "f.place.moonlet", "there is no axis `z`", "\"mistakes\": 1"; "the model of a placement")]
#[test_case("two.topo.moonlet", "× 2", "* 2", "two.topo.moonlet", "violation F1", "\"parse_errors\": 1"; "a topology")]
#[test_case("two.topo.moonlet", "× 2", "* 2", "f.place.moonlet", "two.topo.moonlet:2", "\"mistakes\": 0"; "the topology of a placement")]
#[test_case("f.place.moonlet", "chip: tok", "chip: tik", "f.place.moonlet", "there is no axis `tik` in `f`", "\"mistakes\": 1"; "a placement")]
#[test_case("f.place.moonlet", "place f", "use f.logical.moonlet\nplace f", "f.place.moonlet", "f.place.moonlet:1:1: a placement does not name its files any more\n  | use f.logical.moonlet\n  | ^\n  help: delete this line", "\"mistakes\": 1"; "a placement that names its model")]
#[test_case("parts/p0.prog", "{h:4, o:6}", "{h:4, o:7}", "parts", "p0.prog", "\"mistakes\": 1"; "a program of a folder")]
fn a_mistake_in_one_of_them(file: &str, old: &str, new: &str, asked: &str, says: &str, counted: &str) {
    let dir = files(&format!("kinds-{}-{}", file.replace('/', "-"), new.len() + asked.len()));
    let text = std::fs::read_to_string(dir.join(file)).unwrap();
    assert!(text.contains(old), "{text}");
    std::fs::write(dir.join(file), text.replace(old, new)).unwrap();
    let asked = dir.join(asked);
    let given = if s(&asked).ends_with(".place.moonlet") { three(&asked).to_vec() } else { vec![s(&asked).to_string()] };
    // the mistake does not stop the check of the next file
    let (code, out, err) = output(tool(&["check"]).args(&given).arg(dir.join("f.system.moonlet")).arg("--json"));
    assert!(code == 1 && err.contains(says) && out.contains(counted) && err.contains("f.system.moonlet: "), "{out}{err}");
    let (code, out, err) = output(tool(&["show"]).args(&given));
    assert!(code == 1 && out.is_empty() && err.contains(says.trim_start_matches("violation F1")), "{code} {out}{err}");
}

/// Nothing says which model the placement is for, but its own lines are checked all the same.
#[test_case("place f", "check needs a model and a topology too"; "nothing is wrong with it")]
#[test_case("use f.logical.moonlet\nplace f", "delete this line"; "a line that has to go")]
fn a_placement_alone(begins: &str, says: &str) {
    let dir = folder(&this_test());
    let place = dir.join("f.place.moonlet");
    std::fs::write(&place, format!("{begins} on G:\n  chip: tok\n")).unwrap();
    let (code, out, _) = moonlet(&["check", s(&place)]);
    assert!(code == 1 && out.contains(says) && out.contains(": 1 mistake, ") && out.contains("needs") != out.contains("delete"), "{out}");
}

#[test]
fn the_canonical_text() {
    let dir = files("kinds-text");
    let text = |f: &str| good(&["show", "--text", s(&dir.join(f))]);
    assert_eq!((text("f.logical.moonlet"), text("two.topo.moonlet"), text("f.place.moonlet")), (MODEL.into(), TOPOLOGY.into(), PLACEMENT.into()));
    let system = std::fs::read_to_string(dir.join("f.system.moonlet")).unwrap();
    assert_eq!((text("f.system.moonlet"), text("parts")), (system.clone(), system.clone()));
    // by hand, with other spaces
    std::fs::write(dir.join("hand.topo.moonlet"), TOPOLOGY.replace("level ", "level   ")).unwrap();
    assert_eq!(text("hand.topo.moonlet"), TOPOLOGY);
}

/// A line can be asked about in a folder as in its system file, and also if the file is called only `system.moonlet`.
#[test]
fn a_line_of_a_folder() {
    let dir = files("kinds-line");
    let why = |f: &str| good(&["show", s(&dir.join(f)), "nvswitch:ag1"]);
    assert!(why("parts").contains("all_gather"), "{}", why("parts"));
    assert_eq!((why("parts"), why("parts/system.moonlet")), (why("f.system.moonlet"), why("f.system.moonlet")));
}

#[test_case(&["show", "f.logical.moonlet", "bus:ar1"], "f.logical.moonlet is a model; only a plan or a folder of split has lines to ask about"; "a line of a model")]
#[test_case(&["show", "two.topo.moonlet", "--width", "90"], "`--width` does not go with a topology"; "a width for a topology")]
#[test_case(&["show", "f.system.moonlet", "--place", "f.place.moonlet"], "`--place` does not go with a whole plan"; "a placement without a line")]
#[test_case(&["show", "f.system.moonlet", "nvswitch:ag1", "--device", "1"], "`--device` does not go with one line"; "a device and a line")]
#[test_case(&["show", "f.system.moonlet", "--text", "--device", "1"], "`--device` does not go with `--text`"; "text of a device")]
#[test_case(&["show", "f.system.moonlet", "nvswitch:ag1", "--text"], "`nvswitch:ag1` does not go with `--text`"; "text of a line")]
#[test_case(&["show", "f.system.moonlet", "nvswitch:ag1", "--place", "f.place.moonlet"], "`--place` needs `--from <folder>`"; "a placement without its folder")]
#[test_case(&["show", "f.place.moonlet"], "f.place.moonlet was given, and show needs a model and a topology too"; "a placement alone")]
#[test_case(&["check", "f.logical.moonlet", "--memory"], "`--memory` is for a plan or a folder of split"; "memory of a model")]
#[test_case(&["same", "f.logical.moonlet", "two.topo.moonlet", "f.place.moonlet", "f.system.moonlet", "--json"], "`--json` does not go with a model: the answer is only text"; "JSON of a proof")]
#[test_case(&["run", "f.system.moonlet", "--inputs", "i", "--results", "r", "--json"], "`--json` is only for `--times`"; "JSON of a run")]
#[test_case(&["compile", "f.logical.moonlet"], "f.logical.moonlet was given, and compile needs a topology and a placement too"; "compiling a model")]
#[test_case(&["check", "parts/devices.txt"], "devices.txt: the end of the name must say what this is: .logical.moonlet for a model, "; "another file")]
#[test_case(&["check", "nothing.system.moonlet"], "nothing.system.moonlet: No such file"; "no file")]
fn what_does_not_fit(args: &[&str], says: &str) {
    let dir = files(&format!("kinds-not-{}", args.concat().replace('/', "-")));
    let args: Vec<String> = args.iter().map(|a| if dir.join(a).exists() || a.starts_with("nothing") { s(&dir.join(a)).to_string() } else { a.to_string() }).collect();
    let (code, out, err) = moonlet(&args.iter().map(|a| a.as_str()).collect::<Vec<_>>());
    assert!(code == 2 && out.is_empty() && err.contains(says), "{code}: {out}{err}");
}
