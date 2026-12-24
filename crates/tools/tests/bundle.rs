//! A folder with a model, topologies and placements. Whoever gives a wrong one is told what is missing and what to do, and that works.

mod common;

use common::{folder, output, tool};
use std::path::{Path, PathBuf};
use test_case::test_case;

const MLP: &str = "mlp(x : {tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):\n  h = silu(x *[hidden] up)\n  return h *[ffn] down\n";
const NORM: &str = "norm(x : {tok:8, hidden:4}):\n  return softmax(x, over=hidden)\n";
const CHIPS: &str = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
const RACK: &str = "level core device\nlevel board = core × 2  bus bw=30\nlevel rack = board × 2  cable bw=5\n";
const ON_CHIPS: &str = "place mlp on G:\n  chip: ffn\n";
const ON_RACK: &str = "place mlp on G:\n  board: tok\n  core: ffn\n";

/// A folder `b` with these files, and the folder that it is in.
fn put(files: &[&str]) -> PathBuf {
    let dir = folder(&common::this_test());
    std::fs::create_dir(dir.join("b")).unwrap();
    for f in files {
        let text = match f.rsplit('/').next().unwrap().split_once('.').unwrap() {
            ("norm", _) => NORM,
            (_, end) if end.contains("logical") => MLP,
            ("rack", end) if end.contains("topo") => RACK,
            (_, end) if end.contains("topo") => CHIPS,
            ("rack", _) => ON_RACK,
            _ => ON_CHIPS,
        };
        let path = dir.join("b").join(f);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    dir
}

fn moonlet(dir: &Path, line: &str) -> (i32, String, String) {
    output(tool(&line.split(' ').collect::<Vec<_>>()).current_dir(dir))
}

/// The commands that a message gives.
fn commands(message: &str) -> Vec<&str> {
    message.lines().filter_map(|l| l.strip_prefix("  moonlet ")).collect()
}

const ONE: &[&str] = &["mlp.logical.moonlet", "chips.topo.moonlet", "ffn.place.moonlet"];
const TWO: &[&str] = &["mlp.logical.moonlet", "chips.topo.moonlet", "rack.topo.moonlet", "ffn.place.moonlet", "rack.place.moonlet"];

#[test_case(ONE, "b", "b: model mlp, topology chips, placement ffn\n"; "one of each")]
#[test_case(ONE, "./b/", "./b/: model mlp, topology chips, placement ffn\n"; "another path")]
#[test_case(TWO, "b --topo chips --place ffn", "b: model mlp, topology chips, placement ffn\n"; "names")]
#[test_case(TWO, "--place ffn.place.moonlet b --topo chips", "b: model mlp, topology chips, placement ffn\n"; "the name of the file")]
#[test_case(TWO, "b/ffn.place.moonlet b/mlp.logical.moonlet b/chips.topo.moonlet", ""; "three files")]
fn compiled(files: &[&str], args: &str, says: &str) {
    let dir = put(files);
    let (code, out, err) = moonlet(&dir, &format!("compile {args}"));
    assert_eq!((code, err.as_str()), (0, says));
    assert!(out.starts_with("topology\n  level chip device\n") && out.contains("all_reduce mlp.p group=chip"), "{out}");
}

#[test]
fn the_folder_in_which_one_is() {
    let dir = put(TWO);
    let (code, out, err) = moonlet(&dir.join("b"), "compile . --topo rack --place rack");
    assert_eq!((code, out.as_str(), err.as_str()), (0, "output/rack.system.moonlet\n", ".: model mlp, topology rack, placement rack\n"));
}

/// What is said, and the command that it gives, which has to work.
#[test_case(TWO, "b", &["b: there are 2 topologies and 2 placements\n", "\n  topology    chips, rack\n  placement   ffn    fits chips\n              rack   fits rack\n"], "compile b --topo chips --place ffn"; "several")]
#[test_case(TWO, "b --place rack", &["b: there are 2 topologies\n"], "compile b --topo rack --place rack"; "the name of the placement does not decide")]
#[test_case(TWO, "--loops b --topo rack -o x", &["b: there are 2 placements\n"], "compile --loops b --topo rack --place rack -o x"; "other options stay")]
#[test_case(TWO, "b --topo rack --place rakc", &["b: there is no placement rakc. Did you mean rack?\n"], "compile b --topo rack --place rack"; "a wrong name")]
#[test_case(&["mlp.logical.moonlet", "norm.logical.moonlet", "chips.topo.moonlet", "ffn.place.moonlet"], "b", &["b: there are 2 models, and a folder can have only one\n", "ffn   fits mlp on chips\n", "Make a folder for each model"], "compile b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet"; "two models")]
#[test_case(&["in/mlp.logical.moonlet", "in/chips.topo.moonlet", "in/ffn.place.moonlet"], "b", &["in folders below:\n  b/in/mlp.logical.moonlet\n"], "compile b/in"; "all in a folder below")]
#[test_case(&["mlp.logical.moonlet", "topo/chips.topo.moonlet", "topo/rack.topo.moonlet", "place/rack.place.moonlet"], "b", &["b: there is no topology and no placement\n"], "compile b/mlp.logical.moonlet b/topo/rack.topo.moonlet b/place/rack.place.moonlet"; "a folder for each kind")]
#[test_case(TWO, "bb", &["bb: there is no such file or folder. Did you mean b?\n", "compile needs a folder with one of each:\n"], "compile b --topo chips --place ffn"; "a wrong folder")]
#[test_case(TWO, "other", &["other: there is no such file or folder\n", "compile needs a folder with one of each:\n"], ""; "nothing like it")]
#[test_case(TWO, "b/rack", &["b/rack: there is no such file or folder. Did you mean b/rack.place.moonlet?\n"], "compile b --topo rack --place rack"; "a name without its end")]
#[test_case(TWO, "b/rack.place.monlet", &["Did you mean b/rack.place.moonlet?\n"], "compile b --topo rack --place rack"; "a file with a wrong letter")]
#[test_case(ONE, "b/ffn.place.moonlet", &["only b/ffn.place.moonlet was given, and compile needs a model and a topology too\n"], "compile b"; "only the placement")]
#[test_case(TWO, "b/rack.place.moonlet b/mlp.logical.moonlet", &["were given, and compile needs a topology too\n"], "compile b --topo rack --place rack"; "two of three")]
#[test_case(TWO, "b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet b/rack.place.moonlet", &["compile takes one placement, and there are 2: b/ffn.place.moonlet and b/rack.place.moonlet\n"], "compile b --topo chips --place ffn"; "two of a kind")]
#[test_case(TWO, "b b/rack.topo.moonlet", &["a folder and files were given. Give one folder, or the three files\n"], "compile b --topo rack --place rack"; "a folder and a file")]
#[test_case(ONE, "b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet --topo chips", &["--topo is for a file of a folder, and files were given"], "compile b"; "a name and files")]
fn unclear(files: &[&str], args: &str, says: &[&str], gives: &str) {
    let dir = put(files);
    let (code, out, err) = moonlet(&dir, &format!("compile {args}"));
    assert!(code == 2 && out.is_empty(), "{err}");
    says.iter().for_each(|w| assert!(err.contains(w), "no {w}: {err}"));
    assert_eq!(commands(&err), Vec::from_iter(Some(gives).filter(|g| !g.is_empty())), "{err}");
    for c in commands(&err) {
        let (code, _, err) = moonlet(&dir, c);
        assert_eq!(code, 0, "{c}: {err}");
    }
}

/// With what the message shows, files can be written that compile.
#[test]
fn an_empty_folder_can_be_filled() {
    let dir = put(&[]);
    let (code, _, err) = moonlet(&dir, "compile b");
    assert!(code == 2 && err.starts_with("b: there is no model, no topology and no placement\n") && err.matches("   missing\n").count() == 3, "{err}");
    let mut names = vec![];
    for example in err.split(", for example ").skip(1) {
        let (name, text) = example.split_once(":\n").unwrap();
        let text: String = text.lines().map_while(|l| l.strip_prefix("    ")).map(|l| format!("{l}\n")).collect();
        std::fs::write(dir.join("b").join(name), text).unwrap();
        names.push(name);
    }
    assert_eq!(names.len(), 3, "{err}");
    assert_eq!(moonlet(&dir, "compile b").0, 0);
    // with one of them away, only that one is explained
    std::fs::remove_file(dir.join("b").join(names[1])).unwrap();
    let (_, _, err) = moonlet(&dir, "compile b");
    assert!(err.starts_with("b: there is no topology\n") && err.matches(", for example ").count() == 1 && err.contains(names[1]), "{err}");
}

/// After the names are changed as it says, the folder compiles.
#[test]
fn wrong_ends_of_names() {
    let dir = put(&["mlp.logical", "chips.topology.moonlet", "ffn.place.moonlet.txt"]);
    let (code, _, err) = moonlet(&dir, "compile b");
    assert!(code == 2 && !err.contains("for example"), "{err}");
    let renamed: Vec<(&str, &str)> = err.lines().filter_map(|l| l.split_once("has to be ")).map(|(a, b)| (a.trim(), b)).collect();
    assert_eq!(renamed.len(), 3, "{err}");
    renamed.iter().for_each(|(a, b)| std::fs::rename(dir.join("b").join(a), dir.join("b").join(b)).unwrap());
    assert_eq!(moonlet(&dir, "compile b").0, 0);
}

/// Nothing fits, and the command says why.
#[test]
fn no_placement_fits() {
    let dir = put(&["mlp.logical.moonlet", "rack.topo.moonlet", "a.place.moonlet", "b.place.moonlet"]);
    let (_, _, err) = moonlet(&dir, "compile b");
    assert!(err.contains("a   fits none of them\n") && commands(&err) == ["check b"], "{err}");
    let (code, out, _) = moonlet(&dir, "check b");
    assert!(code == 1 && out.contains("the topology has no level chip"), "{out}");
}

#[test]
fn a_folder_of_split_is_another_thing() {
    let dir = put(ONE);
    assert_eq!(moonlet(&dir, "compile b -o p.system.moonlet").0, 0);
    assert_eq!(moonlet(&dir, "split p.system.moonlet -o parts").0, 0);
    let (code, _, err) = moonlet(&dir, "compile parts");
    assert!(code == 2 && err.starts_with("parts is a folder of split, ") && commands(&err) == ["show parts"], "{err}");
    assert_eq!(moonlet(&dir, "show parts").0, 0);
    let (code, _, err) = moonlet(&dir, "compile p.system.moonlet");
    assert!(code == 2 && err.starts_with("p.system.moonlet is a plan already. "), "{err}");
}

/// The other commands take the same, and give themselves back in their messages.
#[test_case("same b p.system.moonlet", "same b --topo chips --place ffn p.system.moonlet", "same\n"; "same")]
#[test_case("show p.system.moonlet nvswitch:ar1 --from b", "show p.system.moonlet nvswitch:ar1 --from b --topo chips --place ffn", "begins at  b/ffn.place.moonlet:2: chip: ffn"; "why")]
#[test_case("show b --place ffn", "show b --topo chips --place ffn", "divided: ffn:16/chip"; "a placement")]
#[test_case("show b/ffn.place.moonlet", "show b --topo chips --place ffn", "divided: ffn:16/chip"; "a placement alone")]
fn other_commands(line: &str, gives: &str, says: &str) {
    let dir = put(TWO);
    assert_eq!(moonlet(&dir, "compile b --topo chips --place ffn -o p.system.moonlet").0, 0);
    let (code, _, err) = moonlet(&dir, line);
    assert_eq!((code, commands(&err)), (2, vec![gives]), "{err}");
    let (code, out, err) = moonlet(&dir, gives);
    assert!(code == 0 && out.contains(says) && err == "b: model mlp, topology chips, placement ffn\n", "{out}{err}");
}

#[test]
fn what_a_folder_has() {
    let dir = put(TWO);
    let (code, out, _) = moonlet(&dir, "show b");
    assert!(code == 0 && out.starts_with("b:\n  model       mlp\n  topology    chips, rack\n  placement   ffn    fits chips\n") && commands(&out) == ["show b --topo chips --place ffn"], "{out}");
    let (code, out, _) = moonlet(&dir, "check b");
    let lines: Vec<&str> = out.lines().map(|l| l.split(": ").nth(1).unwrap()).collect();
    assert!(code == 0 && out.contains("{\"files\": 5, "), "{out}");
    assert_eq!(lines[3..5], ["0 mistakes, 0 warnings, fits chips", "0 mistakes, 0 warnings, fits rack"]);
    // only one pair, which does not fit
    let (code, out, _) = moonlet(&dir, "check b --topo rack --place ffn");
    assert!(code == 1 && out.contains("{\"files\": 3, ") && out.contains("the topology has no level chip"), "{out}");
    std::fs::write(dir.join("b/mlp.logical.moonlet"), MLP.replace("*[ffn]", "*[fnn]")).unwrap();
    let (code, out, _) = moonlet(&dir, "check b");
    assert!(code == 1 && out.matches("there is no axis fnn").count() == 1 && out.matches("not checked, because of the mistakes above").count() == 2, "{out}");
}
