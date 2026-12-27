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

/// Writes the files to a new folder `b`. Returns the folder that `b` is in.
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

fn commands(message: &str) -> Vec<&str> {
    message.lines().filter_map(|l| l.strip_prefix("  moonlet ")).collect()
}

const ONE: &[&str] = &["mlp.logical.moonlet", "chips.topo.moonlet", "ffn.place.moonlet"];
const TWO: &[&str] = &["mlp.logical.moonlet", "chips.topo.moonlet", "rack.topo.moonlet", "ffn.place.moonlet", "rack.place.moonlet"];

/// `to` is the file that is written, which is named. Without one, the plan is printed.
#[test_case(ONE, "b", "b: model mlp, topology chips, placement ffn\n", "b/output/ffn.system.moonlet"; "one of each")]
#[test_case(ONE, "./b/", "./b/: model mlp, topology chips, placement ffn\n", "./b/output/ffn.system.moonlet"; "another path")]
#[test_case(TWO, "b --topo chips --place ffn", "b: model mlp, topology chips, placement ffn\n", "b/output/ffn.chips.system.moonlet"; "names")]
#[test_case(TWO, "--place ffn.place.moonlet b --topo chips", "b: model mlp, topology chips, placement ffn\n", "b/output/ffn.chips.system.moonlet"; "the name of the file")]
#[test_case(TWO, "b --topo rack --place rack", "b: model mlp, topology rack, placement rack\n", "b/output/rack.system.moonlet"; "a placement with the name of its topology")]
#[test_case(ONE, "b -o -", "b: model mlp, topology chips, placement ffn\n", ""; "printed")]
#[test_case(TWO, "b/ffn.place.moonlet b/mlp.logical.moonlet b/chips.topo.moonlet", "", ""; "three files")]
fn compiled(files: &[&str], args: &str, says: &str, to: &str) {
    let dir = put(files);
    let (code, mut out, err) = moonlet(&dir, &format!("compile {args}"));
    assert_eq!((code, err.as_str(), dir.join("b/output").exists()), (0, says, !to.is_empty()));
    if !to.is_empty() {
        assert_eq!(out, format!("{to}\n"));
        out = std::fs::read_to_string(dir.join(to)).unwrap();
    }
    let (starts, has) = if says.contains("placement rack") { ("core", "all_gather mlp.s group=board") } else { ("chip", "all_reduce mlp.p group=chip") };
    assert!(out.starts_with(&format!("topology\n  level {starts} device\n")) && out.contains(has), "{out}");
}

/// The placement fits both topologies, so their names decide.
#[test]
fn the_example_has_the_topology_with_the_same_name() {
    let dir = put(&["mlp.logical.moonlet", "chips.topo.moonlet", "two.topo.moonlet", "two.place.moonlet"]);
    for line in ["compile b", "compile b/two.place.moonlet"] {
        let (code, _, err) = moonlet(&dir, line);
        assert_eq!((code, commands(&err)), (2, vec!["compile b --topo two"]), "{err}");
    }
}

#[test]
fn the_folder_in_which_one_is() {
    let dir = put(TWO);
    let (code, out, err) = moonlet(&dir.join("b"), "compile . --topo rack --place rack");
    assert_eq!((code, out.as_str(), err.as_str()), (0, "output/rack.system.moonlet\n", ".: model mlp, topology rack, placement rack\n"));
}

/// The command in the message has to work.
#[test_case(TWO, "b", &["b: there are 2 topologies and 2 placements\n", "\n  topology    chips, rack\n  placement   ffn    fits chips\n              rack   fits rack\n"], "compile b --topo chips --place ffn"; "several")]
#[test_case(TWO, "b --place rack", &["b: there are 2 topologies\n"], "compile b --topo rack --place rack"; "the name of the placement does not decide")]
#[test_case(TWO, "--loops b --topo rack -o x", &["b: there are 2 placements\n"], "compile --loops b --topo rack --place rack -o x"; "other options stay")]
#[test_case(TWO, "b --topo rack --place rakc", &["b: there is no placement rakc. Did you mean rack?\n"], "compile b --topo rack --place rack"; "a wrong name")]
#[test_case(&["mlp.logical.moonlet", "norm.logical.moonlet", "chips.topo.moonlet", "ffn.place.moonlet"], "b", &["b: there are 2 models, and a folder can have only one\n", "ffn   fits mlp on chips\n", "\n  mkdir -p b/norm && mv b/norm.logical.moonlet b/norm/\n\nOr give the three files, and -o <file>"], "compile b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet"; "two models")]
#[test_case(&["in/mlp.logical.moonlet", "in/chips.topo.moonlet", "in/ffn.place.moonlet"], "b", &["in folders below:\n  b/in/mlp.logical.moonlet\n"], "compile b/in"; "all in a folder below")]
#[test_case(&["mlp.logical.moonlet", "topo/chips.topo.moonlet", "topo/rack.topo.moonlet", "place/rack.place.moonlet"], "b", &["b: there is no topology and no placement\n"], "compile b/mlp.logical.moonlet b/topo/rack.topo.moonlet b/place/rack.place.moonlet"; "a folder for each kind")]
#[test_case(TWO, "bb", &["bb: there is no such file or folder. Did you mean b?\n", "`compile` needs a folder with one of each:\n"], "compile b --topo chips --place ffn"; "a wrong folder")]
#[test_case(TWO, "other", &["other: there is no such file or folder\n", "`compile` needs a folder with one of each:\n"], ""; "nothing like it")]
#[test_case(TWO, "b/rack", &["b/rack: there is no such file or folder. Did you mean b/rack.place.moonlet?\n"], "compile b --topo rack --place rack"; "a name without its end")]
#[test_case(TWO, "b/rack.place.monlet", &["Did you mean b/rack.place.moonlet?\n"], "compile b --topo rack --place rack"; "a file with a wrong letter")]
#[test_case(ONE, "b/ffn.place.moonlet", &["only b/ffn.place.moonlet was given, and compile needs a model and a topology too\n"], "compile b"; "only the placement")]
#[test_case(TWO, "b/rack.place.moonlet b/mlp.logical.moonlet", &["were given, and compile needs a topology too\n"], "compile b --topo rack --place rack"; "two of three")]
#[test_case(TWO, "b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet b/rack.place.moonlet", &["compile takes one placement, and there are 2: b/ffn.place.moonlet and b/rack.place.moonlet\n"], "compile b --topo chips --place ffn"; "two of a kind")]
#[test_case(TWO, "b b/rack.topo.moonlet", &["a folder and files were given. Give one folder, or the three files\n"], "compile b --topo rack --place rack"; "a folder and a file")]
#[test_case(ONE, "b/mlp.logical.moonlet b/chips.topo.moonlet b/ffn.place.moonlet --topo chips", &["`--topo` is for a file of a folder, and files were given"], "compile b"; "a name and files")]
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

/// The names are changed as the message says.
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
    assert!(code == 1 && out.contains("the topology has no level `chip`"), "{out}");
}

/// Others would fit, but not what was asked for.
#[test_case("compile b --place old", "check b --place old"; "a placement that fits nothing")]
#[test_case("compile b/old.place.moonlet", "check b"; "a placement that cannot be read")]
fn what_is_asked_for_does_not_fit(line: &str, why: &str) {
    let dir = put(TWO);
    std::fs::write(dir.join("b/old.place.moonlet"), "use mlp.logical.moonlet\nplace mlp on G:\n  chip: ffn\n").unwrap();
    let (code, _, err) = moonlet(&dir, line);
    assert!(code == 2 && err.contains("not fit together. This says why:\n") && commands(&err) == [why], "{err}");
    assert_eq!(moonlet(&dir, why).0, 1);
}

/// The files that were not given are there, but the model has a mistake.
#[test_case("compile b/ffn.place.moonlet"; "only the placement")]
#[test_case("compile b/mlp.logical.moonlet"; "only the model")]
fn a_mistake_in_the_model_is_said_at_once(line: &str) {
    let dir = put(ONE);
    std::fs::write(dir.join("b/mlp.logical.moonlet"), MLP.replace("*[ffn]", "*[fnn]")).unwrap();
    let (code, _, err) = moonlet(&dir, line);
    assert!(code == 2 && !err.contains("missing") && err.contains("\nb/mlp.logical.moonlet:3:14: there is no axis `fnn`") && err.contains("help: did you mean `ffn`?") && commands(&err).is_empty(), "{err}");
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

const FIRST: &str = "compile b --topo chips --place ffn";
const PLAN: &str = "b/output/ffn.chips.system.moonlet";

/// A plan that somebody changed stays as it is, and both ways out that are given work.
#[test]
fn a_changed_plan_is_not_replaced() {
    let dir = put(TWO);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
    assert_eq!(moonlet(&dir, FIRST).0, 0);
    let plan = read(PLAN);
    // the placement is changed and compiled again, which is what people do
    std::fs::write(dir.join("b/ffn.place.moonlet"), ON_CHIPS.replace("ffn", "hidden")).unwrap();
    assert_eq!(moonlet(&dir, FIRST).0, 0);
    let second = read(PLAN);
    assert_ne!(second, plan);
    std::fs::write(dir.join(PLAN), second.clone() + "# mine\n").unwrap();
    std::fs::write(dir.join("b/ffn.place.moonlet"), ON_CHIPS).unwrap();
    let (code, out, err) = moonlet(&dir, FIRST);
    assert!(code == 2 && out.is_empty() && err.contains(&format!("{PLAN} was changed after `compile` and is not replaced\n")), "{err}");
    assert_eq!(read(PLAN), second + "# mine\n");
    let [other, again] = commands(&err)[..] else { panic!("{err}") };
    assert_eq!(moonlet(&dir, other).0, 0);
    assert_eq!(read("ffn.chips.system.moonlet"), plan);
    assert!(err.contains(&format!("\n  rm {PLAN}\n")), "{err}");
    std::fs::remove_file(dir.join(PLAN)).unwrap();
    assert_eq!(moonlet(&dir, again).0, 0);
    assert_eq!(read(PLAN), plan);
}

#[test]
fn output_that_is_a_file() {
    let dir = put(ONE);
    std::fs::write(dir.join("b/output"), "mine").unwrap();
    let (code, _, err) = moonlet(&dir, "compile b");
    assert!(code == 2 && err.contains("b/output is a file") && commands(&err) == ["compile b -o plan.system.moonlet"], "{err}");
    assert_eq!(moonlet(&dir, commands(&err)[0]).0, 0);
    assert_eq!(std::fs::read_to_string(dir.join("b/output")).unwrap(), "mine");
}

/// The plans are nothing to compile, and whoever gives their folder is told which one it is.
#[test]
fn the_folder_with_the_plans() {
    let dir = put(ONE);
    assert_eq!(moonlet(&dir, "compile b").0, 0);
    // what somebody puts there is not looked at either, also if something is missing
    std::fs::write(dir.join("b/output/old.place.moonlet"), ON_RACK).unwrap();
    assert_eq!(moonlet(&dir, "compile b").0, 0);
    std::fs::rename(dir.join("b/chips.topo.moonlet"), dir.join("away")).unwrap();
    let (_, _, err) = moonlet(&dir, "compile b");
    assert!(err.starts_with("b: there is no topology\n") && !err.contains("below"), "{err}");
    std::fs::rename(dir.join("away"), dir.join("b/chips.topo.moonlet")).unwrap();
    std::fs::remove_file(dir.join("b/output/old.place.moonlet")).unwrap();
    let (code, _, err) = moonlet(&dir, "compile b/output");
    assert!(code == 2 && err.contains("Here are the plans that are compiled from b, and that is the folder to give:\n") && commands(&err) == ["compile b"], "{err}");
    // which has no files of the three kinds that could be counted
    let (code, out, _) = moonlet(&dir, "check b/output");
    assert!(code == 1 && commands(&out) == ["check b"] && out.starts_with("b/output: 1 mistake, "), "{out}");
    let (_, _, said) = moonlet(&dir, "split b/output");
    assert!(said.contains("The plans in it:\n") && commands(&said) == ["split b/output/ffn.system.moonlet"], "{said}");
}

/// A pass before the last one gives no plan.
#[test]
fn what_is_no_plan_is_printed() {
    let dir = put(ONE);
    let (code, out, _) = moonlet(&dir, "compile b --stop-after flatten");
    assert!(code == 0 && out.starts_with("mlp(x : ") && !dir.join("b/output").exists(), "{out}");
}

/// What `split` makes goes next to the plan, is made anew, and stays if somebody changed it. Both ways out that are given work.
#[test]
fn the_programs_go_to_output_too() {
    let dir = put(ONE);
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
    assert_eq!(moonlet(&dir, "compile b").0, 0);
    let split = "split b/output/ffn.system.moonlet";
    let says = |to: &str| format!("{to}: devices.txt p0.prog system.moonlet\n");
    for _ in 0..2 {
        assert_eq!(moonlet(&dir, split), (0, says("b/output/ffn.parts"), String::new()));
    }
    assert_eq!(moonlet(&dir, "check b/output/ffn.parts").0, 0);
    // another plan, and then a file in the folder of its programs
    std::fs::write(dir.join("b/ffn.place.moonlet"), "place mlp on G:\n  chip: hidden\n").unwrap();
    assert_eq!((moonlet(&dir, "compile b").0, moonlet(&dir, split).0), (0, 0));
    assert_eq!(read("b/output/ffn.parts/system.moonlet"), read("b/output/ffn.system.moonlet"));
    std::fs::write(dir.join("b/output/ffn.parts/notes"), "mine").unwrap();
    let (code, out, err) = moonlet(&dir, split);
    assert!(code == 2 && out.is_empty() && err.starts_with("b/output/ffn.parts was changed after `split` and is not replaced\n"), "{err}");
    let [other, again] = commands(&err)[..] else { panic!("{err}") };
    assert_eq!((other, moonlet(&dir, other).1), ("split b/output/ffn.system.moonlet -o ffn.parts", says("ffn.parts")));
    assert!(err.contains("\n  rm -r b/output/ffn.parts\n") && read("b/output/ffn.parts/notes") == "mine", "{err}");
    std::fs::remove_dir_all(dir.join("b/output/ffn.parts")).unwrap();
    assert_eq!(moonlet(&dir, again).0, 0);
    // the plan is somewhere else
    std::fs::copy(dir.join("b/output/ffn.system.moonlet"), dir.join("p.system.moonlet")).unwrap();
    assert_eq!(moonlet(&dir, "split p.system.moonlet"), (0, says("output/p.parts"), String::new()));
}

/// Commands that need a plan give the one that compiles it, and then themselves with the plan.
#[test_case("split b", "split b/output/ffn.chips.system.moonlet"; "split")]
#[test_case("split b -o parts", "split b/output/ffn.chips.system.moonlet -o parts"; "split to another place")]
#[test_case("run --times b --random 1 --repeat 1", "run --times b/output/ffn.chips.system.moonlet --random 1 --repeat 1"; "run")]
#[test_case("run b", "run b/output/ffn.chips.system.moonlet …"; "run without its options")]
#[test_case("build b", "build b/output/ffn.chips.system.moonlet"; "build")]
#[test_case("follow b run", "follow b/output/ffn.chips.system.moonlet run"; "follow")]
fn a_plan_is_needed(line: &str, then: &str) {
    let dir = put(TWO);
    let (code, out, err) = moonlet(&dir, line);
    assert!(code == 2 && out.is_empty() && err.contains("Compile it first, for example:\n"), "{err}");
    assert_eq!(commands(&err), [FIRST, then]);
    assert_eq!(moonlet(&dir, FIRST).0, 0);
    // executables take a minute, and there are no recordings here
    if ["split", "run --times"].iter().any(|c| line.starts_with(c)) {
        let (code, _, err) = moonlet(&dir, then);
        assert_eq!(code, 0, "{err}");
    }
    // now that there is a plan, it is named
    let (_, _, err) = moonlet(&dir, line);
    assert!(err.contains("These plans were compiled from it:\n") && commands(&err) == [then], "{err}");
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
    assert!(code == 0 && out.starts_with(r#"b:
  model       mlp
  topology    chips, rack
  placement   ffn    fits chips
"#) && commands(&out) == ["show b --topo chips --place ffn"], "{out}");
    let (code, out, _) = moonlet(&dir, "check b");
    let lines: Vec<&str> = out.lines().map(|l| l.split(": ").nth(1).unwrap()).collect();
    assert!(code == 0 && out.ends_with("5 files: 0 violations, 0 notes, 0 mistakes, 0 warnings\n"), "{out}");
    assert_eq!(lines[3..5], ["0 mistakes, 0 warnings, fits chips", "0 mistakes, 0 warnings, fits rack"]);
    // only one pair, which does not fit
    let (code, out, _) = moonlet(&dir, "check b --topo rack --place ffn");
    assert!(code == 1 && out.contains("\n3 files: 0 violations, 0 notes, 1 mistake, 0 warnings\n") && out.contains("the topology has no level `chip`"), "{out}");
    std::fs::write(dir.join("b/mlp.logical.moonlet"), MLP.replace("*[ffn]", "*[fnn]")).unwrap();
    let (code, out, _) = moonlet(&dir, "check b");
    assert!(code == 1 && out.matches("there is no axis `fnn`").count() == 1 && out.matches("not checked, because of the mistakes above").count() == 2, "{out}");
}
