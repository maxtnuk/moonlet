//! The documents: their commands are run again and must print what is shown, what they quote is in a file, and links lead somewhere.
//!
//! `BLESS=1` writes what the commands print now into the documents. Commands that are not to be run are in ```` ```bash ````.

mod common;

use common::{folder, python_has, MOONLET};
use std::path::{Path, PathBuf};
use std::process::Command;

enum Part {
    Text(String),
    /// A command with its prompts, the same without, and the output.
    Command(String, String, String),
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The files in a folder, and in those below, whose names end like this.
fn files(dir: &Path, ends: &[&str]) -> Vec<PathBuf> {
    let mut all = vec![];
    for p in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        let name = p.file_name().unwrap().to_str().unwrap();
        if p.is_dir() && !name.starts_with('.') && name != "target" {
            all.extend(files(&p, ends));
        } else if ends.iter().any(|e| name.ends_with(e)) {
            all.push(p);
        }
    }
    all.sort();
    all
}

/// The pages with the folder in which their commands start.
fn pages() -> Vec<(PathBuf, PathBuf)> {
    let root = root();
    let docs = files(&root.join("docs"), &[".md"]);
    let mut all: Vec<_> = [root.join("README.md")].into_iter().chain(docs).map(|p| (p, root.clone())).collect();
    all.extend(["crates/frontend/logical", "crates/compiler/compile"].map(|c| (root.join(c).join("README.md"), root.join(c))));
    all.extend(["crates/tools", "examples/reported-bugs", "examples/linear-attention", "examples/llama-mlp", "examples/moe", "examples/decayed-sum"].map(|c| (root.join(c).join("README.md"), root.clone())));
    all
}

fn parts(text: &str) -> Vec<Part> {
    let (mut all, mut console) = (vec![], false);
    for line in text.split_inclusive('\n') {
        if line.starts_with("```") {
            console = line == "```console\n";
        } else if console {
            match (line.strip_prefix("$ "), line.strip_prefix("> "), all.last_mut()) {
                (Some(c), ..) => all.push(Part::Command(line.into(), c.into(), String::new())),
                (_, Some(c), Some(Part::Command(shown, script, output))) if output.is_empty() => (*shown += line, *script += c).0,
                (.., Some(Part::Command(.., output))) => *output += line,
                _ => panic!("a console block that does not start with a command: {line}"),
            }
            continue;
        }
        all.push(Part::Text(line.into()));
    }
    all
}

fn commands(parts: &mut [Part]) -> Vec<(&str, &str, &mut String)> {
    parts.iter_mut().filter_map(|p| if let Part::Command(shown, script, output) = p { Some((&**shown, &**script, output)) } else { None }).collect()
}

fn write(path: &Path, parts: Vec<Part>) {
    let text: String = parts.into_iter().map(|p| match p { Part::Text(t) => t, Part::Command(shown, _, output) => shown + &output }).collect();
    std::fs::write(path, text).unwrap();
}

/// Without what is different each time: numbers of processes, and times.
fn steady(script: &str, output: &str) -> String {
    let line = |l: &str| match l.split_once("one process each:") {
        Some((start, _)) => start.to_string(),
        None if script.starts_with("moonlet run ") && script.contains(" --times") => l.split_whitespace().take(3).collect::<Vec<_>>().join(" ").replace(|c: char| c.is_ascii_digit(), ""),
        None => l.to_string(),
    };
    output.lines().map(line).collect::<Vec<_>>().join("\n")
}

/// Runs all commands of a page in one shell, in a new folder that has the same files as `start`.
fn run(name: &str, start: &Path, scripts: &[&str]) -> Vec<String> {
    let dir = folder(name);
    for f in ["Cargo.toml", "Cargo.lock", "crates", "examples"].iter().filter(|f| start.join(f).exists()) {
        std::os::unix::fs::symlink(start.join(f), dir.join(f)).unwrap();
    }
    let script: String = scripts.iter().map(|s| format!("{s}printf '\\036'\n")).collect();
    let path = format!("{}:{}", Path::new(MOONLET).parent().unwrap().display(), std::env::var("PATH").unwrap());
    let shell = Command::new("bash").args(["-c", &format!("exec 2>&1 </dev/null\n{script}")]).current_dir(&dir).env("PATH", path).env("CARGO_TARGET_DIR", common::work()).env("TMPDIR", env!("CARGO_TARGET_TMPDIR")).env("LC_ALL", "C.UTF-8").output().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    String::from_utf8(shell.stdout).unwrap().split_terminator('\x1e').map(String::from).collect()
}

#[test]
fn commands_print_what_the_documents_show() {
    let numpy = python_has("numpy");
    let mut wrong = String::new();
    for (k, (path, start)) in pages().iter().enumerate() {
        let text = read(path);
        let mut page = parts(&text);
        let mut shown = commands(&mut page);
        let skip = |script: &str| !numpy && script.starts_with("python3 ");
        let scripts: Vec<&str> = shown.iter().map(|(_, s, _)| if skip(s) { ":\n" } else { s }).collect();
        let printed = run(&format!("docs-{k}"), start, &scripts);
        assert_eq!(printed.len(), scripts.len(), "{}: the shell stopped early", path.display());
        for ((prompt, script, output), now) in shown.iter_mut().zip(printed) {
            if skip(script) {
                eprintln!("not run, python3 has no numpy: {script}");
            } else if steady(script, output) != steady(script, &now) {
                wrong += &format!("{}\n{prompt}{now}\ninstead of\n{output}\n", path.display());
                **output = now;
            }
        }
        if std::env::var_os("BLESS").is_some() {
            write(path, page);
        }
    }
    assert!(wrong.is_empty() || std::env::var_os("BLESS").is_some(), "{wrong}");
}

/// Every page is in the table of contents of the book once, and there is nothing else.
#[test]
fn the_book_has_all_pages() {
    let docs = root().join("docs");
    let summary = read(&docs.join("SUMMARY.md"));
    let mut listed: Vec<&str> = summary.lines().filter_map(|l| l.trim_start().strip_prefix("- [")?.split_once("](")?.1.strip_suffix(')')).collect();
    let mut there: Vec<String> = files(&docs, &[".md"]).iter().map(|p| p.strip_prefix(&docs).unwrap().to_str().unwrap().to_string()).filter(|p| p != "SUMMARY.md").collect();
    listed.sort();
    there.sort();
    assert_eq!(listed, there);
}

/// Each command has a page that shows its `--help`, which is run like all commands of the documents.
#[test]
fn every_command_has_a_page() {
    let docs = root().join("docs/commands");
    let mut there: Vec<String> = files(&docs, &[".md"]).iter().filter(|p| read(p).contains(&format!("\n$ moonlet {} --help\n", p.file_stem().unwrap().to_str().unwrap()))).map(|p| p.file_stem().unwrap().to_str().unwrap().to_string()).collect();
    let mut now = commands_now();
    there.sort();
    now.sort();
    assert_eq!(there, now);
}

/// The names that `moonlet --help` lists.
fn commands_now() -> Vec<String> {
    common::moonlet(&["--help"]).1.lines().filter_map(|l| l.strip_prefix("  ")?.split(' ').next().map(String::from)).collect()
}

/// A page is about one thing. So many words are enough for that, without code and tables.
const WORDS: usize = 600;

/// Pages from before this rule. They are divided one after the other, and none is added.
const LONG: [&str; 6] = ["comparing.md", "extending.md", "getting-started.md", "pytorch.md", "running.md", "status.md"];

/// The words of a page outside of code blocks and tables. The address of a link is no word.
fn words(text: &str) -> usize {
    let prose = text.split("```").step_by(2).flat_map(str::lines).filter(|l| !l.trim_start().starts_with('|'));
    prose.map(|l| l.split("](").enumerate().map(|(k, part)| if k == 0 { part } else { part.split_once(')').map_or("", |p| p.1) }).collect::<Vec<_>>().join(" ")).map(|l| l.split_whitespace().filter(|w| w.contains(char::is_alphanumeric)).count()).sum()
}

#[test]
fn a_page_is_short() {
    let docs = root().join("docs");
    let mut wrong = vec![];
    for page in files(&docs, &[".md"]) {
        let (name, n) = (page.strip_prefix(&docs).unwrap().to_str().unwrap().to_string(), words(&read(&page)));
        match (n > WORDS, LONG.contains(&name.as_str())) {
            (true, false) => wrong.push(format!("{name} has {n} words and not at most {WORDS}: make two pages of it")),
            (false, true) => wrong.push(format!("{name} has only {n} words, so it need not be in LONG any more")),
            _ => {}
        }
    }
    wrong.extend(LONG.iter().filter(|l| !docs.join(l).exists()).map(|l| format!("{l} is in LONG, and there is no such page")));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn what_counts_as_a_word() {
    assert_eq!(words("# One two\n\nthree [four five](a/b.md#c d) - six\n```text\nno no\n```\n| no | no |\nseven"), 7);
}

/// The code blocks of a page that quote a file: those in Rust, and those without a language.
fn quotes(text: &str) -> Vec<&str> {
    text.split("```").skip(1).step_by(2).filter_map(|b| b.strip_prefix("rust\n").or(b.strip_prefix('\n'))).collect()
}

#[test]
fn quotes_are_in_the_examples() {
    let root = root();
    let sources: String = [root.join("examples"), root.join("crates/moonlet/examples")].iter().flat_map(|d| files(d, &[".rs", ".system.moonlet"])).map(|p| read(&p)).collect();
    let mut wrong = vec![];
    for (path, _) in pages().into_iter().filter(|(p, _)| !["crates", "examples"].iter().any(|d| p.starts_with(root.join(d)))) {
        let text = read(&path);
        let lines = quotes(&text).into_iter().flat_map(str::lines).map(str::trim).filter(|l| *l != "…");
        wrong.extend(lines.filter(|l| !sources.contains(l)).map(|l| format!("{}: in no example: {l}", path.display())));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The part of a link after `#`, as GitHub makes it from a heading.
fn anchor(heading: &str) -> String {
    let kept = heading.trim_start_matches('#').trim().to_lowercase();
    kept.chars().filter(|c| c.is_alphanumeric() || " -_".contains(*c)).map(|c| if c == ' ' { '-' } else { c }).collect()
}

#[test]
fn links_lead_somewhere() {
    // without code blocks, and without code in a line
    let prose = |p: &Path| read(p).split("```").step_by(2).collect::<String>().split('`').step_by(2).collect::<String>();
    let mut wrong = vec![];
    for page in files(&root(), &[".md"]) {
        for link in prose(&page).split("](").skip(1).map(|l| l.split(')').next().unwrap()).filter(|l| !l.contains("://")) {
            let (file, part) = link.split_once('#').unwrap_or((link, ""));
            let to = if file.is_empty() { page.clone() } else { page.parent().unwrap().join(file) };
            if !to.exists() || !part.is_empty() && !prose(&to).lines().any(|l| l.starts_with('#') && anchor(l) == part) {
                wrong.push(format!("{}: {link}", page.display()));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The commands of the Llama example that need PyTorch, which are in ```` ```bash ````: those that make its files again, and those for CI.
#[test]
fn pytorch_runs_the_llama_example() {
    if !python_has("torch, numpy") {
        eprintln!("not run, python3 has no PyTorch");
        return;
    }
    let root = root();
    let example = root.join("examples/llama-mlp");
    let bash = |p: &str| read(&root.join(p)).split("```bash\n").skip(1).map(|b| b.split("```").next().unwrap().to_string()).collect::<Vec<_>>();
    let (again, page, function) = (bash("examples/llama-mlp/README.md"), bash("docs/pytorch.md"), bash("docs/pytorch/function.md"));
    assert_eq!((again.len(), page.len(), function.len()), (1, 2, 1));

    let dir = folder("docs-pytorch");
    for f in ["examples", "skills"] {
        std::os::unix::fs::symlink(root.join(f), dir.join(f)).unwrap();
    }
    // moonlet.torch of the repository, without the compiled part that `import moonlet` needs
    std::fs::create_dir_all(dir.join("python/moonlet")).unwrap();
    std::fs::write(dir.join("python/moonlet/__init__.py"), format!("__path__ = [{:?}]\n", root.join("crates/frontend/python/src/moonlet"))).unwrap();
    // each command has to succeed, which a page need not say
    let script = format!("set -e\n{}\n{}\necho follow:\n{}\n{}", function[0], again[0], page[0], page[1]);
    let path = format!("{}:{}", Path::new(MOONLET).parent().unwrap().display(), std::env::var("PATH").unwrap());
    let mut shell = Command::new("bash");
    shell.args(["-c", &script]).current_dir(&dir).env("PATH", path).env("PYTHONPATH", dir.join("python"));
    shell.env("PYTHONDONTWRITEBYTECODE", "1").env("CUDA_VISIBLE_DEVICES", "").env("TMPDIR", env!("CARGO_TARGET_TMPDIR"));
    let (code, said, error) = common::output(&mut shell);
    assert_eq!(code, 0, "{said}{error}");

    // what the page says of the three runs, and of the last command
    let (first, last) = said.split_once("follow:\n").unwrap();
    let results: Vec<&str> = first.lines().filter(|l| l.starts_with("as the whole module:")).collect();
    let shown: Vec<&str> = again[0].lines().filter_map(|l| l.split_once("# ")).map(|(_, says)| says).collect();
    assert_eq!(results, shown);
    assert!(first.contains("the same as the module, for 3 seeds\n") && last.ends_with("\nmatches\n"), "{said}");
    // the logs in the repository are those of today's program, besides the version of PyTorch in the second line
    let steady = |p: PathBuf| read(&p).lines().enumerate().filter(|(k, _)| *k != 1).map(|(_, l)| l.to_string() + "\n").collect::<String>();
    for log in files(&example.join("logs"), &[".log"]) {
        let new = dir.join("my-mlp").join(log.strip_prefix(&example).unwrap());
        assert_eq!(steady(new), steady(log.clone()), "{} is old: make it again as its README says", log.display());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What is shown of the Python files must be in them.
#[test]
fn python_of_the_examples() {
    let sources: String = ["llama-mlp", "decayed-sum"].iter().flat_map(|d| files(&root().join("examples").join(d), &[".py"])).map(|p| read(&p)).collect();
    let pages = ["docs/pytorch.md", "docs/pytorch/function.md", "README.md"].map(|p| read(&root().join(p)));
    let shown: Vec<&str> = pages.iter().flat_map(|p| p.split("```python\n").skip(1)).map(|p| p.split("```").next().unwrap()).collect();
    assert_eq!(shown.len(), 6);
    shown.iter().for_each(|s| assert!(sources.contains(s), "in no file:\n{s}"));
}

/// The version of Rust is written in several places, because `cargo`, `rustup` and people each read another one.
#[test]
fn one_version_of_rust() {
    let version = env!("CARGO_PKG_RUST_VERSION");
    let root = root();
    let mut places = vec![(root.join("rust-toolchain.toml"), format!("channel = \"{version}\""))];
    places.extend(files(&root.join("examples"), &["Cargo.toml"]).into_iter().map(|p| (p, format!("rust-version = \"{version}\""))));
    places.extend(["README.md", "docs/install.md", "crates/frontend/python/README.md"].map(|p| (root.join(p), format!("[Rust](https://rustup.rs) {version} "))));
    for (file, says) in places {
        assert!(read(&file).contains(&says), "{} must say: {says}", file.display());
    }
}

/// Names of commands that are gone, in the places that may still have them: the paragraphs of SPEC are changed on their own.
const STAYS: [(&str, &str); 4] = [
    ("SPEC.md", "`moonlet compare` and `moonlet time` refuse them so far"),
    ("SPEC.md", "what a `rmsnorm_apply` comes from; `moonlet compare` can show it"),
    ("SPEC.md", "Then `moonlet run`, `compare` and `time` do the lines of the body"),
    ("SPEC.md", "On the CPU, `moonlet run`, `build`, `compare` and `time` imitate every memory"),
];

/// What a line of a file calls: each a command and the options after it. In a page, `time` in backticks is a command too if it is named
/// next to one with `moonlet`, or next to one of `now`. `join` alone is not: models have an operation with that name.
fn called(line: &str, page: bool, now: &[String]) -> Vec<Vec<String>> {
    let mut all = vec![];
    for (k, _) in line.match_indices("moonlet ") {
        if line[..k].ends_with(|c: char| c.is_alphanumeric() || "_-/.".contains(c)) {
            continue;
        }
        let call = line[k + 8..].split(['`', '"', '\'', '|', ';']).next().unwrap();
        let word = |w: &str| w.trim_end_matches(['.', ',', ':', ')', ']']).to_string();
        let mut words = call.split_whitespace().map(word);
        let Some(name) = words.next().filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_lowercase())) else { continue };
        all.push([name].into_iter().chain(words.filter(|w| w.starts_with("--"))).collect());
    }
    if page {
        let quoted: Vec<&str> = line.split('`').skip(1).step_by(2).collect();
        if quoted.iter().any(|q| q.starts_with("moonlet ") || now.iter().any(|n| n == q)) {
            all.extend(quoted.iter().filter(|q| q.chars().all(|c| c.is_ascii_lowercase()) && !q.is_empty() && **q != "join").map(|q| vec![q.to_string()]));
        }
    }
    all
}

/// Whether the tool says that this is gone. It never does anything else than print, because of `--help`.
fn gone(call: &[String]) -> bool {
    let args: Vec<&str> = call.iter().map(|a| a.as_str()).chain(["--help"]).collect();
    common::moonlet(&args).2.contains(" any more. Use ")
}

/// In documents, comments, messages, the skill, the examples and CI.
#[test]
fn nobody_names_a_command_that_is_gone() {
    let (root, mut asked, mut wrong) = (root(), std::collections::BTreeMap::new(), vec![]);
    let ends = [".md", ".rs", ".py", ".pyi", ".toml", ".yml", ".txt"];
    let now = commands_now();
    let all = [files(&root, &ends), files(&root.join(".github"), &ends)].concat();
    assert!(all.len() > 500 && now.contains(&"compile".to_string()), "{} files, {now:?}", all.len());
    for file in all {
        let name = file.strip_prefix(&root).unwrap().to_str().unwrap().to_string();
        // these two say what is there instead
        if ["crates/tools/src/command/mod.rs", "crates/tools/tests/help.rs", "crates/tools/tests/docs.rs"].contains(&name.as_str()) {
            continue;
        }
        for (k, line) in read(&file).lines().enumerate().filter(|(_, l)| !STAYS.iter().any(|s| s.0 == name && l.contains(s.1))) {
            for call in called(line, name.ends_with(".md"), &now) {
                if *asked.entry(call.clone()).or_insert_with_key(|c| gone(c)) {
                    wrong.push(format!("{name}:{}: moonlet {}", k + 1, call.join(" ")));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "moonlet --help has the commands that there are\n{}", wrong.join("\n"));
}

#[test]
fn how_a_command_is_named() {
    let now = ["show".to_string()];
    let of = |line: &str, page: bool| called(line, page, &now).into_iter().map(|c| c.join(" ")).collect::<Vec<_>>();
    assert_eq!(of("$ moonlet compile --check a.place.moonlet | head", true), ["compile --check"]);
    assert_eq!(of("//! `moonlet why`: one line, or `time`", false), ["why"]);
    assert_eq!(of("`moonlet run`, `compare` and `time` do it", true), ["run", "run", "compare", "time"].map(String::from)[1..]);
    assert_eq!(of("`show` and `why`", true), ["show", "why"]);
    assert!(of("the JSON has `result` and `why`", true).is_empty() && of("import my_moonlet why, a.moonlet why", true).is_empty());
}
