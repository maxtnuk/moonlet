//! The documents: their commands are run again and must print what is shown, what they and their pictures quote is in a file or a plan, and links lead somewhere.
//!
//! `BLESS=1` writes what the commands print now into the documents. Commands that are not to be run are in ```` ```bash ````.
//! Most commands are not shown, so that one can read on: `<!-- run: python small_mlp.py -->` right before the block with what it prints.
//! The book breaks the long lines of ```` ```console,wrap ````, for errors. Output in columns stays in ```` ```console ````.

mod common;

use common::{folder, python_has, MOONLET};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

enum Part {
    Text(String),
    /// A command with its prompts, the same without, and the output. One in a comment has no prompts.
    Command(String, String, String),
}

const HIDDEN: &str = "<!-- run:";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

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

/// The documents, each with the folder in which its commands start.
fn pages() -> Vec<(PathBuf, PathBuf)> {
    let root = root();
    let docs = files(&root.join("docs"), &[".md"]);
    let mut all: Vec<_> = [root.join("README.md")].into_iter().chain(docs).map(|p| (p, root.clone())).collect();
    all.extend(["crates/moonlet", "crates/tools", "crates/compiler/follow", "crates/compiler/same", "crates/compiler/view", "examples/reported-bugs", "examples/linear-attention", "examples/llama-mlp", "examples/moe", "examples/decayed-sum"].map(|c| (root.join(c).join("README.md"), root.clone())));
    all
}

/// The specification is not read from the beginning to the end, and its code is mostly grammar.
fn is_specification(page: &Path) -> bool {
    ["docs/spec.md", "docs/spec/provisional.md"].iter().any(|p| page == root().join(p))
}

fn parts(text: &str) -> Vec<Part> {
    let (mut all, mut console) = (vec![], false);
    // a hidden command whose output, if it has one, is still to come
    let mut hidden: Option<String> = None;
    let mut lines = text.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        if line.starts_with("```") {
            console = line.starts_with("```console");
            let of_hidden = console && lines.peek().is_some_and(|l| !l.starts_with("$ "));
            let script = hidden.take();
            if of_hidden {
                let script = script.unwrap_or_else(|| panic!("a console block that does not start with a command, and has none in a comment before it: {}", lines.peek().unwrap()));
                let mut output = String::new();
                while let Some(l) = lines.next_if(|l| !l.starts_with("```")) {
                    output += l;
                }
                all.extend([Part::Text(line.into()), Part::Command(String::new(), script, output)]);
                continue;
            }
            all.extend(script.map(|s| Part::Command(String::new(), s, String::new())));
        } else if console {
            match (line.strip_prefix("$ "), line.strip_prefix("> "), all.last_mut()) {
                (Some(c), ..) => all.push(Part::Command(line.into(), c.into(), String::new())),
                (_, Some(c), Some(Part::Command(shown, script, output))) if output.is_empty() => (*shown += line, *script += c).0,
                (.., Some(Part::Command(.., output))) => *output += line,
                _ => unreachable!("the block starts with a command"),
            }
            continue;
        } else if !line.trim().is_empty() {
            all.extend(hidden.take().map(|s| Part::Command(String::new(), s, String::new())));
        }
        all.push(Part::Text(line.into()));
        if let Some(first) = line.strip_prefix(HIDDEN) {
            let mut script = first.to_string();
            while !script.contains("-->") {
                let next = lines.next().unwrap_or_else(|| panic!("a comment without an end: {line}"));
                all.push(Part::Text(next.into()));
                script += next;
            }
            hidden = Some(script.split_once("-->").unwrap().0.trim().to_string() + "\n");
        }
    }
    all.extend(hidden.map(|s| Part::Command(String::new(), s, String::new())));
    all
}

/// The text as a reader sees it.
fn without_comments(text: &str) -> String {
    text.split("<!--").enumerate().map(|(k, part)| if k == 0 { part } else { part.split_once("-->").map_or("", |p| p.1) }).collect()
}

fn commands(parts: &mut [Part]) -> Vec<(&str, &str, &mut String)> {
    parts.iter_mut().filter_map(|p| if let Part::Command(shown, script, output) = p { Some((&**shown, &**script, output)) } else { None }).collect()
}

fn write(path: &Path, parts: Vec<Part>) {
    let text: String = parts.into_iter().map(|p| match p { Part::Text(t) => t, Part::Command(shown, _, output) => shown + &output }).collect();
    std::fs::write(path, text).unwrap();
}

/// The output without what is different each time: numbers of processes, and times.
fn steady(script: &str, output: &str) -> String {
    let line = |l: &str| match l.split_once("one process each:") {
        Some((start, _)) => start.to_string(),
        None if script.starts_with("moonlet run ") && script.contains(" --times") => l.split_whitespace().take(3).collect::<Vec<_>>().join(" ").replace(|c: char| c.is_ascii_digit(), ""),
        None => l.to_string(),
    };
    output.lines().map(line).collect::<Vec<_>>().join("\n")
}

/// Runs all scripts in one shell, in a new folder that has the same files as `start`.
fn run_in(dir: &Path, start: &Path, scripts: &[&str]) -> Vec<String> {
    for f in ["Cargo.toml", "Cargo.lock", "crates", "examples"].iter().filter(|f| start.join(f).exists()) {
        std::os::unix::fs::symlink(start.join(f), dir.join(f)).unwrap();
    }
    let script: String = scripts.iter().map(|s| format!("{s}printf '\\036'\n")).collect();
    let path = format!("{}:{}", Path::new(MOONLET).parent().unwrap().display(), std::env::var("PATH").unwrap());
    let shell = Command::new("bash").args(["-c", &format!("exec 2>&1 </dev/null\n{script}")]).current_dir(dir).env("PATH", path).env("CARGO_TARGET_DIR", common::work()).env("TMPDIR", env!("CARGO_TARGET_TMPDIR")).env("LC_ALL", "C.UTF-8").output().unwrap();
    String::from_utf8(shell.stdout).unwrap().split_terminator('\x1e').map(String::from).collect()
}

#[test]
fn commands_print_what_the_documents_show() {
    let (numpy, package) = (python_has("numpy"), has_package());
    let (mut wrong, mut not_shown, mut not_run, examples) = (String::new(), vec![], vec![], python_of_the_examples());
    // they measure a GPU and a link, so no test could run a file with their code
    let measured = ["docs/cost/estimate.md", "docs/cost/link.md"].map(|p| root().join(p));
    for (k, (path, start)) in pages().iter().enumerate() {
        let text = read(path);
        let mut page = parts(&text);
        let mut shown = commands(&mut page);
        let calls = |script: &str, program: &str| script.lines().any(|l| l.starts_with(program));
        let skip = |script: &str| !numpy && calls(script, "python3 ") || !package && calls(script, "python ");
        let scripts: Vec<&str> = shown.iter().map(|(_, s, _)| if skip(s) { ":\n" } else { s }).collect();
        let dir = folder(&format!("docs-{k}"));
        let printed = run_in(&dir, start, &scripts);
        let made: String = files_made(&dir, ".py").iter().map(|p| read(p)).collect();
        std::fs::remove_dir_all(&dir).unwrap();
        if !measured.contains(path) && ["docs", "README.md"].iter().any(|d| path.starts_with(root().join(d))) {
            let ran = [&*examples, &made, &scripts.concat()].concat();
            not_run.extend(python_not_run(&text, &ran).iter().map(|code| format!("{}: in no file, and nothing runs it:\n{code}", path.display())));
        }
        assert_eq!(printed.len(), scripts.len(), "{}: the shell stopped early", path.display());
        for ((prompt, script, output), now) in shown.iter_mut().zip(printed) {
            if skip(script) {
                eprintln!("not run here: {script}");
            } else if steady(script, output) != steady(script, &now) {
                let hidden = prompt.is_empty();
                let what = format!("{}\n{}{now}\ninstead of\n{output}\n", path.display(), if hidden { &**script } else { &**prompt });
                if hidden && output.is_empty() {
                    // the page has no block into which `BLESS` could write it
                    not_shown.push(what);
                    continue;
                }
                wrong += &what;
                **output = now;
            }
        }
        if std::env::var_os("BLESS").is_some() {
            write(path, page);
        }
    }
    if std::env::var_os("BLESS").is_some() {
        wrong.clear();
    }
    wrong.extend(not_shown.iter().map(|w| format!("a hidden command prints what the page does not show: {w}\n")));
    wrong.extend(not_run.iter().map(|w| format!("{w}\n")));
    assert!(wrong.is_empty(), "{wrong}");
}

#[test]
fn hidden_commands_are_run() {
    let of = |text: &str| commands(&mut parts(text)).iter().map(|(p, s, o)| (p.to_string(), s.to_string(), o.to_string())).collect::<Vec<_>>();
    let hidden = |script: &str, output: &str| (String::new(), script.to_string(), output.to_string());
    let page = r#"It prints:

<!-- run:
cp a.py .
python a.py > b 2>&1
-->
```console,wrap
> 4
$ 5
```
"#;
    assert_eq!(of(page), [hidden("cp a.py .\npython a.py > b 2>&1\n", "> 4\n$ 5\n")]);
    // one that prints nothing: before text, before a command that is shown, and at the end
    assert_eq!(of(r#"<!-- run: a -->

text
```console
$ b
1
```
"#), [hidden("a\n", ""), ("$ b\n".into(), "b\n".into(), "1\n".into())]);
    assert_eq!(of(r#"<!-- run: a -->
```console
$ b
```
<!-- run: c -->"#), [hidden("a\n", ""), ("$ b\n".into(), "b\n".into(), String::new()), hidden("c\n", "")]);
    // nothing of the page is lost when it is written again
    for text in [page, "<!-- run: a -->\n\n```console\n1\n```\nend\n<!-- page: a.html -->\n"] {
        assert_eq!(parts(text).into_iter().map(|p| match p { Part::Text(t) => t, Part::Command(shown, _, output) => shown + &output }).collect::<String>(), text);
    }
}

/// Without its comment, an output would be compared with nothing.
#[test]
fn an_output_needs_its_command() {
    for text in ["```console\n1\n```\n", "<!-- run: a -->\ntext\n```console\n1\n```\n", "<!-- run: a -->\n```console\n1\n```\n```console\n1\n```\n"] {
        assert!(std::panic::catch_unwind(|| parts(text)).is_err(), "{text}");
    }
}

/// `^^^` is under its place only if the line above it is not broken, and if both move together.
#[test]
fn the_code_in_an_error_is_not_broken_in_the_book() {
    let page = r#"a

```console,wrap
f.py:1:5: `<b>`
  | y = f(x)
  |     ^^^^
  help: g
    | z
```

```text,wrap
no code
```
"#;
    let book = r#"a

<pre><code class="language-console wrap nohighlight">f.py:1:5: `&lt;b&gt;`
<span>  | y = f(x)
  |     ^^^^
</span>  help: g
<span>    | z
</span></code></pre>

```text,wrap
no code
```
"#;
    let script = "import sys; sys.path.insert(0, sys.argv[1]); from pages import WRAPPED, scrolled; sys.stdout.write(WRAPPED.sub(scrolled, sys.argv[2]))";
    let (code, said, error) = common::output(Command::new("python3").args(["-B", "-c", script, env!("CARGO_MANIFEST_DIR"), page]));
    assert_eq!((code, said.as_str()), (0, book), "{error}");
}

/// On the web there are only the pages: a link to another file of the repository goes to GitHub. Links between pages, and code, stay.
#[test]
fn links_that_leave_the_book_go_to_the_repository() {
    let page = "[a](b.md#c) [r](../../README.md#x) [e](../../examples) [w](https://x.y/z) `[t](../../README.md)`\n";
    let book = "[a](b.md#c) [r](https://g/m/blob/main/README.md#x) [e](https://g/m/tree/main/examples) [w](https://x.y/z) `[t](../../README.md)`\n";
    let script = "import sys; sys.path.insert(0, sys.argv[1]); from book import outside; sys.stdout.write(outside(sys.argv[2], 'docs/plan/a.md', 'https://g/m'))";
    let (code, said, error) = common::output(Command::new("python3").args(["-B", "-c", script, env!("CARGO_MANIFEST_DIR"), page]));
    assert_eq!((code, said.as_str()), (0, book), "{error}");
}

/// Every page is in the table of contents of the book once, with its own title, and there is nothing else but titles of groups.
#[test]
fn the_book_has_all_pages() {
    let docs = root().join("docs");
    let summary = read(&docs.join("SUMMARY.md"));
    let mut listed: Vec<&str> = summary.lines().filter_map(|l| l.trim_start().strip_prefix("- [")?.split_once("](")?.1.strip_suffix(')')).filter(|p| !p.is_empty()).collect();
    let mut there: Vec<String> = files(&docs, &[".md"]).iter().map(|p| p.strip_prefix(&docs).unwrap().to_str().unwrap().to_string()).filter(|p| p != "SUMMARY.md").collect();
    listed.sort();
    there.sort();
    assert_eq!(listed, there);
    let title = |l: &str| l.trim_start().strip_prefix("- [").map(|l| l.trim_end_matches(')').split_once("](").unwrap()).map(|(t, p)| (t.to_string(), p.to_string()));
    for (title, page) in summary.lines().filter_map(title).filter(|(_, page)| !page.is_empty()) {
        assert_eq!(read(&docs.join(&page)).lines().next(), Some(format!("# {title}").as_str()), "{page}");
    }
}

/// Where `to` leads from a page, also from a folder that is not there any more: `a/b.html` and `../c.html` → `c.html`.
fn beside(from: &Path, to: &str) -> PathBuf {
    let mut path = from.parent().unwrap().to_path_buf();
    to.split('/').for_each(|part| if part == ".." { path.pop(); } else { path.push(part) });
    path
}

/// Others have links to a page that is part of another one now.
#[test]
fn old_addresses_lead_to_a_page() {
    let book = read(&root().join("book.toml"));
    let all: Vec<(&str, &str)> = book.split_once("[output.html.redirect]\n").unwrap().1.lines().filter_map(|l| l.trim_matches('"').split_once("\" = \"")).collect();
    let page = |p: &Path| p.with_extension("md");
    let docs = root().join("docs");
    let wrong: Vec<_> = all.iter().filter(|(from, to)| {
        let from = docs.join(from.trim_start_matches('/'));
        page(&from).exists() || !page(&beside(&from, to)).exists()
    }).collect();
    assert!(!all.is_empty() && wrong.is_empty(), "{wrong:?}");
}

/// Before the group "Advanced", a reader sees Python and pictures.
#[test]
fn files_behind_a_plan_are_only_under_advanced() {
    let docs = root().join("docs");
    let summary = read(&docs.join("SUMMARY.md"));
    let first = summary.split_once("\n# Advanced\n").expect("the group has this name").0;
    let pages = first.lines().filter_map(|l| l.trim_start().strip_prefix("- [")?.split_once("](")?.1.strip_suffix(')'));
    let with: Vec<&str> = pages.filter(|p| read(&docs.join(p)).split("```").skip(1).step_by(2).flat_map(str::lines).any(is_of_a_file)).collect();
    assert!(with.is_empty(), "these pages before Advanced show such a file. Write it in Python: {with:?}");
}

/// Whether a line is from a model, a topology, a placement or a plan as text, or names a file with one.
fn is_of_a_file(line: &str) -> bool {
    let sized = |l: &str| l.split('{').skip(1).any(|s| s.split_once(':').is_some_and(|(axis, size)| axis.chars().all(|c| c.is_alphanumeric() || c == '_') && size.starts_with(|c: char| c.is_ascii_digit())));
    line.starts_with("level ") || line.starts_with("place ") || line.contains("*[") || line.contains(" ← ") || [".logical.moonlet", ".topo.moonlet", ".place.moonlet"].iter().any(|end| line.contains(end)) || sized(line)
}

#[test]
fn what_is_of_a_file() {
    let from = ["level node = chip × 2  nvswitch", "place mlp on G:", "  y = wide *[ffn] down", "  chip:ld1: load x ← ext → x : {tok:8} f32 ^", "$ cat mlp.logical.moonlet", "  x : {hidden:4/chip} f32"];
    assert!(from.iter().all(|l| is_of_a_file(l)));
    let python = ["model = Model(mlp, {\"tok\": 8})", "def f[tok](x: {tok, hidden}, up: {hidden, ffn}):", "from moonlet.placement import Placement", "placement = Placement(model, chips, {\"chip\": \"ffn\"})", "print(f\"{n:.4f}\")", "$ moonlet run --help"];
    assert_eq!(python.iter().filter(|l| is_of_a_file(l)).collect::<Vec<_>>(), Vec::<&&str>::new());
}

/// The groups in which code is followed by what it does, and the reader needs no terminal.
const READ_ONLY: [&str; 5] = ["Basics", "Check your PyTorch code", "Examples", "Advanced", "Files and extensions"];

/// Pages in them that are about running something from a terminal.
const IN_A_TERMINAL: [&str; 3] = ["files/run.md", "extending/instruction.md", "extending/communication.md"];

#[test]
fn guides_show_no_commands() {
    let docs = root().join("docs");
    let summary = read(&docs.join("SUMMARY.md"));
    let pages = |group: &str| {
        let of = summary.split_once(&format!("\n# {group}\n")).unwrap_or_else(|| panic!("no group {group}")).1.split("\n# ").next().unwrap();
        of.lines().filter_map(|l| l.split_once("](")?.1.strip_suffix(')')).collect::<Vec<_>>()
    };
    let with: Vec<&str> = READ_ONLY.iter().flat_map(|g| pages(g)).filter(|p| !IN_A_TERMINAL.contains(p) && read(&docs.join(p)).lines().any(|l| l.starts_with("$ "))).collect();
    assert!(with.is_empty(), "put the commands of these pages into comments, `<!-- run: … -->`: {with:?}");
}

/// Copying, changing and printing files is never what a page is about.
#[test]
fn preparing_is_not_shown() {
    let prepares = |l: &str| l.strip_prefix("$ ").is_some_and(|c| ["cp ", "sed ", "cat ", "tail ", "printf ", "python -c", "python3 -c"].iter().any(|p| c.starts_with(p)));
    let with: Vec<PathBuf> = files(&root().join("docs"), &[".md"]).into_iter().filter(|p| read(p).lines().any(prepares)).collect();
    assert!(with.is_empty(), "put these commands into comments, `<!-- run: … -->`: {with:?}");
}

/// What is wrong with the line for readers who want to run the file: a page has at most one, at its end, for a file that its commands run.
fn wrong_try(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().filter(|l| l.contains("Try it:")).collect();
    let line = *lines.first()?;
    if lines.len() > 1 || text.trim_end().lines().last() != Some(line) {
        return Some("more than one `Try it`, or not at the end".into());
    }
    let Some((command, link)) = line.strip_prefix("Try it: `").and_then(|l| l.strip_suffix(')')?.split_once("`, [the whole file](")) else {
        return Some(format!("not of the form \"Try it: `python a.py`, [the whole file](a.py)\": {line}"));
    };
    // `cd folder && python plan.py run/wrong`
    let (folder, call) = command.strip_prefix("cd ").and_then(|c| c.split_once(" && ")).map_or((String::new(), command), |(f, c)| (format!("{f}/"), c));
    let Some(file) = call.strip_prefix("python ").and_then(|c| c.split(' ').next()) else { return Some(format!("no call of python: {line}")) };
    let name = file.rsplit('/').next().unwrap();
    let again = call.replace(file, name);
    let run = commands(&mut parts(text)).iter().any(|(_, s, _)| s.replace(file, name).contains(&again));
    let path = folder + file;
    let there = root().join(&path).exists() && link.trim_start_matches("../") == path;
    (!run || !there).then(|| format!("the page does not run this, or the link is to another file: {line}"))
}

#[test]
fn files_to_try_are_those_of_the_page() {
    let wrong: Vec<String> = files(&root().join("docs"), &[".md"]).iter().filter_map(|p| Some(format!("{}: {}", p.display(), wrong_try(&read(p))?))).collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn what_is_wrong_with_a_try() {
    let (run, folder) = ("<!-- run: cp a . && python small_mlp.py -->\n\n", "crates/frontend/python/examples/small_mlp.py");
    let right = format!("Try it: `python {folder}`, [the whole file](../{folder})\n");
    assert_eq!([format!("{run}{right}"), "no line".into(), "<!-- run: python plan.py run/wrong -->\nTry it: `cd examples/pytorch-bugs/bias && python plan.py run/wrong`, [the whole file](../../examples/pytorch-bugs/bias/plan.py)".into()].map(|t| wrong_try(&t)), [None, None, None]);
    let other = right.replace("[the whole file](../crates/frontend/python/examples/small_mlp.py)", "[the whole file](../crates/frontend/python/examples/mlp.py)");
    for wrong in [right.clone(), format!("{run}{right}{right}"), format!("{run}{right}\nmore"), format!("{run}{other}"), format!("{run}Try it: run the file"), format!("{run}{}", right.replace("small_mlp", "large_mlp"))] {
        assert!(wrong_try(&wrong).is_some(), "{wrong}");
    }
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

fn commands_now() -> Vec<String> {
    common::moonlet(&["--help"]).1.lines().filter_map(|l| l.strip_prefix("  ")?.split(' ').next().map(String::from)).collect()
}

/// A page is about one thing. So many words are enough for that, without code and tables.
const WORDS: usize = 600;

/// The words of a page outside of code blocks and tables. The address of a link is no word.
fn words(text: &str) -> usize {
    let text = without_comments(text);
    let prose = text.split("```").step_by(2).flat_map(str::lines).filter(|l| !l.trim_start().starts_with('|'));
    prose.map(|l| l.split("](").enumerate().map(|(k, part)| if k == 0 { part } else { part.split_once(')').map_or("", |p| p.1) }).collect::<Vec<_>>().join(" ")).map(|l| l.split_whitespace().filter(|w| w.contains(char::is_alphanumeric)).count()).sum()
}

#[test]
fn a_page_is_short() {
    let docs = root().join("docs");
    let long = files(&docs, &[".md"]).into_iter().filter(|p| !p.ends_with("SUMMARY.md") && !is_specification(p)).map(|p| (words(&read(&p)), p)).filter(|(n, _)| *n > WORDS);
    let wrong: Vec<String> = long.map(|(n, p)| format!("{} has {n} words and not at most {WORDS}: make two pages of it", p.strip_prefix(&docs).unwrap().display())).collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn what_counts_as_a_word() {
    assert_eq!(words(r#"# One two

three [four five](a/b.md#c d) - six
```text
no no
```
| no | no |
<!-- run: no
no -->
seven"#), 7);
}

/// The code blocks in Rust, and those without a language.
fn quotes(text: &str) -> Vec<&str> {
    text.split("```").skip(1).step_by(2).filter_map(|b| b.strip_prefix("rust\n").or(b.strip_prefix('\n'))).collect()
}

#[test]
fn quotes_are_in_the_examples() {
    let root = root();
    let sources: String = [root.join("examples"), root.join("crates/moonlet/examples")].iter().flat_map(|d| files(d, &[".rs", ".system.moonlet"])).map(|p| read(&p)).collect();
    let mut wrong = vec![];
    for (path, _) in pages().into_iter().filter(|(p, _)| !is_specification(p) && !["crates", "examples"].iter().any(|d| p.starts_with(root.join(d)))) {
        let text = read(&path);
        let lines = quotes(&text).into_iter().flat_map(str::lines).map(str::trim).filter(|l| *l != "…");
        wrong.extend(lines.filter(|l| !sources.contains(l)).map(|l| format!("{}: in no example: {l}", path.display())));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The words of a line, without brackets, commas and backticks.
fn terms(line: &str) -> Vec<&str> {
    line.split(|c: char| c.is_whitespace() || "(){}[],`".contains(c)).map(|w| w.trim_matches(':')).filter(|w| !w.is_empty()).collect()
}

/// The texts in the class `m`, without the tags in them.
fn quoted(svg: &str) -> Vec<String> {
    let texts = svg.split("<text ").skip(1).map(|t| t.split("</text>").next().unwrap().split_once('>').unwrap());
    let quotes = texts.filter(|(tag, _)| tag.split("class=\"").nth(1).is_some_and(|c| c.split('"').next().unwrap().split(' ').any(|c| c == "m")));
    quotes.map(|(_, t)| t.split('<').map(|p| p.split_once('>').map_or(p, |p| p.1)).collect::<String>().replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")).collect()
}

/// The quotes of a picture that no line of `sources` has. A line needs to have all words of a quote. An axis can stand there without how it is
/// divided: `ffn:16` for `ffn:16/chip`.
fn not_there(svg: &str, sources: &str) -> Vec<String> {
    let lines: Vec<Vec<&str>> = sources.lines().map(terms).collect();
    quoted(svg).into_iter().filter(|q| !lines.iter().any(|l| terms(q).iter().all(|w| l.iter().any(|t| t == w || t.strip_prefix(w).is_some_and(|rest| rest.starts_with('/')))))).collect()
}

/// The picture without its colours. Those for a light and for a dark page may differ in nothing else.
fn without_colours(svg: &str) -> String {
    let mut parts = svg.split('#');
    let first = parts.next().unwrap().to_string();
    parts.fold(first, |all, p| all + "#" + p.get(..6).filter(|c| c.bytes().all(|b| b.is_ascii_hexdigit())).map_or(p, |_| &p[6..]))
}

/// A picture says in its first comment which files its quotes are from. A placement stands also for its plan on the topology named before it, and
/// a `plan.py` for the plan that it makes. The lines of a Python file have their numbers.
#[test]
fn pictures_show_what_the_plans_say() {
    let (root, mut wrong) = (root(), vec![]);
    let pages: String = files(&root.join("docs"), &[".md"]).iter().map(|p| read(p)).collect();
    let readme = read(&root.join("README.md"));
    let pictures = files(&root.join("docs/images"), &[".svg"]);
    assert!(!pictures.is_empty());
    let package = has_package();
    'pictures: for picture in pictures {
        let (svg, name) = (read(&picture), picture.file_name().unwrap().to_str().unwrap().to_string());
        let from = svg.split_once("are those of: ").and_then(|(_, s)| s.split_once(" -->")).unwrap_or_else(|| panic!("{name} does not say where its words are from")).0;
        let (mut sources, mut topology) = (String::new(), None);
        for file in from.split(' ').map(|f| root.join(f)) {
            let text = read(&file);
            sources += &text;
            if file.extension().is_some_and(|e| e == "py") {
                sources.extend(text.lines().enumerate().map(|(k, l)| format!("{} {l}\n", k + 1)));
            }
            if file.ends_with("plan.py") {
                if !package {
                    eprintln!("{name} not compared, python has no moonlet");
                    continue 'pictures;
                }
                let (code, plan, error) = common::output(Command::new("python").args(["-B", "-c", "from plan import plan; print(plan.text)"]).current_dir(file.parent().unwrap()));
                assert_eq!(code, 0, "{error}");
                sources += &plan;
            }
            let name = |end: &str| file.file_name().unwrap().to_str().unwrap().strip_suffix(end).map(String::from);
            topology = name(".topo.moonlet").or(topology);
            if let Some(placement) = name(".place.moonlet") {
                let topology = topology.as_deref().unwrap_or_else(|| panic!("{name}: no topology before {placement}", name = picture.display()));
                let (code, plan, error) = common::moonlet(&["compile", file.parent().unwrap().to_str().unwrap(), "--topo", topology, "--place", &placement, "-o", "-"]);
                assert_eq!(code, 0, "{error}");
                sources += &plan;
            }
        }
        assert!(quoted(&svg).len() > 2, "{name} quotes nothing");
        wrong.extend(not_there(&svg, &sources).into_iter().map(|q| format!("{name}: not in {from}: {q}")));
        if let Some(light) = name.strip_suffix("-dark.svg") {
            assert_eq!(without_colours(&svg), without_colours(&read(&root.join(format!("docs/images/{light}.svg")))), "{name} is another picture than {light}.svg");
        }
        if !pages.contains(&format!("images/{name})")) && !readme.contains(&format!("images/{name}\"")) {
            wrong.push(format!("{name}: on no page"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn what_a_picture_quotes() {
    let svg = r#"<text x="1" class="m mid"><tspan class="b">y.p</tspan> <tspan dy="15">tok:8 ffn:16/chip</tspan></text><text class="mid">free</text><text>x</text>"#;
    assert_eq!(quoted(svg), ["y.p tok:8 ffn:16/chip"]);
    assert!(not_there(svg, "chip:m1: matmul → y.p : {tok:8, ffn:16/chip} f32").is_empty());
    assert!(not_there(&svg.replace("/chip", ""), "y.p : {tok:8, ffn:16/chip}").is_empty());
    assert_eq!(not_there(&svg.replace("16/chip", "1"), "y.p : {tok:8, ffn:16/chip}").len(), 1);
    // another size, a longer number, and words that are on two lines
    for other in ["y.p : {tok:8, ffn:16}", "y.p : {tok:80, ffn:16/chip}", "y.p : {tok:8}\nz : {ffn:16/chip}"] {
        assert_eq!(not_there(svg, other).len(), 1, "{other}");
    }
}

/// When the lines of a plan run, from the JSON of a page for a browser: with speeds in seconds, else in steps.
struct Shown {
    steps: bool,
    /// The text of a line, and from when to when it runs on some devices.
    lines: Vec<(String, Vec<(f64, f64)>)>,
    /// The texts of the lines that compute.
    computes: Vec<String>,
}

impl Shown {
    /// The plans of a page.
    fn all(html: &str) -> Vec<Shown> {
        let json = html.split_once("type=\"application/json\">").unwrap().1.split_once("</script>").unwrap().0;
        let plans: Vec<Value> = serde_json::from_str(json).unwrap();
        let id = Shown::first(&plans);
        plans.iter().map(|p| Shown::new(p, id)).collect()
    }

    /// The clock that a page opens with, by the same rule as in `views.js`: a step is another one in “order only”.
    fn first(plans: &[Value]) -> &'static str {
        let spans = |plan: &Value, id: &str| plan["clocks"].as_array().unwrap().iter().find(|c| c["id"] == id).map(|c| c["spans"].clone());
        let differs = |p: &Value| spans(p, "together").is_some_and(|s| Some(s) != spans(p, "order"));
        if spans(&plans[0], "estimate").is_some() { "estimate" } else if plans.iter().any(differs) { "together" } else { "order" }
    }

    fn new(plan: &Value, id: &str) -> Shown {
        let of = |x: &Value, key: &str| x[key].as_array().unwrap().clone();
        let (lines, clocks) = (of(plan, "lines"), of(plan, "clocks"));
        let clock = clocks.iter().find(|c| c["id"] == id).unwrap_or(&clocks[0]);
        // a page has one name for all states of a value, which is not in the text of the plan
        let short = |k: &Value| plan["values"][k.as_u64().unwrap() as usize]["state"][0].as_str().map_or(String::new(), |s| format!(" {s}"));
        let text = |l: &Value| l["text"].as_str().unwrap().to_string() + &["reads", "makes"].iter().flat_map(|key| l[key].as_array().into_iter().flatten()).map(short).collect::<String>();
        // a span is `[start, end, [devices]]`, and a line has a list of them
        let spans = |all: &Value| all.as_array().unwrap().iter().map(|s| (s[0].as_f64().unwrap(), s[1].as_f64().unwrap())).collect();
        let runs: Vec<_> = lines.iter().map(text).zip(of(clock, "spans").iter().map(spans)).collect();
        assert!(!runs.is_empty() && runs.iter().all(|(_, s): &(_, Vec<_>)| !s.is_empty()), "{clock}");
        Shown {
            steps: clock["id"] == "order" || clock["id"] == "together",
            lines: runs,
            computes: lines.iter().filter(|l| l["does"] == "compute").map(text).collect(),
        }
    }

    /// The lines that run at a moment such as `step 2` or `3.2 µs`.
    fn at(&self, moment: &str) -> Vec<&str> {
        let t = match (moment.strip_prefix("step "), moment.split_once(' ')) {
            (Some(n), _) if self.steps => n.parse::<f64>().unwrap() - 0.5,
            (None, Some((n, unit))) if !self.steps => n.parse::<f64>().unwrap() * [("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)].iter().find(|(u, _)| *u == unit).unwrap().1,
            _ => return vec![],
        };
        self.lines.iter().filter(|(_, spans)| spans.iter().any(|(a, b)| *a <= t && t < *b)).map(|(l, _)| &**l).collect()
    }
}

/// Whether a text in bold is a moment, by the same rule as in `pages.py`.
fn is_moment(bold: &str) -> bool {
    let number = |n: &str| n.split('.').count() <= 2 && n.split('.').all(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    bold.strip_prefix("step ").is_some_and(|n| !n.contains('.') && number(n)) || bold.split_once(' ').is_some_and(|(n, unit)| ["s", "ms", "µs"].contains(&unit) && number(n))
}

/// All that a point has in backticks has to be in a line that runs at one of its moments, and something runs at each of them that the point
/// names. If a point says that somebody waits, a plan computes nothing then.
fn wrong_moments(text: &str, page: &[Shown]) -> Vec<String> {
    let mut wrong = vec![];
    for point in text.split("```").step_by(2).flat_map(str::lines) {
        let moments: Vec<&str> = point.split("**").skip(1).step_by(2).filter(|b| is_moment(b)).collect();
        if moments.is_empty() {
            continue;
        }
        let quotes: Vec<&str> = point.split('`').skip(1).step_by(2).collect();
        let says = |line: &str, quote: &str| { let line = terms(line); terms(quote).iter().all(|w| line.contains(w)) };
        let running: Vec<Vec<&str>> = moments.iter().map(|m| page.iter().flat_map(|p| p.at(m)).collect()).collect();
        wrong.extend(moments.iter().zip(&running).filter(|(_, lines)| !lines.iter().any(|l| quotes.iter().any(|q| says(l, q)))).map(|(m, lines)| format!("at {m}, nothing runs that is named, but {lines:?}: {point}")));
        let waits = |p: &Shown| moments.iter().any(|m| !p.at(m).is_empty() && p.at(m).iter().all(|l| !p.computes.iter().any(|c| c == l)));
        if point.contains(" wait") && !page.iter().any(waits) {
            wrong.push(format!("nobody waits: {point}"));
        }
        wrong.extend(quotes.iter().filter(|q| !running.iter().flatten().any(|l| says(l, q))).map(|q| format!("`{q}` is in no line that runs then: {point}")));
    }
    wrong
}

/// `<!-- page: name.html at step 4 -->` is where the book shows a page that the commands of the document make. That moment, and those in the
/// text after it, are of the page.
#[test]
fn moments_are_those_of_the_pages() {
    let (mut wrong, mut all, package) = (vec![], vec![], has_package());
    for (path, start) in pages() {
        let text = read(&path);
        let shown: Vec<(&str, &str)> = text.split("\n<!-- page: ").skip(1).map(|p| p.split_once(" -->\n").unwrap()).collect();
        if shown.is_empty() || !package && text.lines().any(|l| l.trim_start_matches(HIDDEN).trim_start_matches("$ ").trim_start().starts_with("python ")) {
            continue;
        }
        let dir = folder(&format!("moments-{}", all.len()));
        let mut page = parts(&text);
        let scripts: Vec<String> = commands(&mut page).iter().map(|(_, s, _)| s.to_string()).collect();
        run_in(&dir, &start, &scripts.iter().map(|s| &**s).collect::<Vec<_>>());
        let made = files_made(&dir, ".html");
        for (mark, after) in shown {
            let (name, opens) = mark.split_once(" at ").map_or((mark, None), |(n, at)| (n, Some(at)));
            let file = made.iter().find(|p| p.file_name().unwrap() == name).unwrap_or_else(|| panic!("{}: no command makes {name}", path.display()));
            let plans = Shown::all(&read(file));
            if let Some(at) = opens.filter(|at| !is_moment(at) || plans.iter().all(|p| p.at(at).is_empty())) {
                wrong.push(format!("{}: {name} opens at {at}, when nothing runs", path.display()));
            }
            wrong.extend(wrong_moments(after, &plans).into_iter().map(|w| format!("{}: {w}", path.display())));
            all.push(name.to_string());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let many = all.len();
    all.sort();
    all.dedup();
    assert!(many > 10 && all.len() == many, "each page has a name of its own: {all:?}");
}

/// Whether `python` has the package `moonlet` of this repository, which has a part in Rust. In CI it must have it.
fn has_package() -> bool {
    let o = Command::new("python").args(["-c", "import numpy, moonlet.placement"]).output();
    let has = o.as_ref().is_ok_and(|o| o.status.success());
    assert!(has || std::env::var_os("CI").is_none(), "python cannot import moonlet, and in CI no test may be left out: {o:?}");
    has
}

/// The files that commands made in their folder, which has links to those of the repository.
fn files_made(dir: &Path, end: &str) -> Vec<PathBuf> {
    let (folders, here): (Vec<_>, Vec<_>) = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| !p.is_symlink()).partition(|p| p.is_dir());
    folders.iter().flat_map(|d| files(d, &[end])).chain(here.into_iter().filter(|p| p.to_str().unwrap().ends_with(end))).collect()
}

#[test]
fn what_a_moment_says() {
    let lines = json!([{"text": "chip:m1: matmul x[tok] → y : {tok:8}", "does": "compute"}, {"text": "bus:sd1: send y → z : {tok:8}", "does": "comm"}]);
    let html = |id: &str| {
        let clocks = json!([{"id": id, "spans": [[[0, 1, [0, 1]], [2, 3, [2]]], [[1, 2, [0, 1, 2]]]]}]);
        format!("<script type=\"application/json\">{}</script>", json!([{"lines": lines, "clocks": clocks}]))
    };
    let wrong = |text: &str, id: &str| wrong_moments(text, &Shown::all(&html(id))).len();
    // on some devices the first line runs later
    assert_eq!(["- **step 1**: `chip:m1` makes `y`, `tok:8`", "- **step 3**: `matmul`", "- **step 1** and **step 2**: `chip:m1`, `bus:sd1`", "**bold** and `other`"].map(|t| wrong(t, "order")), [0; 4]);
    assert_eq!(["- **step 2**: `chip:m1`", "- **step 1**: `chip:m1` makes `z`", "- **step 4**: nothing"].map(|t| wrong(t, "order")), [2, 1, 1]);
    assert_eq!(["- **step 2**: `bus:sd1`, and the chips wait", "- **step 1**: `chip:m1`, and the others wait"].map(|t| wrong(t, "order")), [0, 1]);
    let named = json!([{"values": [{}, {"state": ["z", true]}], "lines": [{"text": "x → z.p", "does": "compute", "reads": [0], "makes": [1]}], "clocks": [{"id": "order", "spans": [[[0, 1, [0]]]]}]}]);
    let named = Shown::all(&format!("<script type=\"application/json\">{named}</script>"));
    assert_eq!(["`x` and `z`", "`z.p`", "`z.s`"].map(|t| wrong_moments(&format!("- **step 1**: {t}"), &named).len()), [0, 0, 2]);
    let both = |together: Value| {
        let clocks = json!([{"id": "order", "spans": [[[0, 1, [0]]], [[1, 2, [0]]]]}, {"id": "together", "spans": together}]);
        wrong_moments("- **step 1**: `chip:m1` and `bus:sd1`", &Shown::all(&format!("<script type=\"application/json\">{}</script>", json!([{"lines": lines, "clocks": clocks}])))).len()
    };
    assert_eq!((both(json!([[[0, 1, [0]]], [[0, 1, [0]]]])), both(json!([[[0, 1, [0]]], [[1, 2, [0]]]]))), (0, 1));
    // a time on a page that has only steps, and the other way round
    assert_eq!((wrong("- **0.5 s**: `chip:m1`", "estimate"), wrong("- **1200 ms**: `bus:sd1`", "estimate")), (0, 0));
    assert!(wrong("- **0.5 s**: `chip:m1`", "order") > 0 && wrong("- **step 1**: `chip:m1`", "estimate") > 0);
    assert!(["step 2", "3.2 µs", "12 ms"].iter().all(|m| is_moment(m)) && !["step", "2 steps", "step 1.5", "3. ms", "Overlap", "one s"].iter().any(|m| is_moment(m)));
}

fn without_blocks(text: &str) -> String {
    without_comments(text).split("```").step_by(2).collect()
}

/// The parts after `#` that a link to this page can have, as GitHub and mdbook make them from the headings.
fn anchors(page: &str) -> Vec<String> {
    let anchor = |heading: &str| {
        let kept = heading.trim_start_matches('#').trim().to_lowercase();
        kept.chars().filter(|c| c.is_alphanumeric() || " -_".contains(*c)).map(|c| if c == ' ' { '-' } else { c }).collect()
    };
    without_blocks(page).lines().filter(|l| l.starts_with('#')).map(anchor).collect()
}

#[test]
fn code_in_a_heading_is_part_of_its_link() {
    let page = r#"# Why there is an `all_reduce`

```
# a comment
```

## What `ops=` takes
"#;
    assert_eq!(anchors(page), ["why-there-is-an-all_reduce", "what-ops-takes"]);
}

#[test]
fn links_lead_somewhere() {
    // code in a line can look like a link
    let prose = |p: &Path| without_blocks(&read(p)).split('`').step_by(2).collect::<String>();
    let mut wrong = vec![];
    for page in files(&root(), &[".md"]) {
        for link in prose(&page).split("](").skip(1).map(|l| l.split(')').next().unwrap()).filter(|l| !l.contains("://")) {
            let (file, part) = link.split_once('#').unwrap_or((link, ""));
            let to = if file.is_empty() { page.clone() } else { page.parent().unwrap().join(file) };
            if !to.exists() || !part.is_empty() && !anchors(&read(&to)).iter().any(|a| a == part) {
                wrong.push(format!("{}: {link}", page.display()));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The commands of the Llama example that need PyTorch, which are in ```` ```bash ````: those that make its files again, and those for CI.
#[test]
fn pytorch_runs_the_llama_example() {
    if !has_package() || !python_has("torch, numpy, pytest") {
        eprintln!("not run, python has no PyTorch, no pytest or no moonlet");
        return;
    }
    let root = root();
    let example = root.join("examples/llama-mlp");
    let bash = |p: &str| read(&root.join(p)).split("```bash\n").skip(1).map(|b| b.split("```").next().unwrap().to_string()).collect::<Vec<_>>();
    let (again, page, function) = (bash("examples/llama-mlp/README.md"), [bash("docs/pytorch/record.md"), bash("docs/pytorch/ci.md")].concat(), bash("docs/pytorch/function.md"));
    assert_eq!((again.len(), page.len(), function.len()), (1, 3, 1));

    let dir = folder("docs-pytorch");
    for f in ["examples", "skills"] {
        std::os::unix::fs::symlink(root.join(f), dir.join(f)).unwrap();
    }
    // each command has to succeed, which a page need not say
    let script = format!("set -e\n{}\n{}\necho pages:\n{}", function[0], again[0], page.join("\n"));
    let path = format!("{}:{}", Path::new(MOONLET).parent().unwrap().display(), std::env::var("PATH").unwrap());
    let mut shell = Command::new("bash");
    shell.args(["-c", &script]).current_dir(&dir).env("PATH", path);
    shell.env("PYTHONDONTWRITEBYTECODE", "1").env("CUDA_VISIBLE_DEVICES", "").env("TMPDIR", env!("CARGO_TARGET_TMPDIR"));
    let (code, said, error) = common::output(&mut shell);
    assert_eq!(code, 0, "{said}{error}");

    // what the pages say of the three runs, of the program that compares itself, and of the test
    let (first, last) = said.split_once("pages:\n").unwrap();
    let results: Vec<&str> = first.lines().filter(|l| l.starts_with("as the whole module:")).collect();
    let shown: Vec<&str> = again[0].lines().filter_map(|l| l.split_once("# ")).map(|(_, says)| says).collect();
    assert_eq!(results, shown);
    assert!(first.contains("the same as the module, for 3 seeds\n") && last.contains("\nmatches\n") && last.contains("1 passed"), "{said}");
    // the dry runs, whose output is in the block after each command
    let dry = read(&root.join("docs/pytorch/dry-run.md"));
    let blocks: Vec<&str> = dry.split("```bash\n").skip(1).collect();
    assert_eq!(blocks.len(), 2);
    for block in blocks {
        let (command, rest) = block.split_once("```\n\n```text").unwrap();
        let shown = rest.split_once('\n').unwrap().1.split("```").next().unwrap();
        let mut shell = Command::new("bash");
        shell.args(["-c", &format!("exec 2>&1\n{command}")]).current_dir(dir.join("my-mlp")).env("PYTHONDONTWRITEBYTECODE", "1");
        assert_eq!(common::output(&mut shell).1, shown, "{command}");
    }
    // the recordings in the repository are those of today's program, besides the version of PyTorch in the second line
    let steady = |p: PathBuf| read(&p).lines().enumerate().filter(|(k, _)| *k != 1).map(|(_, l)| l.to_string() + "\n").collect::<String>();
    for log in files(&example.join("run"), &[".rec"]) {
        let new = dir.join("my-mlp").join(log.strip_prefix(&example).unwrap());
        assert_eq!(steady(new), steady(log.clone()), "{} is old: make it again as its README says", log.display());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `# layer.py:7` in a program is there for readers, who see only a part of the file.
#[test]
fn programs_name_their_own_lines() {
    let mut found = 0;
    for path in files(&root().join("examples/pytorch-bugs"), &[".py"]) {
        let name = path.file_name().unwrap().to_str().unwrap();
        for (k, line) in read(&path).lines().enumerate() {
            if let Some((_, said)) = line.split_once(&format!("# {name}:")) {
                assert_eq!(said, (k + 1).to_string(), "{}", path.display());
                found += 1;
            }
        }
    }
    assert!(found > 0);
}

/// What is shown in Python must be in a file of the examples, or in what the page runs: its commands, and the files that they make.
fn python_not_run(text: &str, ran: &str) -> Vec<String> {
    let shown = text.split("```python\n").skip(1).map(|p| p.split("```").next().unwrap().trim_end());
    shown.filter(|s| !ran.contains(s)).map(String::from).collect()
}

fn python_of_the_examples() -> String {
    let folders = ["examples/llama-mlp", "examples/pytorch-bugs", "examples/decayed-sum", "crates/frontend/python/examples"];
    folders.iter().flat_map(|d| files(&root().join(d), &[".py"])).map(|p| read(&p)).collect()
}

#[test]
fn python_that_nothing_runs() {
    let page = r#"```python
a = 1
```
text
```python
b = 2
```
"#;
    assert_eq!(python_not_run(page, "a = 1\nb = 3\n"), ["b = 2"]);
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

/// Whether the command says that it is gone. It is called with `--help`, so that it never does anything else than print.
fn gone(call: &[String]) -> bool {
    let args: Vec<&str> = call.iter().map(|a| a.as_str()).chain(["--help"]).collect();
    common::moonlet(&args).2.contains(" any more. Use ")
}

/// Looks in documents, comments, messages, the skill, the examples and CI.
#[test]
fn nobody_names_a_command_that_is_gone() {
    let (root, mut asked, mut wrong) = (root(), std::collections::BTreeMap::new(), vec![]);
    let ends = [".md", ".rs", ".py", ".pyi", ".toml", ".yml", ".txt"];
    let now = commands_now();
    let all = [files(&root, &ends), files(&root.join(".github"), &ends)].concat();
    assert!(all.len() > 500 && now.contains(&"compile".to_string()), "{} files, {now:?}", all.len());
    for file in all {
        let name = file.strip_prefix(&root).unwrap().to_str().unwrap().to_string();
        // these say what is there instead, or test that
        if ["crates/tools/src/command/mod.rs", "crates/tools/tests/help.rs", "crates/tools/tests/docs.rs"].contains(&name.as_str()) {
            continue;
        }
        for (k, line) in read(&file).lines().enumerate() {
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
