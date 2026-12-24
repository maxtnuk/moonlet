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
    all.extend(["crates/tools", "examples/reported-bugs", "examples/linear-attention", "examples/llama-mlp", "examples/moe"].map(|c| (root.join(c).join("README.md"), root.clone())));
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
        None if script.starts_with("moonlet time ") => l.split_whitespace().take(3).collect::<Vec<_>>().join(" ").replace(|c: char| c.is_ascii_digit(), ""),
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
    let (again, page) = (bash("examples/llama-mlp/README.md"), bash("docs/pytorch.md"));
    assert_eq!((again.len(), page.len()), (1, 2));

    let dir = folder("docs-pytorch");
    for f in ["examples", "skills"] {
        std::os::unix::fs::symlink(root.join(f), dir.join(f)).unwrap();
    }
    // moonlet.torch of the repository, without the compiled part that `import moonlet` needs
    std::fs::create_dir_all(dir.join("python/moonlet")).unwrap();
    std::fs::write(dir.join("python/moonlet/__init__.py"), format!("__path__ = [{:?}]\n", root.join("crates/frontend/python/src/moonlet"))).unwrap();
    // each command has to succeed, which a page need not say
    let script = format!("set -e\n{}\necho follow:\n{}\n{}", again[0], page[0], page[1]);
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
fn python_of_the_llama_example() {
    let folder = root().join("examples/llama-mlp");
    let sources: String = files(&folder, &[".py"]).iter().map(|p| read(p)).collect();
    let pages = [root().join("docs/pytorch.md"), root().join("README.md")].map(|p| read(&p));
    let shown: Vec<&str> = pages.iter().flat_map(|p| p.split("```python\n").skip(1)).map(|p| p.split("```").next().unwrap()).collect();
    assert_eq!(shown.len(), 4);
    shown.iter().for_each(|s| assert!(sources.contains(s), "in no file:\n{s}"));
}

/// The version of Rust is written in several places, because `cargo`, `rustup` and people each read another one.
#[test]
fn one_version_of_rust() {
    let version = env!("CARGO_PKG_RUST_VERSION");
    let root = root();
    let mut places = vec![(root.join("rust-toolchain.toml"), format!("channel = \"{version}\""))];
    places.extend(files(&root.join("examples"), &["Cargo.toml"]).into_iter().map(|p| (p, format!("rust-version = \"{version}\""))));
    places.extend(["README.md", "crates/frontend/python/README.md"].map(|p| (root.join(p), format!("[Rust](https://rustup.rs) {version} "))));
    for (file, says) in places {
        assert!(read(&file).contains(&says), "{} must say: {says}", file.display());
    }
}
