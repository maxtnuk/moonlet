//! The commands. Each is a [`Command`] in the table [`GROUPS`], from which the help is made.

use crate::error::Error;
pub use args::{Args, Opt, Word};
pub use kind::Kind;
use crate::text::{and, code};
use moonlet::{counted, near, System};
use std::fmt::Write;
use std::process::ExitCode;

mod args;
mod check;
mod compile;
mod folder;
mod follow;
mod kind;
mod page;
mod run;
mod same;
mod show;

trait Command: Sync {
    fn name(&self) -> &'static str;
    /// What the command does, in one line.
    fn about(&self) -> &'static str;
    /// The ways to call it, without `moonlet` and the name.
    fn usage(&self) -> &'static [&'static str];
    fn options(&self) -> &'static [Opt] {
        &[]
    }
    /// What else to know, such as the exit code.
    fn more(&self) -> &'static str {
        ""
    }
    /// `true` if the exit code is 0; it is 1 otherwise, and 2 for an error.
    fn run(&self, args: &Args) -> Result<bool, Error>;
}

/// First the commands that most people need, then those that only another runtime needs.
const GROUPS: [(&str, &[&dyn Command]); 2] = [
    ("", &[&compile::Compile, &check::Check, &show::Show, &same::Same, &follow::Follow, &run::Run]),
    ("to take a plan to another runtime:", &[&folder::Split, &folder::Build]),
];

fn all() -> impl Iterator<Item = &'static dyn Command> {
    GROUPS.into_iter().flat_map(|(_, commands)| commands.iter().copied())
}

/// Commands and options that there were once: the name, the option, and what does the same now.
const GONE: [(&str, Option<&str>, &str); 7] = [
    ("why", None, "moonlet show <plan> <instruction>"),
    ("topo", None, "moonlet show <topology>, or moonlet check"),
    ("logical", None, "moonlet show <model>, or moonlet check; for --format, moonlet show <model> --text"),
    ("join", None, "moonlet show <folder> --text"),
    ("compare", None, "moonlet same <reference plan> <changed plan> --random 1"),
    ("time", None, "moonlet run <plan or folder> --times"),
    ("compile", Some("--check"), "moonlet show <placement>, or moonlet check"),
];

const HELP: [&str; 3] = ["--help", "-h", "help"];
const VERSION: [&str; 2] = ["--version", "-V"];

/// What to write in place of a command that there is not.
fn instead(name: &str) -> String {
    let names: Vec<_> = all().map(|c| c.name()).collect();
    match like(name, &[&names[..], &[HELP[0], VERSION[0]]].concat()) {
        Some(n) => format!("did you mean `{n}`?"),
        None => format!("there is {}. `moonlet --help` says what each does", and(names.into_iter().map(code))),
    }
}

/// The name that was meant by `given`: `--topo` for `--topology`, and also for `-topo`. `None` if nothing is like it.
fn like<'a>(given: &str, names: &[&'a str]) -> Option<&'a str> {
    let bare = |s: &'a str| s.trim_start_matches('-');
    let word = given.trim_start_matches('-');
    // one letter is the start of too many
    let begins = |a: &str, b: &str| b.len() > 1 && a.starts_with(b);
    let mut long = names.iter().copied().filter(|n| begins(bare(n), word) || begins(word, bare(n)));
    let found = match (long.next(), long.next()) {
        (Some(only), None) => Some(bare(only)),
        _ => near(word, names.iter().copied().map(bare)),
    }?;
    names.iter().copied().find(|n| bare(n) == found)
}

pub fn main(args: Vec<String>) -> ExitCode {
    let mut args = args.into_iter();
    let Some(mut name) = args.next() else {
        eprintln!("{}", commands());
        return ExitCode::from(2);
    };
    if VERSION.contains(&name.as_str()) {
        println!("moonlet {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let mut args: Vec<String> = args.collect();
    // `moonlet help show` is `moonlet show --help`
    if HELP.contains(&name.as_str()) {
        let Some(of) = args.first().filter(|a| !HELP.contains(&a.as_str())) else {
            println!("{}", commands());
            return ExitCode::SUCCESS;
        };
        name = of.clone();
        args[0] = HELP[0].to_string();
    }
    if let Some((_, option, now)) = GONE.iter().find(|g| g.0 == name && g.1.is_none_or(|o| args.iter().any(|a| a == o))) {
        eprintln!("there is no moonlet {name}{} any more. Use {now}", option.map_or(String::new(), |o| format!(" {o}")));
        return ExitCode::from(2);
    }
    let Some(c) = all().find(|c| c.name() == name) else {
        eprintln!("there is no command `{name}`\n  help: {}", instead(&name));
        return ExitCode::from(2);
    };
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", help(c));
        return ExitCode::SUCCESS;
    }
    match Args::read(args, c.options()).and_then(|a| c.run(&a)) {
        Ok(clean) => ExitCode::from(!clean as u8),
        Err(e) => {
            eprintln!("{e}");
            if matches!(e, Error::Usage { .. }) {
                eprintln!("\n{}", usage(c));
            }
            // mistakes are in what a file says, all other errors in how the command was called or in the files themselves
            ExitCode::from(if matches!(e, Error::Mistakes { .. }) { 1 } else { 2 })
        }
    }
}

fn commands() -> String {
    let wide = all().map(|c| c.name().len()).max().unwrap_or(0);
    let mut s = String::from("usage: moonlet <command> …\n");
    for (title, commands) in GROUPS {
        s += &if title.is_empty() { "\n".to_string() } else { format!("\n{title}\n") };
        table(&mut s, commands.iter().map(|c| (format!("{:<wide$}", c.name()), c.about())));
    }
    s + "\nmoonlet <command> --help says how to call it, and moonlet --version which version this is. A plan is a file `.system.moonlet`.\nThe exit code is 1 if a rule is broken or a text cannot be read, and 2 for wrong usage or file errors."
}

fn usage(c: &dyn Command) -> String {
    c.usage().iter().fold("usage:".to_string(), |s, u| s + &format!("\n  moonlet {} {u}", c.name()))
}

fn help(c: &dyn Command) -> String {
    let mut s = format!("moonlet {}: {}\n\n{}\n", c.name(), c.about(), usage(c));
    let shown = || c.options().iter().filter(|o| !o.hidden);
    if shown().next().is_some() {
        s.push('\n');
        table(&mut s, shown().map(|o| (o.value.map_or(o.name.to_string(), |v| format!("{} <{v}>", o.name)), o.about)));
    }
    if !c.more().is_empty() {
        s += &format!("\n{}\n", c.more());
    }
    s.trim_end().to_string()
}

fn table<'a>(s: &mut String, rows: impl Iterator<Item = (String, &'a str)>) {
    let rows: Vec<_> = rows.collect();
    let w = rows.iter().map(|r| r.0.chars().count()).max().unwrap_or(0);
    rows.iter().for_each(|(a, b)| {
        let _ = writeln!(s, "  {a:<w$}  {b}");
    });
}

/// Whether the system has no violations. If it has some, nobody can say what it computes, and that is printed.
fn sound(file: &str, system: &System) -> Result<bool, Error> {
    let broken = system.verify()?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {}, so its types say nothing. The first is {first}", counted(broken.len(), "violation"));
    }
    Ok(broken.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use test_case::test_case;

    /// What the usage says and what is read are written apart, so they are compared. An option in the usage stands with its value.
    #[test]
    fn the_usage_has_all_options() {
        for c in all() {
            let text = c.usage().join(" ; ").replace(['[', '('], " ").replace([']', ')', '|'], " ; ");
            let words: Vec<&str> = text.split_whitespace().collect();
            let in_usage: BTreeSet<&str> = words.iter().copied().filter(|w| w.starts_with('-')).collect();
            let read: BTreeSet<&str> = c.options().iter().filter(|o| !o.hidden).map(|o| o.name).collect();
            assert_eq!(in_usage, read, "{}", c.name());
            for (k, w) in words.iter().enumerate().filter(|(_, w)| w.starts_with('-')) {
                let takes = c.options().iter().find(|o| o.name == *w).unwrap().value.is_some();
                assert_eq!(takes, words.get(k + 1).is_some_and(|n| n.starts_with('<')), "{} {w}", c.name());
            }
        }
    }

    #[test]
    fn every_command_has_a_name_of_its_own() {
        assert_eq!(all().map(|c| c.name()).collect::<BTreeSet<_>>().len(), all().count());
    }

    #[test_case("--topology" => Some("--topo"); "longer")]
    #[test_case("--rand" => Some("--random"); "shorter")]
    #[test_case("--plcae" => Some("--place"); "two letters exchanged")]
    #[test_case("-topo" => Some("--topo"); "one sign too few")]
    #[test_case("--o" => Some("-o"); "one sign too many")]
    #[test_case("--re" => None; "the start of two")]
    #[test_case("--p" => None; "one letter")]
    #[test_case("--what" => None; "nothing is like it")]
    fn a_name_like_it(given: &str) -> Option<&'static str> {
        like(given, &["--topo", "--place", "-o", "--random", "--results", "--repeat"])
    }

    #[test_case("a:4" => true; "the types fit")]
    #[test_case("a:5" => false; "a type is wrong")]
    fn a_sound_system(ty: &str) -> bool {
        let text = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{a:4}} f32 ^
  chip:e1: silu x[a] → y : {{{ty}}} f32 ^  after(chip:ld1)
  return y
"#);
        sound("x", &System::parse("x", &text).unwrap()).unwrap()
    }
}
