//! The commands. Each is a [`Command`] in the table [`GROUPS`]; the help, and what `moonlet` can do, is made of that.

use crate::error::Error;
pub use args::{Args, Opt, Word};
pub use kind::Kind;
use moonlet::System;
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

/// A command of `moonlet`.
trait Command: Sync {
    fn name(&self) -> &'static str;
    /// What it does, in one line.
    fn about(&self) -> &'static str;
    /// Every way to call it, without `moonlet` and its name.
    fn usage(&self) -> &'static [&'static str];
    fn options(&self) -> &'static [Opt] {
        &[]
    }
    /// What else to know, such as the exit code.
    fn more(&self) -> &'static str {
        ""
    }
    /// Does the work and prints the answer. `true` if the exit code is 0; it is 1 otherwise, and 2 for an error.
    fn run(&self, args: &Args) -> Result<bool, Error>;
}

/// The commands, as they are listed: what most people need, and what only another runtime does.
const GROUPS: [(&str, &[&dyn Command]); 2] = [
    ("", &[&compile::Compile, &check::Check, &show::Show, &same::Same, &follow::Follow, &run::Run]),
    ("to take a plan to another runtime:", &[&folder::Split, &folder::Build]),
];

fn all() -> impl Iterator<Item = &'static dyn Command> {
    GROUPS.into_iter().flat_map(|(_, commands)| commands.iter().copied())
}

/// Commands and options that there were once, and what does the same now.
const GONE: [(&str, Option<&str>, &str); 7] = [
    ("why", None, "moonlet show <plan> <instruction>"),
    ("topo", None, "moonlet show <topology>, or moonlet check"),
    ("logical", None, "moonlet show <model>, or moonlet check; for --format, moonlet show <model> --text"),
    ("join", None, "moonlet show <folder> --text"),
    ("compare", None, "moonlet same <reference plan> <changed plan> --random 1"),
    ("time", None, "moonlet run <plan or folder> --times"),
    ("compile", Some("--check"), "moonlet show <placement>, or moonlet check"),
];

/// Does what these arguments say.
pub fn main(args: Vec<String>) -> ExitCode {
    let mut args = args.into_iter();
    let wrong = |why: &str| {
        eprintln!("{why}{}", commands());
        ExitCode::from(2)
    };
    let Some(name) = args.next() else { return wrong("") };
    if ["--help", "-h", "help"].contains(&name.as_str()) {
        println!("{}", commands());
        return ExitCode::SUCCESS;
    }
    let args: Vec<String> = args.collect();
    if let Some((_, option, now)) = GONE.iter().find(|g| g.0 == name && g.1.is_none_or(|o| args.iter().any(|a| a == o))) {
        eprintln!("there is no moonlet {name}{} any more. Use {now}", option.map_or(String::new(), |o| format!(" {o}")));
        return ExitCode::from(2);
    }
    let Some(c) = all().find(|c| c.name() == name) else { return wrong(&format!("there is no command {name}\n\n")) };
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

/// All commands, with a line about each.
fn commands() -> String {
    let wide = all().map(|c| c.name().len()).max().unwrap_or(0);
    let mut s = String::from("usage: moonlet <command> …\n");
    for (title, commands) in GROUPS {
        s += &if title.is_empty() { "\n".to_string() } else { format!("\n{title}\n") };
        table(&mut s, commands.iter().map(|c| (format!("{:<wide$}", c.name()), c.about())));
    }
    s + "\nmoonlet <command> --help says how to call it. A plan is a file `.system.moonlet`.\nThe exit code is 1 if a rule is broken or a text cannot be read, and 2 for wrong usage or file errors."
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

/// Whether a system keeps the rules. If not, nobody can say what it computes, and that is printed.
fn sound(file: &str, system: &System) -> Result<bool, Error> {
    let broken = system.verify()?.violations;
    if let Some(first) = broken.first() {
        println!("unclear\n{file}: {} violations, so its types say nothing. The first is {first}", broken.len());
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

    #[test_case("a:4" => true; "the types fit")]
    #[test_case("a:5" => false; "a type is wrong")]
    fn a_sound_system(ty: &str) -> bool {
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{a:4}} f32 ^\n  chip:e1: silu x[a] → y : {{{ty}}} f32 ^  after(chip:ld1)\n  return y\n");
        sound("x", &System::parse("x", &text).unwrap()).unwrap()
    }
}
