use super::like;
use crate::error::Error;
use crate::show;
use crate::text::{and, code};
use crate::trial::Inputs;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct Opt {
    pub name: &'static str,
    /// The name of the value in the usage.
    pub value: Option<&'static str>,
    pub about: &'static str,
    /// It can be given several times.
    pub many: bool,
    /// The option is only for processes that `moonlet` starts itself.
    pub hidden: bool,
}

impl Opt {
    pub const fn flag(name: &'static str, about: &'static str) -> Opt {
        Opt { name, value: None, about, many: false, hidden: false }
    }
    pub const fn value(name: &'static str, value: &'static str, about: &'static str) -> Opt {
        Opt { value: Some(value), ..Opt::flag(name, about) }
    }
    pub const fn many(self) -> Opt {
        Opt { many: true, ..self }
    }
    pub const fn hidden(name: &'static str) -> Opt {
        Opt { hidden: true, ..Opt::value(name, "", "") }
    }
}

#[derive(Debug, Default, Clone)]
pub struct Args {
    pub named: BTreeMap<String, String>,
    flags: Vec<String>,
    many: BTreeMap<String, Vec<String>>,
    rest: Vec<String>,
    /// Everything in the order in which it was given.
    pub words: Vec<Word>,
}

/// An option with what comes after it, or something without an option.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub option: Option<String>,
    pub value: Option<String>,
}

fn usage(why: impl Into<String>) -> Error {
    Error::Usage { why: why.into() }
}

fn no_option(option: String, options: &[Opt]) -> Error {
    let names: Vec<_> = options.iter().filter(|o| !o.hidden).map(|o| o.name).collect();
    let help = match option.split_once('=') {
        Some((name, value)) if names.contains(&name) => format!("write a space and no `=`: `{name} {value}`"),
        _ => match like(&option, &names) {
            Some(n) => format!("did you mean `{n}`?"),
            None if names.is_empty() => "this command has no options".to_string(),
            None => format!("there is {}", and(names.into_iter().map(code))),
        },
    };
    Error::NoOption { option, help }
}

impl Args {
    pub fn read(given: impl IntoIterator<Item = String>, options: &[Opt]) -> Result<Args, Error> {
        let mut a = Args::default();
        let mut it = given.into_iter();
        while let Some(x) = it.next() {
            if !x.starts_with('-') {
                a.words.push(Word { option: None, value: Some(x.clone()) });
                a.rest.push(x);
                continue;
            }
            let Some(o) = options.iter().find(|o| o.name == x) else { return Err(no_option(x, options)) };
            let Some(what) = o.value else {
                if a.has(&x) {
                    return Err(usage(format!("`{x}` is there twice")));
                }
                a.words.push(Word { option: Some(x.clone()), value: None });
                a.flags.push(x);
                continue;
            };
            let v = it.next().ok_or_else(|| usage(format!("`{x}` needs `<{what}>` after it")))?;
            a.words.push(Word { option: Some(x.clone()), value: Some(v.clone()) });
            if o.many {
                a.many.entry(x).or_default().push(v);
            } else if a.named.insert(x.clone(), v).is_some() {
                return Err(usage(format!("`{x}` is there twice")));
            }
        }
        Ok(a)
    }

    /// `None` too if the option was given several times.
    pub fn get(&self, option: &str) -> Option<&str> {
        self.named.get(option).or(if let [one] = self.all(option) { Some(one) } else { None }).map(|v| v.as_str())
    }

    /// For number `k` of several things: of these options only what was given for it. What was given once is for all of them.
    /// `--topo a --topo b --place p` for number 1 of `--topo` and `--place`: `--topo b --place p`.
    pub fn number(&self, options: &[&str], k: usize) -> Args {
        let mut a = self.clone();
        for o in options.iter().filter(|o| self.all(o).len() > 1) {
            a.many.insert(o.to_string(), self.all(o).get(k).cloned().into_iter().collect());
            let mut n = 0..;
            a.words.retain(|w| w.option.as_deref() != Some(*o) || n.next() == Some(k));
        }
        a
    }

    pub fn need(&self, option: &str) -> Result<&str, Error> {
        self.get(option).ok_or_else(|| usage(format!("`{option}` is missing")))
    }

    pub fn has(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }

    /// For an option that can be given several times.
    pub fn all(&self, option: &str) -> &[String] {
        self.many.get(option).map_or(&[], |v| v)
    }

    pub fn given(&self, option: &str) -> bool {
        self.named.contains_key(option) || self.many.contains_key(option) || self.has(option)
    }

    /// What was given without an option, one for each of `what`.
    pub fn files<const N: usize>(&self, what: [&str; N]) -> Result<[&str; N], Error> {
        if let Some(more) = self.rest.get(N) {
            return Err(usage(format!("`{more}` is too much")));
        }
        if let Some(missing) = what.get(self.rest.len()) {
            return Err(usage(format!("`<{missing}>` is missing")));
        }
        Ok(std::array::from_fn(|k| self.rest[k].as_str()))
    }

    /// One file, and `second` if it was given.
    pub fn file_and(&self, file: &str, second: &str) -> Result<(&str, Option<&str>), Error> {
        if self.rest.len() > 1 { self.files([file, second]).map(|[f, s]| (f, Some(s))) } else { self.files([file]).map(|[f]| (f, None)) }
    }

    pub fn options(&self) -> impl Iterator<Item = &str> {
        self.named.keys().chain(self.many.keys()).chain(&self.flags).map(|o| o.as_str())
    }

    /// Any number of files, but at least one.
    pub fn some(&self, what: &str) -> Result<&[String], Error> {
        if self.rest.is_empty() { Err(usage(format!("`<{what}>` is missing"))) } else { Ok(&self.rest) }
    }

    /// How wide a text for people may be.
    pub fn width(&self) -> Result<usize, Error> {
        self.get("--width").map_or(Ok(show::WIDTH), |n| n.parse().map_err(|_| Error::Width { given: n.to_string() }))
    }

    pub fn inputs(&self) -> Result<Inputs, Error> {
        match (self.get("--inputs"), self.get("--random")) {
            (Some(folder), None) => Ok(Inputs::Folder(folder.into())),
            (None, Some(s)) => Inputs::seeds(s),
            (None, None) => Err(usage("the inputs are missing: `--inputs` or `--random`")),
            (Some(_), Some(_)) => Err(usage("`--inputs` and `--random` do not go together")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const ALL: [Opt; 3] = [Opt::value("-o", "file", ""), Opt::flag("--loops", ""), Opt::value("--assume", "instruction", "").many()];

    #[test_case("a -o b --loops" => "a Some(\"b\") true []"; "in any order")]
    #[test_case("--assume x a --assume y" => "a None false [\"x\", \"y\"]"; "several times")]
    #[test_case("-o -x a" => "a Some(\"-x\") false []"; "a value can begin like an option")]
    #[test_case("a --what" => "there is no option `--what`\n  help: there is `-o`, `--loops` and `--assume`"; "unknown")]
    #[test_case("a --lops" => "there is no option `--lops`\n  help: did you mean `--loops`?"; "a letter is missing")]
    #[test_case("a --assume=x" => "there is no option `--assume=x`\n  help: write a space and no `=`: `--assume x`"; "with a sign between")]
    #[test_case("a -o" => "`-o` needs `<file>` after it"; "without its value")]
    #[test_case("a -o b -o c" => "`-o` is there twice"; "twice")]
    #[test_case("a --loops --loops" => "`--loops` is there twice"; "twice, without a value")]
    #[test_case("--loops" => "`<placement>` is missing"; "no file")]
    #[test_case("a b" => "`b` is too much"; "two files")]
    fn what_was_given(text: &str) -> String {
        let read = || {
            let a = Args::read(text.split(' ').map(String::from), &ALL)?;
            let [file] = a.files(["placement"])?;
            Ok::<_, Error>(format!("{file} {:?} {} {:?}", a.get("-o"), a.has("--loops"), a.all("--assume")))
        };
        read().unwrap_or_else(|e| e.to_string())
    }

    /// What was given once is for all, and `get` has it too.
    #[test_case("--assume x --assume y -o b", 0 => "Some(\"x\") Some(\"b\")"; "the first")]
    #[test_case("--assume x --assume y -o b", 1 => "Some(\"y\") Some(\"b\")"; "the second")]
    #[test_case("--assume x", 1 => "Some(\"x\") None"; "once for all")]
    #[test_case("--loops", 0 => "None None"; "not at all")]
    fn one_of_several(text: &str, k: usize) -> String {
        let a = Args::read(text.split(' ').map(String::from), &ALL).unwrap().number(&["--assume"], k);
        format!("{:?} {:?}", a.get("--assume"), a.get("-o"))
    }
}
