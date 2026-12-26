//! A command as it was typed, so that a message can give it back with the files that were meant.

use crate::command::{Args, Word};

pub const TOPOLOGY: &str = "--topo";
pub const PLACEMENT: &str = "--place";
/// Before the files, in a command that takes something else first.
pub const FROM: &str = "--from";

pub struct Call<'a> {
    pub command: &'static str,
    pub args: &'a Args,
    /// One folder, or the files.
    pub paths: Vec<&'a str>,
}

/// What to give for the three files: a folder with the names in it that have to be said, or the files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Way {
    pub paths: Vec<String>,
    pub topology: Option<String>,
    pub placement: Option<String>,
}

impl Call<'_> {
    /// The same command with `-o <file>`, so that it writes there.
    pub fn into(&self, file: &str) -> String {
        let mut words = vec!["moonlet", self.command];
        for w in self.args.words.iter().filter(|w| w.option.as_deref() != Some("-o")) {
            words.extend(w.option.iter().chain(&w.value).map(|x| x.as_str()));
        }
        words.extend(["-o", file]);
        words.into_iter().map(quoted).collect::<Vec<_>>().join(" ")
    }

    pub fn again(&self) -> String {
        let words = self.args.words.iter().flat_map(|w| w.option.iter().chain(&w.value).map(|x| x.as_str()));
        ["moonlet", self.command].into_iter().chain(words).map(quoted).collect::<Vec<_>>().join(" ")
    }

    pub fn compile(&self, file: &str) -> String {
        let names = [TOPOLOGY, PLACEMENT].into_iter().filter_map(|option| Some([option, self.args.get(option)?])).flatten();
        ["moonlet", "compile"].into_iter().chain(self.paths.iter().copied()).chain(names).chain(["-o", file]).map(quoted).collect::<Vec<_>>().join(" ")
    }

    /// `moonlet compile --loops d -o x` with the folder `n` and the topology `t`: `moonlet compile --loops n --topo t -o x`.
    pub fn with(&self, way: &Way) -> String {
        let from = self.args.given(FROM);
        let mut own: Vec<&str> = vec![];
        for p in &way.paths {
            own.extend([FROM].iter().filter(|_| from));
            own.push(p);
        }
        for (option, name) in [(TOPOLOGY, &way.topology), (PLACEMENT, &way.placement)] {
            own.extend(name.iter().flat_map(|n| [option, n]));
        }
        let ours = |w: &Word| match (&w.option, &w.value) {
            (Some(o), _) => [TOPOLOGY, PLACEMENT, FROM].contains(&o.as_str()),
            (None, v) => !from && v.as_ref().is_some_and(|v| self.paths.contains(&v.as_str())),
        };
        let mut words = vec!["moonlet", self.command];
        for w in &self.args.words {
            // the new ones stand where the first of the old ones was
            if ours(w) { words.append(&mut own) } else { words.extend(w.option.iter().chain(&w.value).map(|x| x.as_str())) }
        }
        words.append(&mut own);
        words.into_iter().map(quoted).collect::<Vec<_>>().join(" ")
    }
}

/// The word as a shell needs it, with quotes if it has to have them.
pub fn quoted(word: &str) -> String {
    let plain = |c: char| c.is_alphanumeric() || "-_./:=,@%+".contains(c);
    if !word.is_empty() && word.chars().all(plain) { word.to_string() } else { format!("'{}'", word.replace('\'', "'\\''")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::Opt;
    use test_case::test_case;

    const OPTIONS: [Opt; 5] = [Opt::value("-o", "", ""), Opt::flag("--loops", ""), Opt::value(TOPOLOGY, "", ""), Opt::value(PLACEMENT, "", ""), Opt::value(FROM, "", "").many()];

    #[test_case("p.system.moonlet d --place 'q" => "moonlet compile d --place ''\\''q' -o new.system.moonlet"; "a name that needs quotes")]
    #[test_case("d --topo u p.system.moonlet --from e" => "moonlet compile d --topo u -o new.system.moonlet"; "without what compile does not need")]
    fn a_plan_of_the_same_files(words: &str) -> String {
        let args = Args::read(words.split(' ').map(String::from), &OPTIONS).unwrap();
        Call { command: "same", args: &args, paths: vec!["d"] }.compile("new.system.moonlet")
    }

    #[test_case("d", "d" => "moonlet compile n --topo t --place 'a b'"; "only the folder")]
    #[test_case("--loops d -o x", "d" => "moonlet compile --loops n --topo t --place 'a b' -o x"; "other options stay where they are")]
    #[test_case("--place q d --topo u -o d", "d" => "moonlet compile n --topo t --place 'a b' -o d"; "names are replaced, and values of other options are not")]
    #[test_case("p.system.moonlet bus:ar1 --from d", "d" => "moonlet compile p.system.moonlet bus:ar1 --from n --topo t --place 'a b'"; "after another file")]
    fn the_same_command(words: &str, path: &str) -> String {
        let args = Args::read(words.split(' ').map(String::from), &OPTIONS).unwrap();
        Call { command: "compile", args: &args, paths: vec![path] }.with(&Way { paths: vec!["n".into()], topology: Some("t".into()), placement: Some("a b".into()) })
    }
}
