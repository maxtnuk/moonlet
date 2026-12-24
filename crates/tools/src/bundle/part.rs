//! The three kinds of files that a plan is made from, by the ends of their names.

use moonlet::near;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Model,
    Topology,
    Placement,
}

/// What people write for the kind of a file. Only the second of each is read.
const WORDS: [(&str, Part); 6] = [
    ("model", Part::Model), ("logical", Part::Model), ("topology", Part::Topology), ("topo", Part::Topology), ("placement", Part::Placement), ("place", Part::Placement),
];

impl Part {
    pub const ALL: [Part; 3] = [Part::Model, Part::Topology, Part::Placement];

    pub fn word(self) -> &'static str {
        ["model", "topology", "placement"][self as usize]
    }

    pub fn words(self) -> &'static str {
        ["models", "topologies", "placements"][self as usize]
    }

    /// How the names of its files end.
    pub fn end(self) -> &'static str {
        [".logical.moonlet", ".topo.moonlet", ".place.moonlet"][self as usize]
    }

    /// The part that a file is, and its name without the end.
    pub fn of(file: &str) -> Option<(Part, &str)> {
        Part::ALL.into_iter().find_map(|p| Some((p, file.strip_suffix(p.end())?))).filter(|(_, name)| !name.is_empty())
    }
}

/// How a file has to be called that looks like one of the three and is not read as one: `mlp.topology.moonlet`. The inner `None` means that its
/// name does not say which of them it is.
pub fn misnamed(file: &str) -> Option<Option<String>> {
    let all: Vec<&str> = file.split('.').collect();
    let small: Vec<String> = all.iter().map(|w| w.to_lowercase()).collect();
    if file.starts_with('.') || Part::of(file).is_some() || file.ends_with("system.moonlet") {
        return None;
    }
    let ours = small.iter().skip(1).any(|w| near(w, ["moonlet"].into_iter()).is_some());
    let kind = |w: &str| WORDS.iter().find(|(k, _)| *k == w).map(|(_, p)| *p);
    match small.iter().enumerate().rev().find_map(|(k, w)| Some((k, kind(w)?))) {
        // any program can have files that end in .model
        Some((k, part)) if ours || k > 0 && k + 1 == all.len() && part.end()[1..].starts_with(&small[k]) => {
            let name = if k == 0 { "<name>".to_string() } else { all[..k].join(".") };
            Some(Some(name + part.end()))
        }
        _ if ours => Some(None),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("mlp.logical.moonlet" => Some((Part::Model, "mlp")); "a model")]
    #[test_case("a.b.topo.moonlet" => Some((Part::Topology, "a.b")); "a name with a dot")]
    #[test_case(".place.moonlet" => None; "no name")]
    #[test_case("rack.system.moonlet" => None; "a plan")]
    fn parts(file: &str) -> Option<(Part, &str)> {
        Part::of(file)
    }

    #[test_case("mlp.topology.moonlet" => "mlp.topo.moonlet"; "the whole word")]
    #[test_case("a.b.Model.moonlet" => "a.b.logical.moonlet"; "another word")]
    #[test_case("mlp.logical" => "mlp.logical.moonlet"; "no moonlet")]
    #[test_case("mlp.place.moonlet.txt" => "mlp.place.moonlet"; "something after it")]
    #[test_case("mlp.place.monlet" => "mlp.place.moonlet"; "a letter is missing")]
    #[test_case("topo.moonlet" => "<name>.topo.moonlet"; "only the end")]
    #[test_case("mlp.moonlet" => "?"; "nothing says what it is")]
    #[test_case("mlp.place.moonlet" => "-"; "a right name")]
    #[test_case("rack.system.moonlet" => "-"; "the plan")]
    #[test_case(".rack.place.moonlet.swp" => "-"; "a hidden file")]
    #[test_case("weights.model" => "-"; "a file of another program")]
    #[test_case("place.py" => "-"; "a program")]
    fn right_names(file: &str) -> String {
        misnamed(file).map_or("-".into(), |right| right.unwrap_or("?".into()))
    }
}
