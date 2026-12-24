//! The modules of a run, each call once for all ranks.
//!
//! ```text
//! rank 0: a, a.b, a      a        a.b in it     a, for the second time
//! rank 1: a, a           the same               the same
//! ```

use super::json::Module;
use moonlet_follow::seen;
use std::collections::HashMap;

pub struct Modules {
    /// Each stands after the one that it is in.
    pub calls: Vec<Module>,
    /// For each rank, the place in `calls` of each of its own.
    places: Vec<Vec<usize>>,
}

impl Modules {
    pub fn of(ranks: &[Vec<seen::Module>]) -> Modules {
        let mut calls = vec![];
        let mut known: HashMap<(Option<usize>, &str, usize), usize> = HashMap::new();
        let places = ranks.iter().map(|own| {
            let mut times: HashMap<(Option<usize>, &str), usize> = HashMap::new();
            let mut places: Vec<usize> = vec![];
            for m in own {
                let within = m.within.map(|k| places[k]);
                let nth = times.entry((within, &m.name)).or_default();
                *nth += 1;
                places.push(*known.entry((within, &m.name, *nth)).or_insert_with(|| {
                    calls.push(Module { name: m.name.clone(), within });
                    calls.len() - 1
                }));
            }
            places
        }).collect();
        Modules { calls, places }
    }

    /// The innermost call around all of these, each a rank and a call of its own.
    pub fn around(&self, all: impl Iterator<Item = (usize, usize)>) -> Option<usize> {
        all.map(|(r, k)| Some(self.places[r][k])).reduce(|a, b| {
            let (mut a, mut b) = (a?, b?);
            while a != b {
                // what a call is in stands before it
                if a > b { a = self.calls[a].within? } else { b = self.calls[b].within? }
            }
            Some(a)
        })?
    }

    /// The number of the outermost module around the call `k` that has one: 3 for `model.layers.3.mlp.experts.7`.
    pub fn layer(&self, k: usize) -> Option<usize> {
        let own = self.calls[k].name.rsplit('.').next().and_then(|n| n.parse().ok());
        self.calls[k].within.and_then(|k| self.layer(k)).or(own)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// `a`, or `a.b<0` for one that is in the first.
    fn modules(ranks: &[&str]) -> Modules {
        let call = |c: &str| match c.split_once('<') {
            Some((name, k)) => seen::Module { name: name.into(), within: k.parse().ok() },
            None => seen::Module { name: c.into(), within: None },
        };
        Modules::of(&ranks.iter().map(|r| r.split(' ').map(call).collect()).collect::<Vec<_>>())
    }

    #[test_case(&["a a.b<0 a", "a a"] => "a a.b<0 a"; "one rank skips a module")]
    #[test_case(&["a a.b<0 a.b<0", "a a.b<0 a.b<0"] => "a a.b<0 a.b<0"; "twice in one call")]
    #[test_case(&["a c<0", "b c<0"] => "a c<0 b c<2"; "in different modules")]
    fn calls(ranks: &[&str]) -> String {
        modules(ranks).calls.iter().map(|m| m.name.clone() + &m.within.map_or(String::new(), |k| format!("<{k}"))).collect::<Vec<_>>().join(" ")
    }

    #[test_case(&[(0, 1), (1, 1)] => Some(1); "the same call")]
    #[test_case(&[(0, 1), (1, 2)] => Some(0); "two calls in one")]
    #[test_case(&[(0, 1), (1, 3)] => None; "nothing in common")]
    #[test_case(&[] => None; "none")]
    fn around(all: &[(usize, usize)]) -> Option<usize> {
        modules(&["a a.b<0 a.c<0 d"; 2]).around(all.iter().copied())
    }

    #[test_case("model model.layers.3<0 model.layers.3.experts.7<1" => Some(3); "a number inside of it too")]
    #[test_case("model model.norm1<0" => None; "a number that belongs to the name")]
    fn layer(calls: &str) -> Option<usize> {
        let all = modules(&[calls]);
        all.layer(all.calls.len() - 1)
    }
}
