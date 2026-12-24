//! Axes that nobody gave a size.

use crate::error::Mistake;
use crate::placement::Placement;
use moonlet_logical::flat::{Compute, Flat, FlatFunction, Site, Value};
use std::collections::{HashMap, HashSet};

impl Placement {
    /// Whether every axis of the function that is placed, and of those that it repeats, has a size. Other functions of the file can
    /// leave sizes out, because they are not compiled.
    ///
    /// The mistakes are in the model. If the placement names a function that is not there, nothing is said: [`Placement::bind`] does that.
    pub fn check_sizes(&self, flat: &Flat) -> Result<(), Vec<Mistake>> {
        let wanted = self.function.as_str();
        let functions = self.reached(flat);
        // a path with a dot is a weight in a group: these are the same in every run
        let weights = functions.iter().flat_map(|f| &f.inputs).filter(|i| i.path.contains('.')).flat_map(|i| &i.value.axes).map(|(a, _)| a.as_str()).collect();
        let mut c = Check { wanted, flat, weights, sizes: flat.sizes.iter().chain(&flat.bounds).map(|(a, n)| (a.as_str(), *n)).collect(), missing: HashSet::new(), found: vec![] };
        for f in functions {
            for i in &f.inputs {
                c.value(&i.value, &i.path, &i.site);
            }
            for s in &f.steps {
                // an axis that would get its size from one that is reported needs no message of its own
                match &s.compute {
                    Compute::Rename { from, to, .. } if c.missing.contains(from.as_str()) => _ = c.missing.insert(to),
                    Compute::Unflatten { from, to, .. } | Compute::Cut { from, to, .. } if c.missing.contains(from.as_str()) => c.missing.extend(to.iter().filter(|(_, n)| n.is_none()).map(|(a, _)| a.as_str())),
                    Compute::Window { from, to, .. } if c.missing.contains(from.as_str()) => _ = c.missing.insert(to),
                    Compute::Flatten { from, to, .. } | Compute::Join { from, to, .. } if from.iter().any(|a| c.missing.contains(a.as_str())) => _ = c.missing.insert(to),
                    _ => {}
                }
                s.outputs.iter().for_each(|o| c.value(o, &o.name, &s.site));
            }
        }
        if c.found.is_empty() { Ok(()) } else { Err(c.found) }
    }

    /// The function that is placed first, and then those that it repeats.
    fn reached<'a>(&'a self, flat: &'a Flat) -> Vec<&'a FlatFunction> {
        let mut names = HashSet::from([self.function.as_str()]);
        let mut all = vec![];
        // a function comes after those that it repeats
        for f in flat.functions.iter().rev() {
            if names.contains(f.name.as_str()) {
                names.extend(f.steps.iter().filter_map(|s| if let Compute::Repeat { function, .. } = &s.compute { Some(function.as_str()) } else { None }));
                all.push(f);
            }
        }
        all
    }
}

struct Check<'a> {
    wanted: &'a str,
    flat: &'a Flat,
    sizes: HashMap<&'a str, usize>,
    /// The axes of the weights, which cannot have an upper bound.
    weights: HashSet<&'a str>,
    /// Those that need no other message.
    missing: HashSet<&'a str>,
    found: Vec<Mistake>,
}

impl<'a> Check<'a> {
    fn value(&mut self, v: &'a Value, name: &str, site: &Site) {
        for (a, size) in &v.axes {
            if size.is_some() || self.sizes.contains_key(a.as_str()) || !self.missing.insert(a) {
                continue;
            }
            let (wanted, fixed) = (self.wanted, self.weights.contains(a.as_str()));
            self.found.push(match self.flat.symbolic.iter().find(|(x, _)| x == a) {
                Some((_, s)) => Mistake::at(site, format!("the size of the axis {a} of {name} is '{s}', which is not a number, so {wanted} cannot be compiled")).help(format!("write dim {a}:<number>{}", if fixed { String::new() } else { format!(", or dim {a}:..<number> if it differs from run to run") })),
                None => Mistake::at(site, format!("the axis {a} of {name} has no size, so {wanted} cannot be compiled")).help(format!("write {a}:<number> in its type, or a line dim {a}:<number>{}", if fixed { String::new() } else { format!(". If the size differs from run to run, write an upper bound: dim {a}:..<number>") })),
            });
        }
    }
}
