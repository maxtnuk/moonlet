//! What the tables of element types and of kinds of memory have in common: a name stands for one thing.

use std::any::TypeId;
use std::collections::BTreeMap;

/// Things by name, each with the Rust type that somebody added.
#[derive(Debug, Clone)]
pub(crate) struct Table<T>(BTreeMap<String, (TypeId, T)>);

impl<T: Clone + PartialEq> Table<T> {
    pub(crate) fn new() -> Table<T> {
        Table(BTreeMap::new())
    }

    pub(crate) fn find(&self, name: &str) -> Option<T> {
        self.0.get(name).map(|k| k.1.clone())
    }

    /// Sorted.
    pub(crate) fn names(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }

    /// `false` if the name is that of another one, which then stays. To add the same one again changes nothing.
    pub(crate) fn add(&mut self, name: &str, by: TypeId, new: T) -> bool {
        let new = (by, new);
        *self.0.entry(name.to_string()).or_insert_with(|| new.clone()) == new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_stands_for_one_thing() {
        let (one, other) = (TypeId::of::<u8>(), TypeId::of::<u16>());
        let mut t = Table::new();
        assert!(t.add("b", one, 1) && t.add("a", one, 1) && t.add("b", one, 1));
        assert!(!t.add("b", one, 2) && !t.add("b", other, 1));
        assert_eq!((t.names(), t.find("b"), t.find("c")), (vec!["a", "b"], Some(1), None));
    }
}
