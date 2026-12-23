//! Tables, and the numbers that point into them.
//!
//! Everything in the compiler has one owner, a [`Table`], and is pointed to by a number. Each kind of table has a kind of number
//! of its own, so they cannot be mixed up. Entries are added and never removed, so a number stays valid. Numbers do not leave
//! this crate: outside, things have names.

use std::marker::PhantomData;

/// The number of an entry of a [`Table`].
pub(crate) trait Id: Copy {
    fn new(index: usize) -> Self;
    fn index(self) -> usize;
}

macro_rules! ids {
    ($($(#[$doc:meta])* $name:ident)*) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub(crate) struct $name(u32);
        #[allow(dead_code)]
        impl $name {
            pub(crate) const FIRST: $name = $name(0);
            /// One that no table has.
            #[cfg(test)]
            pub(crate) const FAR: $name = $name(99);
        }
        impl Id for $name {
            fn new(index: usize) -> $name {
                $name(u32::try_from(index).expect("a program has fewer than 2^32 parts of one kind"))
            }
            fn index(self) -> usize {
                self.0 as usize
            }
        }
    )*};
}

ids! {
    AxisId
    LevelId
    DigitId
    FunctionId
    /// Of one function. The numbers of another function mean other values.
    ValueId
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Table<I, T> {
    all: Vec<T>,
    of: PhantomData<fn() -> I>,
}

impl<I: Id, T> Table<I, T> {
    pub(crate) fn new() -> Table<I, T> {
        Table { all: vec![], of: PhantomData }
    }
    pub(crate) fn add(&mut self, item: T) -> I {
        self.all.push(item);
        I::new(self.all.len() - 1)
    }
    pub(crate) fn has(&self, id: I) -> bool {
        id.index() < self.all.len()
    }
    pub(crate) fn ids(&self) -> impl DoubleEndedIterator<Item = I> + use<I, T> {
        (0..self.all.len()).map(I::new)
    }
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.all.iter()
    }
}

impl<I: Id, T> std::ops::Index<I> for Table<I, T> {
    type Output = T;
    fn index(&self, id: I) -> &T {
        &self.all[id.index()]
    }
}

impl<I: Id, T> std::ops::IndexMut<I> for Table<I, T> {
    fn index_mut(&mut self, id: I) -> &mut T {
        &mut self.all[id.index()]
    }
}
