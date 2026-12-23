//! The values that a device has during a run, and those that stay for the next one.

use super::device::sum;
use super::stored::Stored;
use super::{Device, Share, Store, View};
use crate::{Backend, Block, Error, Format, Reason, Tensor};
use moonlet::{Value, ValueName};
use moonlet_split::Machine;
use std::collections::HashMap;

pub(crate) enum Held<'a> {
    /// In the memory of the host.
    Host(&'a dyn Backend, HashMap<&'a ValueName, Tensor>),
    Device(Stored<'a>),
}

/// What stays when a run ends: the memories of the device, and the values in them that the next run begins with.
pub(crate) struct Memories<'s> {
    device: &'s dyn Device,
    /// `None` if the values are in the memory of the host.
    store: Option<Box<dyn Store + 's>>,
    kept: Vec<(ValueName, Kept)>,
}

pub(crate) enum Kept {
    Host(Tensor),
    Device(View),
}

impl<'s> Memories<'s> {
    /// Opens the memories, which are empty.
    pub fn open(device: &'s dyn Device, shares: &[Share<'s>]) -> Result<Memories<'s>, Reason> {
        let store = if device.backend().is_some() { None } else { Some(device.open(shares)?) };
        Ok(Memories { device, store, kept: vec![] })
    }

    /// The values that a run begins with: those that [`Memories::keep`] was given.
    pub fn held<'a>(&'a mut self, names: &[&'a ValueName]) -> Result<Held<'a>, Error> {
        let mut kept = std::mem::take(&mut self.kept);
        let mut take = |v: &ValueName| kept.iter().position(|(k, _)| k == v).map(|k| kept.swap_remove(k).1).ok_or_else(|| Error::NotHere { value: v.clone() });
        let (mut host, mut views) = (HashMap::new(), HashMap::new());
        for v in names {
            match take(v)? {
                Kept::Host(x) => drop(host.insert(*v, x)),
                Kept::Device(x) => drop(views.insert(*v, x)),
            }
        }
        Ok(match (&mut self.store, self.device.backend()) {
            (Some(store), _) => Held::Device(Stored { store: &mut **store, views, aimed: HashMap::new() }),
            (None, Some(b)) => Held::Host(b, host),
            (None, None) => return Err(Error::HostOnly { backend: self.device.name().to_string() }),
        })
    }

    pub fn keep(&mut self, kept: Vec<(ValueName, Kept)>) {
        self.kept = kept;
    }

    /// Copies a kept value to the host.
    pub fn read(&mut self, v: &ValueName) -> Result<Tensor, Reason> {
        match (self.kept.iter().find(|(k, _)| k == v), &mut self.store) {
            (Some((_, Kept::Host(x))), _) => Ok(x.clone()),
            (Some((_, Kept::Device(x))), Some(store)) => store.read(x),
            _ => Err(Error::NotHere { value: v.clone() }.into()),
        }
    }
}

impl<'a> Held<'a> {
    /// All values, for [`Memories::keep`].
    pub fn end(self) -> Vec<(ValueName, Kept)> {
        match self {
            Held::Host(_, all) => all.into_iter().map(|(v, x)| (v.clone(), Kept::Host(x))).collect(),
            Held::Device(s) => s.views.into_iter().map(|(v, x)| (v.clone(), Kept::Device(x))).collect(),
        }
    }

    pub fn get(&mut self, v: &ValueName) -> Result<Tensor, Reason> {
        let none = || Error::NotHere { value: v.clone() };
        match self {
            // this copies nothing
            Held::Host(_, all) => Ok(all.get(v).ok_or_else(none)?.clone()),
            Held::Device(s) => s.store.read(s.views.get(v).ok_or_else(none)?),
        }
    }

    /// `x` has the shape of the local piece.
    pub fn put(&mut self, v: &'a Value, x: Tensor, machine: &Machine) -> Result<(), Reason> {
        match self {
            Held::Host(_, all) => drop(all.insert(&v.name, x)),
            Held::Device(s) => {
                let y = s.place(v, machine)?;
                s.store.write(&y, &x)?;
                s.views.insert(&v.name, y);
            }
        }
        Ok(())
    }

    /// Forgets all values but some.
    pub fn retain(&mut self, keep: impl Fn(&ValueName) -> bool) {
        self.turn(&[], keep).expect("no value is needed");
    }

    /// Forgets all values but some, and then the first value of every pair is what the second one was before. Copies nothing.
    pub fn turn(&mut self, pairs: &[(&'a ValueName, &ValueName)], keep: impl Fn(&ValueName) -> bool) -> Result<(), Error> {
        fn old<X: Clone>(all: &HashMap<&ValueName, X>, v: &ValueName) -> Result<X, Error> {
            all.get(v).cloned().ok_or_else(|| Error::NotHere { value: v.clone() })
        }
        match self {
            Held::Host(_, all) => {
                let new = pairs.iter().map(|(v, from)| Ok((*v, old(all, from)?))).collect::<Result<Vec<_>, Error>>()?;
                all.retain(|v, _| keep(v));
                all.extend(new);
            }
            Held::Device(Stored { store, views, .. }) => {
                let new = pairs.iter().map(|(v, from)| Ok((*v, old(views, from)?))).collect::<Result<Vec<_>, Error>>()?;
                let dead: Vec<_> = views.extract_if(|v, _| !keep(v)).map(|(_, x)| x.buffer).collect();
                views.extend(new);
                for (k, b) in dead.iter().enumerate() {
                    // several values can look at one place
                    if !dead[..k].contains(b) && views.values().all(|x| x.buffer != *b) {
                        store.free(*b);
                    }
                }
            }
        }
        Ok(())
    }

    /// Finds the place for a result that the rounds of a loop make together.
    pub fn begin(&mut self, v: &'a Value, machine: &Machine) -> Result<(), Reason> {
        match self {
            Held::Host(_, all) => drop(all.insert(&v.name, Tensor::full(machine.local_shape(&v.ty)?, 0.0))),
            Held::Device(s) => {
                let y = s.place(v, machine)?;
                s.views.insert(&v.name, y);
            }
        }
        Ok(())
    }

    /// The line that makes `v` next writes it to these cells of `whole`, if the device has memory of its own. Only if both have the same
    /// element type and are in the same memory.
    pub fn aim(&mut self, v: &'a ValueName, whole: &ValueName, cells: &Block) -> Result<(), Error> {
        if let Held::Device(s) = self {
            let y = s.views.get(whole).ok_or_else(|| Error::NotHere { value: whole.clone() })?.part(cells);
            s.aimed.insert(v, y);
        }
        Ok(())
    }

    /// Brings `v` to these cells of `whole`, if it is not there already.
    pub fn join(&mut self, v: &ValueName, whole: &ValueName, cells: &Block) -> Result<(), Reason> {
        let none = |v: &ValueName| Error::NotHere { value: v.clone() };
        match self {
            Held::Host(_, all) => {
                let x = all.get(v).ok_or_else(|| none(v))?.clone();
                let at: Vec<_> = cells.iter().map(|r| r.start).collect();
                all.get_mut(whole).ok_or_else(|| none(whole))?.put(&at, &x);
            }
            Held::Device(s) => {
                // it does not wait for a line that has not made it
                s.aimed.remove(v);
                let (from, to) = (s.views.get(v).ok_or_else(|| none(v))?, s.views.get(whole).ok_or_else(|| none(whole))?.part(cells));
                if *from != to {
                    s.store.copy(from, &to)?;
                }
            }
        }
        Ok(())
    }

    /// Adds `v` to `whole`, which has the same shape and the element type `format`.
    pub fn add(&mut self, v: &ValueName, whole: &ValueName, format: &Format) -> Result<(), Reason> {
        let none = |v: &ValueName| Error::NotHere { value: v.clone() };
        match self {
            Held::Host(_, all) => {
                let x = all.get(v).ok_or_else(|| none(v))?.clone();
                let y = all.get_mut(whole).ok_or_else(|| none(whole))?;
                *y = sum(std::mem::replace(y, Tensor::new(vec![0], vec![])), &x, format)?;
            }
            Held::Device(s) => s.store.add(s.views.get(v).ok_or_else(|| none(v))?, s.views.get(whole).ok_or_else(|| none(whole))?, format)?,
        }
        Ok(())
    }
}
