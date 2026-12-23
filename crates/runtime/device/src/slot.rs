//! Where a generated executable keeps a value.

use crate::Tensor;
use std::ops::Deref;

/// The place of one value, which is empty before the line that makes the value and after the last one that reads it. It can be
/// read like a `&Tensor`, and that panics if it is empty: `moonlet build` writes no such line.
///
/// Values are fields of one struct and not variables, because `rustc` writes code for every line that can fail that removes
/// all variables there are. With the weights of many layers that would take most of the time of a build.
#[derive(Debug, Default)]
pub struct Slot(Option<Tensor>);

impl Slot {
    pub fn set(&mut self, value: Tensor) {
        self.0 = Some(value);
    }

    pub fn clear(&mut self) {
        self.0 = None;
    }

    /// The value itself. The slot is empty after that.
    pub fn take(&mut self) -> Tensor {
        self.0.take().unwrap_or_else(|| empty())
    }
}

impl Deref for Slot {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        self.0.as_ref().unwrap_or_else(|| empty())
    }
}

#[cold]
fn empty() -> ! {
    panic!("a value was read where there is none. This is a mistake in moonlet build")
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn one() -> Slot {
        let mut s = Slot::default();
        s.set(Tensor::new(vec![2], vec![1.0, 2.0]));
        s
    }

    #[test]
    fn a_value_is_there_until_it_is_taken() {
        let mut s = one();
        assert_eq!((s.shape(), s.data()), (&[2][..], &[1.0, 2.0][..]));
        assert_eq!(s.take(), Tensor::new(vec![2], vec![1.0, 2.0]));
        assert!(s.0.is_none());
    }

    #[test_case(|_| (); "never set")]
    #[test_case(|s| { *s = one(); s.clear() }; "cleared")]
    #[test_case(|s| { *s = one(); s.take(); }; "taken")]
    #[should_panic(expected = "a value was read where there is none")]
    fn an_empty_slot_cannot_be_read(make: fn(&mut Slot)) {
        let mut s = Slot::default();
        make(&mut s);
        s.shape();
    }
}
