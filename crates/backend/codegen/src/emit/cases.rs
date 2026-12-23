//! What depends on the device.

use crate::Error;

/// What is the same for groups of devices: the devices, and their common value.
pub(crate) struct Cases<T>(Vec<(Vec<usize>, T)>);

impl<T> Cases<T> {
    /// Evaluates `f` for every device, and puts equal results together.
    pub fn of(devices: impl IntoIterator<Item = usize>, f: impl Fn(usize) -> Result<T, Error>) -> Result<Cases<T>, Error>
    where
        T: PartialEq,
    {
        let mut all: Vec<(Vec<usize>, T)> = vec![];
        for d in devices {
            let x = f(d)?;
            match all.iter_mut().find(|c| c.1 == x) {
                Some(c) => c.0.push(d),
                None => all.push((vec![d], x)),
            }
        }
        Ok(Cases(all))
    }

    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.0.iter().map(|c| &c.1)
    }

    /// The value of the first device, for what is the same on all of them.
    pub fn first(&self) -> &T {
        &self.0[0].1
    }

    /// The value, if all devices have the same.
    pub fn one(&self) -> Option<&T> {
        if let [(_, one)] = &self.0[..] { Some(one) } else { None }
    }

    /// The cases of a part of a value.
    pub fn part<U: PartialEq>(&self, part: impl Fn(&T) -> U) -> Cases<U> {
        let mut devices: Vec<usize> = self.0.iter().flat_map(|c| &c.0).copied().collect();
        devices.sort_unstable();
        let of = |d: usize| self.0.iter().find(|c| c.0.contains(&d)).map(|c| part(&c.1)).expect("every device has a case");
        Cases::of(devices, |d| Ok(of(d))).expect("nothing fails")
    }

    /// The same devices with what `f` makes of their value, also if it makes the same of two.
    pub fn map<U>(self, f: impl Fn(T) -> U) -> Cases<U> {
        Cases(self.0.into_iter().map(|(d, x)| (d, f(x))).collect())
    }

    pub fn try_map<U>(self, f: impl Fn(T) -> Result<U, Error>) -> Result<Cases<U>, Error> {
        self.0.into_iter().map(|(d, x)| Ok((d, f(x)?))).collect::<Result<_, _>>().map(Cases)
    }
}

impl Cases<String> {
    /// The arms of a `match` over the devices.
    pub fn arms(&self) -> impl Iterator<Item = String> {
        self.0.iter().map(|(devices, x)| format!("{} => {x},", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" | ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_with_the_same_value() {
        let cases = Cases::of(0..6, |d| Ok((d % 2, d / 4))).unwrap();
        assert_eq!((cases.values().count(), cases.first(), cases.one()), (4, &(0, 0), None));
        // in the order of the devices, also where cases are put together
        assert_eq!(cases.part(|x| x.1).0, [(vec![0, 1, 2, 3], 0), (vec![4, 5], 1)]);
        assert_eq!(cases.part(|_| 7).one(), Some(&7));
        assert_eq!(cases.map(|x| x.0.to_string()).arms().collect::<Vec<_>>(), ["0 | 2 => 0,", "1 | 3 => 1,", "4 => 0,", "5 => 1,"]);
    }
}
