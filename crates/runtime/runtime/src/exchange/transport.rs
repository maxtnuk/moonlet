//! The interface for communication.

use crate::{Error, Format, Lanes, Reason, Tensor};
use moonlet::{BinaryName, InstrRef, ReduceOp, ReduceOrder};
use std::borrow::Cow;

/// A way for devices to communicate. The methods are those of libraries such as NCCL or MPI, so that one can stand behind each of them.
///
/// Only [`send`](Transport::send), [`recv`](Transport::recv) and [`stop`](Transport::stop) are needed. The others have an implementation that uses
/// these two. For most of them, the first device of the group receives the values of the others, one after the other, and sends each its result.
/// That is simple and not fast, so a transport that knows a better way should override them. A transport that wraps another one should pass
/// all of them on, or it loses what the other one has.
///
/// All devices of a group call the same instructions in the same order; [`moonlet_split`] makes the programs so. A method may
/// wait until all devices of the group have called it. A call must not wait for ever if another device is gone, and must not
/// return a value that belongs to another instruction.
///
/// **Element types.** Every value that is sent has the element type of the call ([`Call::format`]), and the receiver must get the same
/// numbers. A transport can send the bytes of that type ([`Format::encode`]), which is an error for a number that the type does
/// not have. So a sum has to be rounded before it is sent ([`Format::round`]).
pub trait Transport {
    /// Gives `x` to `call.group[1]`. This device is `call.group[0]`.
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason>;

    /// Gets a value of this shape from `call.group[0]`. This device is `call.group[1]`.
    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason>;

    /// Gives `x` to every device of `to`, in this order, as if each had been a [`send`](Transport::send) from this device: they get it with
    /// [`recv`](Transport::recv). A transport that turns a value into bytes can do that once here instead of once per device.
    fn send_to_each(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
        to.iter().try_for_each(|d| self.send(&call.between(&[call.device, *d]), x))
    }

    /// The first device of the group gets the values of all, its own included, in the order of the group. The others get an empty
    /// list. All values have the same shape.
    fn gather(&mut self, call: &Call, x: &Tensor) -> Result<Vec<Tensor>, Reason> {
        let (first, rest) = call.group.split_first().ok_or(Error::EmptyGroup)?;
        if call.device != *first {
            return self.send(&call.between(&[call.device, *first]), x).map(|_| vec![]);
        }
        let others = rest.iter().map(|d| self.recv(&call.between(&[*d, *first]), x.shape()));
        std::iter::once(Ok(x.clone())).chain(others).collect()
    }

    /// Every device gets the piece of its place in the group. Only the first device has `pieces`, all with this shape; what the
    /// others give is ignored.
    fn scatter(&mut self, call: &Call, pieces: &[Tensor], shape: &[usize]) -> Result<Tensor, Reason> {
        let (first, rest) = call.group.split_first().ok_or(Error::EmptyGroup)?;
        if call.device != *first {
            return self.recv(&call.between(&[*first, call.device]), shape);
        }
        if pieces.len() != call.group.len() || pieces.iter().any(|p| p.shape() != shape) {
            return Err(Error::Pieces { count: call.group.len(), shape: shape.to_vec() }.into());
        }
        rest.iter().zip(&pieces[1..]).try_for_each(|(d, p)| self.send(&call.between(&[*first, *d]), p))?;
        Ok(pieces[0].clone())
    }

    /// Combines the values of all devices of the group, in any order. Every device gets the same bits.
    ///
    /// Without another implementation: [`all_reduce_ordered`](Transport::all_reduce_ordered) with the order of the group.
    fn all_reduce(&mut self, call: &Call, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        self.all_reduce_ordered(call, &ReduceOrder::up(call.group.len()), op, x)
    }

    /// Combines the values of all devices of the group in this order. Every device gets the same bits. With `any` it is
    /// [`all_reduce`](Transport::all_reduce).
    ///
    /// The sum is made in `f64`, and the whole sum is rounded once to the element type of the call. A transport whose library does not
    /// promise that order and that rounding overrides only `all_reduce`. Then lines with `order=any` use the library, and all others
    /// this implementation. It keeps as few values in memory as the order allows, only the sum if it goes from left to right.
    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        if order.list().is_none() {
            return self.all_reduce(call, op, x);
        }
        let (first, rest) = call.group.split_first().ok_or(Error::EmptyGroup)?;
        if call.device != *first {
            self.send(&call.between(&[call.device, *first]), x)?;
            return self.recv(&call.between(&[*first, call.device]), x.shape());
        }
        let ReduceOp::Sum = op;
        let mut failed: Option<Reason> = None;
        let mut value = |k: usize| match call.group.get(k) {
            _ if failed.is_some() => None,
            Some(d) if d == first => Some(Cow::Borrowed(x)),
            Some(d) => self.recv(&call.between(&[*d, *first]), x.shape()).map_err(|e| failed = Some(e)).ok().map(Cow::Owned),
            None => {
                failed = Some(Error::NotInOrder { order: order.places().unwrap_or_default(), member: k }.into());
                None
            }
        };
        // the sum goes into the memory of what was received, so nothing is copied
        let mut add = |a: Option<Cow<Tensor>>, b: Option<Cow<Tensor>>| {
            let (mut to, from) = match (a?, b?) {
                (a, Cow::Owned(b)) => (b, a),
                (a, b) => (a.into_owned(), b),
            };
            to.data_mut().iter_mut().zip(from.data()).for_each(|(to, from)| *to += from);
            Some(Cow::Owned(to))
        };
        let sum = order.fold(&mut value, &mut add).flatten();
        let sum = call.format.round(sum.ok_or_else(|| failed.unwrap_or_else(|| Error::EmptyGroup.into()))?.into_owned())?;
        self.send_to_each(call, rest, &sum)?;
        Ok(sum)
    }

    /// Concatenates the pieces of all devices of the group along `axis`. Piece k is the one of `call.group[order[k]]`.
    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let (first, rest) = call.group.split_first().ok_or(Error::EmptyGroup)?;
        let mut shape = x.shape().to_vec();
        shape[axis] *= call.group.len();
        if call.device != *first {
            self.send(&call.between(&[call.device, *first]), x)?;
            return self.recv(&call.between(&[*first, call.device]), &shape);
        }
        let mut whole = Tensor::full(shape, f64::NAN);
        let mut place = |member: usize, piece: &Tensor| {
            let k = order.iter().position(|m| *m == member).ok_or_else(|| Error::NotInOrder { order: order.to_vec(), member })?;
            let mut at = vec![0; piece.shape().len()];
            at[axis] = k * piece.shape()[axis];
            whole.put(&at, piece);
            Ok::<_, Error>(())
        };
        place(0, x)?;
        for (k, d) in rest.iter().enumerate() {
            place(k + 1, &self.recv(&call.between(&[*d, *first]), x.shape())?)?;
        }
        self.send_to_each(call, rest, &whole)?;
        Ok(whole)
    }

    /// Cuts `x` along `to` into one piece for each device of the group, and gives each its piece. What comes from the others is concatenated along
    /// `from`. Device `call.group[order[k]]` has piece k of `from` before, and gets piece k of `to`.
    ///
    /// Without another implementation: every pair by itself, one after the other, so nothing passes a third device.
    fn all_to_all(&mut self, call: &Call, [from, to]: [usize; 2], order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let place = |member: usize| order.iter().position(|m| *m == member).ok_or_else(|| Error::NotInOrder { order: order.to_vec(), member });
        let mut piece = x.shape().to_vec();
        piece[to] /= call.group.len();
        let mut shape = piece.clone();
        shape[from] *= call.group.len();
        let mut joined = Tensor::full(shape, f64::NAN);
        // all devices go through the pairs in this order, so of two that wait, one waits for a device that is on its way
        for (a, giver) in call.group.iter().enumerate() {
            for (b, taker) in call.group.iter().enumerate().filter(|(_, d)| [*giver, **d].contains(&call.device)) {
                let mine = |k: usize| {
                    let mut cells: Vec<_> = piece.iter().map(|n| 0..*n).collect();
                    cells[to] = k * piece[to]..(k + 1) * piece[to];
                    x.block(&cells)
                };
                let ends = [*giver, *taker];
                let got = if giver == taker {
                    mine(place(b)?)
                } else if *giver == call.device {
                    self.send(&call.between(&ends), &mine(place(b)?))?;
                    continue;
                } else {
                    self.recv(&call.between(&ends), &piece)?
                };
                let mut at = vec![0; piece.len()];
                at[from] = place(a)? * piece[from];
                joined.put(&at, &got);
            }
        }
        Ok(joined)
    }

    /// A way to communicate for each of these binaries, which do not wait for each other. All devices call it at the same place, each with the binaries of its
    /// own program, and two devices can talk over those that both have. In every lane, all devices keep one order, as in a transport without lanes. This is what a library calls
    /// communicators.
    ///
    /// While the lanes are used, nothing is sent over this transport, but for [`stop`](Transport::stop): then the lanes of the other devices end their calls
    /// with the reason. Nobody calls `stop` of a lane. Without an implementation: an error.
    fn lanes(&mut self, _: &[BinaryName]) -> Result<Lanes, Reason> {
        Err(Error::NoLanes.into())
    }

    /// This device cannot go on. Tells the others, so that they stop too instead of waiting. Called at most once, as the last call.
    fn stop(&mut self, why: &str);
}

/// Passes everything on.
impl<T: Transport + ?Sized> Transport for Box<T> {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        (**self).send(call, x)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        (**self).recv(call, shape)
    }

    fn send_to_each(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
        (**self).send_to_each(call, to, x)
    }

    fn gather(&mut self, call: &Call, x: &Tensor) -> Result<Vec<Tensor>, Reason> {
        (**self).gather(call, x)
    }

    fn scatter(&mut self, call: &Call, pieces: &[Tensor], shape: &[usize]) -> Result<Tensor, Reason> {
        (**self).scatter(call, pieces, shape)
    }

    fn all_reduce(&mut self, call: &Call, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        (**self).all_reduce(call, op, x)
    }

    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        (**self).all_reduce_ordered(call, order, op, x)
    }

    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        (**self).all_gather(call, axis, order, x)
    }

    fn all_to_all(&mut self, call: &Call, axes: [usize; 2], order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        (**self).all_to_all(call, axes, order, x)
    }

    fn lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, Reason> {
        (**self).lanes(names)
    }

    fn stop(&mut self, why: &str) {
        (**self).stop(why)
    }
}

/// One communication instruction as one device sees it. A `move` to several devices is one `send` to each of them, all with the same name.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    /// The name of the instruction, which is the same on all devices.
    pub id: &'a InstrRef,
    /// Numbers of the devices that take part, this one included. For collectives in the order of their numbers, or for a stage in the order of its `{…}`; sender and receiver for `send` and `recv`.
    pub group: &'a [usize],
    /// The number of this device.
    pub device: usize,
    /// How the values that are sent are stored.
    pub format: Format<'a>,
}

impl<'a> Call<'a> {
    /// A message of the same instruction from `ends[0]` to `ends[1]`, for [`Transport::send`] and [`Transport::recv`].
    pub fn between(&self, ends: &'a [usize; 2]) -> Call<'a> {
        Call { group: ends, ..*self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{InstrId, Name};
    use test_case::test_case;

    fn id() -> InstrRef {
        InstrRef { section: None, binary: BinaryName::new("nvswitch").unwrap(), id: InstrId { name: Name::new("ar1").unwrap(), layer: None } }
    }

    /// Has only what a transport must have. Keeps what was sent, in order: from which device to which, and the cells.
    #[derive(Default)]
    struct Plain(Vec<(Vec<usize>, Vec<f64>)>);

    impl Transport for Plain {
        fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
            if call.group[1] == 7 {
                return Err("nobody is there".into());
            }
            self.0.push((call.group.to_vec(), x.data().to_vec()));
            Ok(())
        }
        fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
            Ok(Tensor::full(shape.to_vec(), call.group[0] as f64))
        }
        fn stop(&mut self, _: &str) {}
    }

    #[test]
    fn a_result_goes_to_the_others_in_the_order_of_the_group() {
        let id = id();
        let call = Call { id: &id, group: &[2, 4, 5], device: 2, format: Format::f64() };
        let x = Tensor::full(vec![1], 1.0);
        let mut net = Plain::default();
        net.all_reduce(&call, ReduceOp::Sum, &x).unwrap();
        assert_eq!(net.0, [(vec![2, 4], vec![10.0]), (vec![2, 5], vec![10.0])]);
        let mut net = Plain::default();
        net.all_gather(&call, 0, &[2, 0, 1], &x).unwrap();
        assert_eq!(net.0, [(vec![2, 4], vec![5.0, 1.0, 4.0]), (vec![2, 5], vec![5.0, 1.0, 4.0])]);
    }

    /// Device 4 is the second of three and has rows 0 and 1 of six, because `order` says that it has piece 0. It sends each other device only that one's
    /// columns, and gets the same columns of all.
    #[test]
    fn everybody_gets_other_cells() {
        let id = id();
        let call = Call { id: &id, group: &[2, 4, 5], device: 4, format: Format::f64() };
        let x = Tensor::new(vec![2, 3], vec![0.1, 0.2, 0.3, 1.1, 1.2, 1.3]);
        let mut net = Plain::default();
        let y = net.all_to_all(&call, [0, 1], &[1, 0, 2], &x).unwrap();
        assert_eq!(net.0, [(vec![4, 2], vec![0.2, 1.2]), (vec![4, 5], vec![0.3, 1.3])]);
        // what `Plain` receives are the numbers of the devices
        assert_eq!((y.shape(), y.data()), (&[6, 1][..], &[0.1, 1.1, 2.0, 2.0, 5.0, 5.0][..]));
    }

    /// Gives device 2 what the others have: 1e16 of device 3, 1 of device 5 and −1e16 of device 8. Keeps whom it was asked for.
    struct Given(Vec<usize>);

    impl Transport for Given {
        fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
            Ok(())
        }
        fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
            self.0.push(call.group[0]);
            let x = [(3, 1e16), (5, 1.0), (8, -1e16)].into_iter().find(|x| x.0 == call.group[0]).ok_or("nobody is there")?;
            Ok(Tensor::full(shape.to_vec(), x.1))
        }
        fn stop(&mut self, _: &str) {}
    }

    /// What is sent is asked for in the order in which it is added.
    #[test_case("[0 1 2 3]" => (0.0, vec![3, 5, 8]); "from left to right")] // 1e16 has no neighbour 1e16 + 1
    #[test_case("[1 3 0 2]" => (2.0, vec![3, 8, 5]); "the large ones first")]
    #[test_case("[[0 2] [1 3]]" => (2.0, vec![5, 3, 8]); "in pairs")]
    #[test_case("[[0 1] [2 3]]" => (0.0, vec![3, 5, 8]); "in other pairs")]
    #[test_case("any" => (0.0, vec![3, 5, 8]); "not promised")]
    fn a_sum_is_made_in_its_order(order: &str) -> (f64, Vec<usize>) {
        let line: moonlet::Instr = format!("ar1: all_reduce y.p group=chip op=sum order={order} → y : {{t:1}} f64 ^").parse().unwrap();
        let (id, mut net) = (id(), Given(vec![]));
        let call = Call { id: &id, group: &[2, 3, 5, 8], device: 2, format: Format::f64() };
        let sum = net.all_reduce_ordered(&call, line.op.reduce_order().unwrap(), ReduceOp::Sum, &Tensor::full(vec![1], 1.0)).unwrap();
        (sum.data()[0], net.0)
    }

    #[test_case(&[2, 3, 4, 5], 4 => ("nobody is there".to_string(), vec![3, 4]); "nothing is asked for after an error")]
    #[test_case(&[2, 3], 3 => ("`order=[0, 1, 2]` has no device 2".to_string(), vec![3]); "a place that the group does not have")]
    fn a_sum_that_fails(group: &[usize], n: usize) -> (String, Vec<usize>) {
        let (id, mut net) = (id(), Given(vec![]));
        let call = Call { id: &id, group, device: 2, format: Format::f64() };
        let e = net.all_reduce_ordered(&call, &ReduceOrder::up(n), ReduceOp::Sum, &Tensor::full(vec![1], 1.0)).unwrap_err();
        (e.to_string(), net.0)
    }

    /// The devices after one that is gone get nothing.
    #[test]
    fn to_send_to_all_ends_at_the_first_error() {
        let id = id();
        let call = Call { id: &id, group: &[2, 4, 7, 5], device: 2, format: Format::f64() };
        let mut net = Plain::default();
        assert_eq!(net.send_to_each(&call, &[4, 7, 5], &Tensor::full(vec![1], 1.0)).unwrap_err().to_string(), "nobody is there");
        assert_eq!(net.0, [(vec![2, 4], vec![1.0])]);
    }
}
