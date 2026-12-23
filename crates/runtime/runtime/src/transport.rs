//! The interface for communication.

use crate::{Error, Format, Reason, Tensor};
use moonlet::{InstrRef, ReduceOp};

/// A way for devices to communicate. The methods are those of libraries such as NCCL or MPI, so that one can stand behind each of them.
///
/// Only [`send`](Transport::send), [`recv`](Transport::recv) and [`stop`](Transport::stop) are needed. The others have an implementation that uses these
/// two: the first device of the group receives the values of the others, one after the other, and sends each its result. That is simple
/// and not fast, so a transport that knows a better way should override them. A transport that wraps another one should pass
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
    fn send_all(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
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

    /// Combines the values of all devices of the group. Every device gets the same bits.
    ///
    /// Without another implementation the order is `((x₀ + x₁) + x₂) + …`, by the place in the group. It is added up in `f64`,
    /// and the whole sum is rounded once to the element type of the call. The first device keeps
    /// only the sum in memory, not all values.
    fn all_reduce(&mut self, call: &Call, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        let (first, rest) = call.group.split_first().ok_or(Error::EmptyGroup)?;
        if call.device != *first {
            self.send(&call.between(&[call.device, *first]), x)?;
            return self.recv(&call.between(&[*first, call.device]), x.shape());
        }
        let ReduceOp::Sum = op;
        let mut sum: Option<Tensor> = None;
        for d in rest {
            // the sum goes into the memory of what was received, so nothing is copied
            let mut y = self.recv(&call.between(&[*d, *first]), x.shape())?;
            y.data_mut().iter_mut().zip(sum.as_ref().unwrap_or(x).data()).for_each(|(b, a)| *b += a);
            sum = Some(y);
        }
        let sum = call.format.round(sum.unwrap_or_else(|| x.clone()))?;
        self.send_all(call, rest, &sum)?;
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
        self.send_all(call, rest, &whole)?;
        Ok(whole)
    }

    /// This device cannot go on. Tells the others, so that they stop too instead of waiting. Called at most once, as the last call.
    fn stop(&mut self, why: &str);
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
    use moonlet::{BinaryName, InstrId, Name};

    fn id() -> InstrRef {
        InstrRef { section: None, binary: BinaryName::new("nvswitch").unwrap(), id: InstrId { name: Name::new("ar1").unwrap(), layer: None } }
    }

    /// Has only what a transport must have. Whom it sent what, in order.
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

    /// The devices after one that is gone get nothing.
    #[test]
    fn to_send_to_all_ends_at_the_first_error() {
        let id = id();
        let call = Call { id: &id, group: &[2, 4, 7, 5], device: 2, format: Format::f64() };
        let mut net = Plain::default();
        assert_eq!(net.send_all(&call, &[4, 7, 5], &Tensor::full(vec![1], 1.0)).unwrap_err().to_string(), "nobody is there");
        assert_eq!(net.0, [(vec![2, 4], vec![1.0])]);
    }
}
