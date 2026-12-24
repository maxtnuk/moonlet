//! Devices that are threads of one process, with messages that take as long as a test says.

use moonlet::{BinaryName, ReduceOp, ReduceOrder};
use moonlet_runtime::{Call, Lane, Lanes, Reason, Tensor, Transport};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// The lane, from whom and to whom.
type Way = (Option<BinaryName>, usize, usize);
type Late = Box<dyn Fn(&Call, usize) -> Duration + Send + Sync>;

/// All messages that nobody has taken yet.
struct Post {
    ways: Mutex<HashMap<Way, VecDeque<(String, Tensor)>>>,
    changed: Condvar,
    stopped: Mutex<Option<String>>,
    late: Late,
}

pub struct Wires(Arc<Post>);

impl Wires {
    /// Every device waits this long at the end of every line of communication, for so many bytes that it gave to it.
    pub fn late(late: impl Fn(&Call, usize) -> Duration + Send + Sync + 'static) -> Wires {
        Wires(Arc::new(Post { ways: Mutex::default(), changed: Condvar::new(), stopped: Mutex::default(), late: Box::new(late) }))
    }

    /// The transport of a device.
    pub fn end(&self, device: usize) -> Wire {
        Wire { post: self.0.clone(), device, lane: None, halted: Arc::default() }
    }
}

#[derive(Clone)]
pub struct Wire {
    post: Arc<Post>,
    device: usize,
    lane: Option<BinaryName>,
    halted: Arc<AtomicBool>,
}

/// The same without delay, for the messages that make up one collective.
struct Bare<'w>(&'w mut Wire);

impl Wire {
    fn put(&self, call: &Call, x: &Tensor) {
        let way = (self.lane.clone(), self.device, call.group[1]);
        self.post.ways.lock().unwrap().entry(way).or_default().push_back((call.id.to_string(), x.clone()));
        self.post.changed.notify_all();
    }

    fn take(&self, call: &Call) -> Result<Tensor, Reason> {
        let way = (self.lane.clone(), call.group[0], self.device);
        let mut ways = self.post.ways.lock().unwrap();
        loop {
            if let Some((id, x)) = ways.get_mut(&way).and_then(VecDeque::pop_front) {
                assert_eq!(id, call.id.to_string(), "another order");
                return Ok(x);
            }
            if let Some(why) = self.post.stopped.lock().unwrap().clone() {
                return Err(why.into());
            }
            if self.halted.load(Ordering::Relaxed) {
                return Err("halted".into());
            }
            ways = self.post.changed.wait_timeout(ways, Duration::from_millis(5)).unwrap().0;
        }
    }

    fn late(&self, call: &Call, x: &Tensor) {
        std::thread::sleep((self.post.late)(call, call.format.size(x.shape())));
    }
}

impl Transport for Bare<'_> {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.0.put(call, x);
        Ok(())
    }
    fn recv(&mut self, call: &Call, _: &[usize]) -> Result<Tensor, Reason> {
        self.0.take(call)
    }
    fn stop(&mut self, _: &str) {}
}

impl Transport for Wire {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.put(call, x);
        self.late(call, x);
        Ok(())
    }

    fn recv(&mut self, call: &Call, _: &[usize]) -> Result<Tensor, Reason> {
        let x = self.take(call)?;
        self.late(call, &x);
        Ok(x)
    }

    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        let y = Bare(self).all_reduce_ordered(call, order, op, x)?;
        self.late(call, x);
        Ok(y)
    }

    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let y = Bare(self).all_gather(call, axis, order, x)?;
        self.late(call, x);
        Ok(y)
    }

    fn lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, Reason> {
        let halted = self.halted.clone();
        Ok(Lanes::new(names.iter().map(|n| (n.clone(), Box::new(Wire { lane: Some(n.clone()), ..self.clone() }) as Lane)), move || halted.store(true, Ordering::Relaxed)))
    }

    fn stop(&mut self, why: &str) {
        self.post.stopped.lock().unwrap().get_or_insert_with(|| format!("device {}: {why}", self.device));
    }
}
