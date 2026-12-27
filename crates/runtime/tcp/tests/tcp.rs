//! The transport by itself: devices are threads, and their calls are written by hand.

use moonlet::{InstrRef, ReduceOp};
use moonlet_runtime::{Call, Format, Tensor, Transport};
use moonlet_split::Fingerprint;
use moonlet_tcp::{Host, Run, Tcp, TcpError};
use std::io::Write;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;
use test_case::test_case;

/// Until the devices have met. Long, because a computer that is busy starts threads late.
const LIMIT: Duration = Duration::from_secs(60);

fn id(name: &str) -> InstrRef {
    let line = format!("{name}: load x ← ext → x : {{a:1}} f64");
    let placed: moonlet::Placed = line.parse().unwrap();
    InstrRef { section: None, binary: placed.binary, id: placed.instr.id }
}

fn run(devices: usize) -> Run {
    Run { source: Fingerprint::of("test"), devices }
}

fn host() -> (Host, SocketAddr) {
    let h = Host::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let at = h.address().unwrap();
    (h, at)
}

/// Runs `f` on every device.
fn all<T: Send>(devices: usize, f: impl Fn(usize, Tcp) -> T + Sync) -> Vec<T> {
    let (h, at) = host();
    let (mut h, f) = (Some(h), &f);
    std::thread::scope(|s| {
        let start = |device| {
            let h = h.take();
            s.spawn(move || {
                let net = match h {
                    Some(h) => h.meet(run(devices), LIMIT),
                    None => Tcp::join(at, run(devices), device, LIMIT),
                };
                f(device, net.unwrap())
            })
        };
        let threads: Vec<_> = (0..devices).map(start).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// With 1e16, 1 and −1e16 the order of summation shows: (1e16 + 1) − 1e16 is 0, but (1e16 − 1e16) + 1 is 1.
#[test]
fn sums_are_made_in_the_order_of_the_devices() {
    let (x, ar) = ([1e16, 1.0, -1e16, 1.0], id("nvswitch:ar1"));
    let sums = all(4, |device, mut net| {
        let call = Call { id: &ar, group: &[0, 1, 2, 3], device, format: Format::f64() };
        net.all_reduce(&call, ReduceOp::Sum, &Tensor::full(vec![2], x[device])).unwrap()
    });
    assert!(sums.iter().all(|s| s.data() == [((x[0] + x[1]) + x[2]) + x[3]; 2]), "{sums:?}");
    assert_eq!(sums[0].data()[0], 1.0);
}

/// 256 has no neighbour 257 in `bf16`: the sum is rounded once at the end, and not after every device.
#[test]
fn a_sum_is_rounded_once_and_sent_in_its_type() {
    let (x, ar, sd) = ([256.0, 1.0, 1.0, 1.0], id("nvswitch:ar1"), id("nvswitch:sd1"));
    let sums = all(4, |device, mut net| {
        let call = Call { id: &ar, group: &[0, 1, 2, 3], device, format: Format::standard("bf16") };
        net.all_reduce(&call, ReduceOp::Sum, &Tensor::full(vec![2], x[device])).unwrap()
    });
    // 259 is nearer to 260 than to 258, and 257 would have become 256
    assert!(sums.iter().all(|s| s.data() == [260.0; 2]), "{sums:?}");
    let failed = all(2, |device, mut net| {
        let call = Call { id: &sd, group: &[0, 1], device, format: Format::standard("bf16") };
        let done = if device == 0 { net.send(&call, &Tensor::full(vec![2], 257.0)) } else { net.recv(&call, &[2]).map(drop) };
        done.inspect_err(|e| net.stop(&e.to_string())).unwrap_err().to_string()
    });
    assert_eq!(failed[0], "the cell [0] is 257.0, which `bf16` cannot hold");
}

/// Groups that work at the same time, a gather along the first axis, and an order that is not ascending.
#[test]
fn pieces_go_where_order_says() {
    let ag = id("nvswitch:ag1");
    let got = all(4, |device, mut net| {
        let group = if device < 2 { [0, 1] } else { [2, 3] };
        net.all_gather(&Call { id: &ag, group: &group, device, format: Format::f64() }, 0, &[1, 0], &Tensor::full(vec![1, 2], device as f64)).unwrap()
    });
    let want = [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [3.0, 3.0, 2.0, 2.0], [3.0, 3.0, 2.0, 2.0]];
    assert!(got.iter().zip(want).all(|(g, w)| g.shape() == [2, 2] && g.data() == w), "{got:?}");
}

/// Both devices write 16 MB at each other, so neither message fits into the buffers. Programs from `split` never do this.
#[test]
fn two_devices_that_both_send_get_an_error() {
    let (a, b) = (id("nvswitch:sd1"), id("nvswitch:sd2"));
    // without an error, both would wait for ever
    let errors = all(2, |device, mut net| {
        let (id, group) = if device == 0 { (&a, [0, 1]) } else { (&b, [1, 0]) };
        let e = net.send(&Call { id, group: &group, device, format: Format::f64() }, &Tensor::full(vec![2 << 20], 1.0)).unwrap_err().to_string();
        net.stop(&e);
        e
    });
    assert!(errors.iter().any(|e| e.contains("do not communicate in the same order")), "{errors:?}");
}

/// A message of another size is not read as a value.
#[test]
fn a_message_of_the_wrong_size_is_an_error() {
    let sd = id("nvswitch:sd1");
    let r = all(2, |device, mut net| {
        let call = Call { id: &sd, group: &[0, 1], device, format: Format::f64() };
        if device == 0 { net.send(&call, &Tensor::full(vec![3], 1.0)).map(|_| None) } else { net.recv(&call, &[2]).map(Some) }
    });
    assert_eq!(r[1].as_ref().unwrap_err().to_string(), "device 0 sent 24 bytes instead of 16");
}

/// Device 2 is dropped without a word, like a process that dies. Device 0 waits for it and names it, also to device 1.
#[test]
fn a_device_that_is_gone_is_named() {
    let ar = id("nvswitch:ar1");
    let r = all(3, |device, mut net| {
        if device == 2 {
            return String::new();
        }
        let e = net.all_reduce(&Call { id: &ar, group: &[0, 1, 2], device, format: Format::f64() }, ReduceOp::Sum, &Tensor::full(vec![1 << 20], 1.0)).unwrap_err().to_string();
        net.stop(&e);
        e
    });
    assert_eq!(r[0], "device 2 closed its connection");
    assert_eq!(r[1], "the run was stopped by device 0: device 2 closed its connection");
}

/// Device 2 gives its value and then dies, so device 0 notices it only when it sends the sum. The devices before it have the sum, and
/// those after it are told why they do not get it.
#[test]
fn a_device_that_dies_before_it_gets_the_sum_is_named() {
    let ar = id("nvswitch:ar1");
    let r = all(4, |device, mut net| {
        let (call, x) = (Call { id: &ar, group: &[0, 1, 2, 3], device, format: Format::f64() }, Tensor::full(vec![1 << 20], 1.0));
        if device == 2 {
            net.send(&call.between(&[2, 0]), &x).unwrap();
            return String::new();
        }
        let sum = net.all_reduce(&call, ReduceOp::Sum, &x).map(|sum| sum.data()[0].to_string());
        sum.unwrap_or_else(|e| {
            net.stop(&e.to_string());
            e.to_string()
        })
    });
    assert_eq!(r, ["device 2 closed its connection", "4", "", "the run was stopped by device 0: device 2 closed its connection"]);
}

/// Device 0 stops without having read what device 1 sent. The reason must arrive all the same, for messages that fit into the
/// buffers and for others.
#[test_case(8; "it fits into the buffers")]
#[test_case(4 << 20; "it does not fit into the buffers")]
fn the_reason_arrives_even_if_something_was_not_read(cells: usize) {
    let ar = id("nvswitch:ar1");
    let r = all(2, |device, mut net| {
        if device == 0 {
            std::thread::sleep(Duration::from_millis(100));
            net.stop("out of memory");
            return String::new();
        }
        let e = net.all_reduce(&Call { id: &ar, group: &[0, 1], device, format: Format::f64() }, ReduceOp::Sum, &Tensor::full(vec![cells], 1.0)).unwrap_err().to_string();
        net.stop(&e);
        e
    });
    assert_eq!(r[1], "the run was stopped by device 0: out of memory");
}

#[test]
fn strangers_are_ignored() {
    let (h, at) = host();
    let mut other = TcpStream::connect(at).unwrap();
    other.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    let r = std::thread::scope(|s| {
        let one = s.spawn(|| Tcp::join(at, run(2), 1, LIMIT).map(|_| ()));
        (h.meet(run(2), LIMIT).map(|_| ()), one.join().unwrap())
    });
    assert!(matches!(r, (Ok(()), Ok(()))), "{r:?}");
}

#[test_case("0.0.0.0:0"; "all addresses")]
#[test_case("192.168.0.1:4000"; "an address of the network")]
#[test_case("[::]:0"; "all addresses of version 6")]
fn addresses_that_others_can_reach_are_refused(at: &str) {
    let at = at.parse().unwrap();
    assert!(Host::bind(at).err().unwrap().to_string().contains("not a loopback address"));
    assert!(Tcp::join(at, run(2), 1, LIMIT).err().unwrap().to_string().contains("not a loopback address"));
}

#[test]
fn devices_must_agree_on_their_number() {
    let (h, at) = host();
    let (a, b) = std::thread::scope(|s| {
        let one = s.spawn(|| Tcp::join(at, run(3), 1, LIMIT).err().unwrap());
        (h.meet(run(2), LIMIT).err().unwrap(), one.join().unwrap())
    });
    assert_eq!(a.to_string(), "device 1 expects 3 devices, here there are 2");
    assert_eq!(b.to_string(), format!("the run was stopped by device 0: {a}"));
}

#[test_case(0; "that of device 0")]
#[test_case(2; "one more than the last")]
fn a_number_that_no_other_device_can_have_is_refused(device: usize) {
    let (h, at) = host();
    let (a, b) = std::thread::scope(|s| {
        let one = s.spawn(move || Tcp::join(at, run(2), device, LIMIT).err().unwrap());
        (h.meet(run(2), LIMIT).err().unwrap(), one.join().unwrap())
    });
    assert!(matches!(a, TcpError::Number { device: d, last: 1 } if d == device), "{a}");
    assert_eq!(b.to_string(), format!("the run was stopped by device 0: {a}"));
}
