# moonlet-tcp

The devices of a run find each other and exchange values over TCP. It uses only the standard library.

**Only for one computer.** The connections are neither authenticated nor encrypted, so only loopback addresses are accepted.

```rust
use moonlet_split::Fingerprint;
use moonlet_tcp::{Host, Run, Tcp};
use std::time::Duration;

let run = Run { source: Fingerprint::of("the text of the system"), devices: 2 };
let limit = Duration::from_secs(5);
let host = Host::bind("127.0.0.1:0".parse().unwrap()).unwrap(); // device 0 listens
let at = host.address().unwrap();
std::thread::scope(|s| {
    let one = s.spawn(move || Tcp::join(at, run, 1, limit).map(|_| ()));
    host.meet(run, limit).unwrap();
    one.join().unwrap().unwrap();
});
```

Both ends now have a `Tcp`, which implements `Transport` of [moonlet-runtime](../runtime/README.md).

- Another way to communicate: [A transport](../../../docs/extending.md#a-transport).
- What happens if a device fails: [Tools reference](../../../docs/tools-reference.md#running-device-programs).
