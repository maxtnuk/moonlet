# Build wheels of the Python package

A wheel has the Rust part already compiled, so who installs it needs no Rust. This makes them for Linux, with the source archive, in `dist/`:

```bash
cd crates/frontend/python
pip install --group wheels
./build_wheels.sh
pip install dist/moonlet-*_x86_64.whl
```

- **What it needs:** `rustup`, and an x86_64 computer with Linux. That makes both wheels, for x86_64 and aarch64. No container is needed: [zig](https://ziglang.org), which comes with the second line, links for an older Linux than the one it runs on.
- **The same commit gives the same files** in any folder.
- **Where they install:** where glibc is 2.28 or newer (`manylinux_2_28`), such as Debian 10, Ubuntu 20.04, RHEL 8 and later. The wheels of PyTorch ask for the same.
- **Not for Alpine** (musl), because PyTorch has no wheels for it either. The source archive is not tried there.
- **The command `moonlet`** is not in a wheel. [Install Moonlet](../install.md#the-command-moonlet) says how to get it.

The workflow [`wheels.yml`](../../.github/workflows/wheels.yml) runs the same script. Nothing publishes the wheels.
