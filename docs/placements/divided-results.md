# Keep a result divided

The pieces of a returned value are gathered, unless a line keeps them.

A gathered cache would be cut again in the next run. `"k.kv"` for a returned value `k` says that the chips keep their pieces of `kv`:

```python
def step[kv, h](q: {kv, h}, kc: {kv, h}):
    kc = kc + q
    y = silu(kc)
    return y, kc


model = Model(step, {"kv": 4, "h": 8})
chips = Topology("chip").group("node", 2, "nvswitch")
```

```python
if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": ["kv", "kc.new.kv"]}).compile()
    plan.show("divided.html")
    print(plan.text, end="")
```

The last part of the text of the plan, from `program` on:

<!-- run:
cp crates/frontend/python/examples/kept.py .
python kept.py | sed -n '/^program/,$p'
-->
```console
program
  chip:ld1: load q ← ext → q : {kv:4/chip, h:8} f32
  chip:ld2: load kc ← ext → kc : {kv:4/chip, h:8} f32
  chip:e1: add kc[kv/chip, h], q[kv/chip, h] → kc.new : {kv:4/chip, h:8} f32  after(chip:ld2, chip:ld1)
  chip:e2: silu kc.new[kv/chip, h] → y.s : {kv:4/chip, h:8} f32  after(chip:e1)
  nvswitch:ag1: all_gather y.s group=chip axis=kv order=[0 1] → y : {kv:4, h:8} f32 ^  after(chip:e2)
  return y, kc.new
```

<!-- page: divided.html at step 3 -->

- **step 1**: `chip:e1` makes `kc.new`, on each chip the piece `kv:4/chip`.
- **step 3**: `nvswitch:ag1` gathers `y`, and only `y`. The pieces of the cache stay where they are.

More about the line:

- **Which name?** After `return y`, also of a single value, it is `y`. After a formula, `return x + y`, it is the name of the function: `"step.kv"`. The result itself is always [called like the function](lines.md#names-of-the-results) if it is the only one.
- `kc.new` is the result that is [called like the input](lines.md#names-of-the-results) `kc`. `"kc.kv"` divides the input.
- The line divides nothing. If `kv` of the result is not divided over exactly these levels, the compiler stops. All other axes are gathered.
- **From Python**, the pieces stay on the devices [from one run to the next](../running/tokens.md).
- `moonlet run` writes the pieces and also puts them together in `kc.new.npy`. Rename that file, and it is the next input. If the axis is padded, the file has the padding too, and is the next input as it is: the program pads this input by itself, and refuses a file whose added cells are not 0. This is not so for an axis with an upper bound: there a longer file is a longer input, so cut the padding off.

Try it: `python crates/frontend/python/examples/kept.py`, [the whole file](../../crates/frontend/python/examples/kept.py)
