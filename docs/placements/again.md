# Divide along another axis from here on

The first `softmax` needs all of `h`, and the second one all of `tok`. No axis suits both:

```python
def both[tok, h, o](x: {tok, h}, w: {h, o}) -> {tok, o}:
    a = softmax(x, over=h)
    b = softmax(a, over=tok)
    return dot(b, w, over=h)


model = build(both, {"tok": 8, "h": 4, "o": 4})
chips = Topology("chip").group("node", 2, "nvswitch")
```

So the chips divide `tok` first, and `h` from `a` on. The entry `"a -> chip"` says how the chips divide `a` after it is made:

```python
if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": "tok", "a -> chip": "h"}).compile()
    plan.show("again.html")
    print(plan.text, end="")
```

The last part of the text of the plan, from `program` on:

<!-- run:
cp crates/frontend/python/examples/again.py .
python again.py | sed -n '/^program/,$p'
-->
```console
program
  chip:ld1: load x ← ext → x : {tok:8/chip, h:4} f32
  chip:ld2: load w ← ext → w : {h:4, o:4} f32 ^
  chip:e1: softmax x[tok/chip, h] over=h → a : {tok:8/chip, h:4} f32  after(chip:ld1)
  nvswitch:aa1: all_to_all a group=chip from=tok to=h order=[0 1] → a.again1 : {tok:8, h:4/chip} f32  after(chip:e1)
  chip:e2: softmax a.again1[tok, h/chip] over=tok → b : {tok:8, h:4/chip} f32  after(nvswitch:aa1)
  chip:m1: matmul b[tok, h/chip], w[h/chip, o] contract=h → both.p : {tok:8, o:4} f32 +chip  after(chip:e2, chip:ld2)
  nvswitch:ar1: all_reduce both.p group=chip op=sum order=[0 1] → both : {tok:8, o:4} f32 ^  after(chip:m1)
  return both
```

<!-- page: again.html at step 2 -->

- **step 1**: `chip:e1` makes `a`, on each chip for half of the tokens.
- **step 2**: in `nvswitch:aa1`, every chip gives each other one a different piece. This is an [`all_to_all`](../plan/communication.md#all_to_all-divide-along-another-axis). Then each has half of the columns, `h:4/chip`, for all tokens.
- **step 3**: `chip:e2` goes along `tok`, on each chip for its half of the columns.
- **step 5**: `nvswitch:ar1` adds the parts of the result, because the last product sums over the columns.

## Without the entry

The compiler gathers all of `a`, and [says so](gathering.md):

```python
if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": "tok"}).compile()
    plan.show("without.html")
    print(*plan.gathers)
```

It prints:

<!-- run:
cp crates/frontend/python/examples/again_without.py .
python again_without.py
-->
```console,wrap
again.py:11:9: note: `both`: `b = softmax over tok (a)` cannot read the pieces of `a`, so `tok` is gathered over `chip`. Each `chip` receives 64 bytes and holds 128
  | b = softmax(a, over=tok)
  |     ^^^^^^^^^^^^^^^^^^^^
  help: to write it in the placement: `"a ->": "whole"`
```

<!-- page: without.html at step 2 -->

- **step 2**: `nvswitch:ag1` gives each chip all of `a`: 64 bytes are received, and 32 with the entry.
- **step 4**: in `chip:m1` both chips compute the whole result, so nothing is sent after it.

**The entry does not always make a program faster.** It sends less in step 2, but the result is then in parts and has to be put together at the end. [Compare the two](../plan/compare.md) for your sizes.

## When all of it is gathered

Also with the entry there is an `all_gather`, and each step then takes the piece that it needs,

- if one of the steps that read `a` needs all of it, as another `softmax` over `h` does;
- if the model returns `a`;
- if several levels divide the same axis, `{"node,chip": "tok"}`, and the next step needs all of it.

`plan.warnings` then says why, and how many bytes a chip receives. `"a ->": "whole"` always gathers, over all levels, and `"a -> chip": "whole"` over one.

## More about the entry

- It comes before the [rules](communication.md) that say what a device has of a value.
- `"a -> chip"` changes only what the chips divide. What the nodes divide stays, and keeps its padding.
- If the pieces that stay are not next to each other, as with `"a -> node": "whole"` for an axis that `"node,chip"` divides, all of the axis is gathered first.
- **The name** is that of an input, or the left side of a line. In a function that is called, the name of the function comes first, `attention.k`, and the entry is about every call and every layer. A part of a line has no name, and a name that is used for several values does not say which, so give the value one in the model.
- Layers that repeat cannot read such a value, and the compiler says so. They still have to give back values that are divided like those they get.
- An entry that changes nothing gets a warning.
- [In the text of a placement](lines.md), it is the line `a → chip: h`.

Try it: `python crates/frontend/python/examples/again.py`, [the whole file](../../crates/frontend/python/examples/again.py)
