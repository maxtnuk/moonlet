# moonlet-same

Checks that a plan computes what its model says. Nothing is run, so the size of the model does not matter.

The plan must have no violations (`moonlet check`). Then the type of every value says which whole value its pieces make, and what only moves pieces (`all_reduce`, `switch_reduce`, `all_gather`, `all_to_all`, `send`, `copy`, `pad`, `trim`) can be left out. What is left is a program for one device, and every value in it must be the same expression as in the model.

```rust
use moonlet_same::{same, Answer};

let model = "f(x : {tok:8, hidden:4}, w : {hidden, ffn:16}):\n  return x *[hidden] w\n";
let (flat, _) = moonlet_logical::flatten(&model.parse().unwrap(), Default::default()).unwrap();
let system = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f32
  chip:ld2: load w ← ext → w : {hidden:4/chip, ffn:16} f32
  chip:m1: matmul x[tok, hidden/chip], w[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f32 ^  after(chip:m1)
  return y
";
let system = moonlet::System::parse("f", system).unwrap();
assert_eq!(same(&flat, "f", &system, &moonlet::ops::known(), &[]).unwrap(), Answer::Same(moonlet_same::Same::default()));
```

Loops are written out first. A loop can also count its rounds, read entry `n` of a table in each (`lookup x[tok, h], n[] axis=tok`), and give the values of all rounds as one tensor: `mul one[tok/l], y[h] → y.l : {tok:8/l, h:4}`, where `one` is 1 everywhere. This is what a `repeat` over tokens computes. One entry of that tensor is the value of its round. The numbers are followed from the lines that make them, so a loop that begins at 1, counts by 2 or has a round less does not give the values of the model. The rounds of a loop that carries nothing can also make the pieces of a value, or the parts of a sum, as devices do: `silu x[tok/i, h]`. Then its lines are read as if they took all pieces at once, because the rules for types say that the pieces of all rounds are the value. For any other loop that makes pieces, such as one that also carries a value or reads another entry of an input in every round, the answer is an error.

A plan can also compute a part of an axis at a time: it cuts `x` along `tok`, does the same with every part, and joins the results. This is the value of the model if every instruction computes each entry of `tok` by itself, as the definition of an instruction says of an axis that may be divided. If a `matmul` or `sum` adds up the axis, the results of all parts have to be added, each once. A `softmax` over `tok` in a part is not known, and neither is a position that is counted in it or an `rmsnorm_apply`, which divides by the size of the axis. If the devices divide the axis too, the plan can take it apart with `unflatten`, cut one of the new axes, and put them together again with `flatten`. If the model renames the axis, the plan can do that with every part. The other axes need the names that they have in the model. The other way round, a model in parts and a plan of the whole, is not seen.

Another expression need not give another value: `(a + b) + c` and `a + (b + c)` are two. So the answer is `Different` only if that is certain: one side does not read an input that the other needs, the only difference is another input or another `eps` or axis in the same instruction, or the result is in another form. An input counts as needed only if the result was seen to change with it, in a small computation with one number for each tensor, because it can cancel out, as `x` does in `(x + y) - x`. Everything else is the error `Unproven`, with the first line that the model does not have.

If somebody puts the work of several instructions into one, such as `attention`, its definition says only what becomes of the axes. The answer is then an error, "nothing says what attention computes". With its name in the last argument, its result is taken for the value of the model that has the same name, the rest is compared, and `Answer::Same` has what the instruction must compute for that:

```text
attention(q, k, v):
  return softmax(q *[hd] k, over=t) *[t] v
```

This is for a person to compare with the kernel.

Not seen: a mistake in reading the model, since both sides begin with what `moonlet_logical::flatten` gives; a kernel that computes something else than its instruction says; and rounding.
