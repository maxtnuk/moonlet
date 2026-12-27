"""A model in bf16, whose norm computes in f32."""

from moonlet.dtypes import bf16, f32, i32
from moonlet.model import Model
from moonlet.ops import convert, rmsnorm, take
from moonlet.weights import Params


class Net[vocab, hidden](Params):
    embed: {vocab, hidden}
    scale: {hidden} @ f32


def net[tok, vocab, hidden](
    ids: {tok} @ i32,
    p: Net[vocab, hidden] @ bf16,
) -> {tok, hidden} @ bf16:
    x = take(p.embed, ids, over=vocab)
    y = rmsnorm(convert(x, to=f32), over=hidden) * p.scale
    return convert(y, to=bf16)


model = Model(net, {"tok": 8, "vocab": 100, "hidden": 16})

if __name__ == "__main__":
    print(model.text, end="")
