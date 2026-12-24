"""A model whose number of tokens is known only when it runs."""

from moonlet.model import UpTo, build
from moonlet.ops import dot, softmax


def logits[tok, hidden, vocab](x: {tok, hidden}, w: {hidden, vocab}) -> {tok, vocab}:
    return softmax(dot(x, w, over=hidden), over=vocab)


model = build(logits, {"tok": UpTo(4096), "hidden": 64, "vocab": 1000})

if __name__ == "__main__":
    print(model.text, end="")
