"""One setting decides how many of the layers are mixtures of experts."""

from dataclasses import dataclass

from moonlet.layers import Mlp, mlp, norm
from moonlet.model import build
from moonlet.ops import dot, softmax, take, top_k
from moonlet.weights import Params, Stack


@dataclass(frozen=True)
class Config:
    moe: bool
    chosen: int = 2


class Dense[hidden, ffn](Params):
    norm: {hidden}
    mlp: Mlp[hidden, ffn]


class Moe[hidden, ffn, expert](Params):
    norm: {hidden}
    router: {hidden, expert}
    experts: Stack[expert, Mlp[hidden, ffn]]


class Net[hidden, ffn, expert, layer, moe_layer](Params):
    front: Stack[layer, Dense[hidden, ffn]]
    back: Stack[moe_layer, Moe[hidden, ffn, expert]] | None  # only if the model reads it


def dense[tok, hidden, ffn](x: {tok, hidden}, p: Dense[hidden, ffn]) -> {tok, hidden}:
    return x + mlp(norm(x, p.norm), p.mlp)


def moe[tok, hidden, ffn, expert, best](x: {tok, hidden}, p: Moe[hidden, ffn, expert], chosen: int) -> {tok, hidden}:
    h = norm(x, p.norm)
    score, which = top_k(dot(h, p.router, over=hidden), over=expert, k=chosen, to=best)
    y = mlp(h, take(p.experts, which, over=expert))
    return x + dot(softmax(score, over=best), y, over=best)


def net[tok, hidden, ffn, expert, layer, moe_layer](x: {tok, hidden}, p: Net[hidden, ffn, expert, layer, moe_layer], cfg: Config):
    for q in p.front:
        x = dense(x, q)
    if cfg.moe:
        for r in p.back:  # ty: ignore[not-iterable]
            x = moe(x, r, cfg.chosen)
    return x


SIZES = {"tok": 8, "hidden": 4, "ffn": 16, "expert": 8, "layer": 2, "moe_layer": 4}

if __name__ == "__main__":
    print(build(net, SIZES, cfg=Config(moe=False)).text)
    print(build(net, SIZES, cfg=Config(moe=True)).text, end="")
