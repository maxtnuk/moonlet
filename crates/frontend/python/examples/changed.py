"""Two plans that were written by hand, compared with the model."""

from pathlib import Path

from moonlet.dtypes import f64
from moonlet.model import Model, Plan
from moonlet.ops import dot


def product[tok, a, b, c](
    x: {tok, a} @ f64,
    V: {a, b} @ f64,
    V2: {a, b} @ f64,
    W: {b, c} @ f64,
) -> {tok, c}:
    u = dot(x, V, over=a)
    return dot(u, W, over=b)


model = Model(product, {"tok": 8, "a": 4, "b": 6, "c": 5})

if __name__ == "__main__":
    for name in ("two-products", "two-products-wrong"):
        plan = Plan.of(Path(f"examples/{name}.system.moonlet"))
        print(plan.same(model))
