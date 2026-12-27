"""Calls, whatever is called, and which argument is for which input."""

import ast
import dataclasses
from functools import partial
from types import FunctionType

from .._instead import has_formula, no_operation, own_operation, regrouped
from .._source import Def, Param, Reported, importer
from .._tensor import Operation
from .._text import Renamed, concat, join
from .._words import codes, near
from ..errors import ModelError
from ..weights import Params
from .part import Part
from .settings import BUILTINS, OPS
from .values import NOTHING, UNKNOWN, Expr, Frame, Setting, Several, Stacked, Tensor, what


class Calls(Part):
    def of_shape(self, func: ast.Attribute, args: list[ast.expr], t: Tensor) -> tuple[str, ...]:
        """Help for `x.reshape(5, 8)` or `x.reshape((5, 8))`. Only for numbers in the text: anything else can have a mistake of its own."""
        try:
            shape = [ast.literal_eval(a) for a in args]
        except ValueError:
            return ()
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = list(shape[0])
        axes = [(a.name, a.size) for a in t.axes if isinstance(a.size, int)]
        if len(axes) < len(t.axes) or not all(type(n) is int for n in shape):
            return ()
        return regrouped(func.value.id if isinstance(func.value, ast.Name) else "x", axes, shape)

    def call(self, f: Frame, node: ast.Call) -> Expr:
        if isinstance(node.func, ast.Name) and not self.b.names.known(f, node.func.id):
            over = any(k.arg == "over" for k in node.keywords)
            return self.b.names.missing(f, node.func, partial(no_operation, over=over))
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("reshape", "view"):
            t = self.b.expressions.eval(f, node.func.value).value
            if t is UNKNOWN:
                return NOTHING
            if isinstance(t, Tensor) and (help := self.of_shape(node.func, node.args, t)):
                return self.wrong(f, node.func, f"{what(t)} has no `{node.func.attr}`", *help)
        c = self.b.expressions.eval(f, node.func).value
        if c is UNKNOWN:
            return NOTHING
        fn = c.value if isinstance(c, Setting) else None
        name = ast.unparse(node.func)
        if importer(fn):
            return self.wrong(f, node.func, f"`{name}` cannot be called in a model function", "import at the top of the file")
        if isinstance(fn, FunctionType) and fn in OPS.values():
            return self.b.operations.apply(f, node, fn, name)
        if isinstance(fn, Operation):
            return self.b.definitions.call(f, node, fn, name)
        # its source is no model function, and its mistakes would be shown in a file of PyTorch
        if isinstance(fn, FunctionType) and fn.__module__.split(".")[0] != "torch":
            return self.call_function(f, node, self.function(f, node, fn))
        if any(fn is b for b in BUILTINS):
            if node.keywords:
                if name in OPS:
                    says = f"this `{name}` is the one of Python, which does not take `{node.keywords[0].arg or '**'}`"
                    return self.wrong(f, node, says, f"`from moonlet.ops import {name}`")
                return self.wrong(f, node, f"`{name}` can only have plain arguments here")
            if (
                fn is len
                and len(node.args) == 1
                and isinstance(s := self.b.expressions.eval(f, node.args[0]).value, Stacked)
                and s.axis.size is not None
            ):
                return Expr(Setting(self.b.expressions.layers(f, node, s.axis)))
            return self.b.expressions.compute(f, node, fn, *(self.b.expressions.setting(f, a, f"what `{name}` gets") for a in node.args))
        if isinstance(fn, type) and issubclass(fn, Params):
            return self.wrong(f, node, "weights cannot be made in a function", "they are inputs of the model")
        if c and not isinstance(c, Setting):
            return self.wrong(f, node.func, f"`{name}` is {what(c)}, not a function")
        last = name.split(".")[-1]
        if fn is not None and getattr(fn, "__module__", "") == "math" and (help := self.of_numbers(f, node, last)):
            return self.wrong(f, node.func, f"`{name}` cannot be called in a model function", help)
        instead = (f"write `{last}(…)`, with `{last}` from `moonlet.ops`",) if last in OPS else own_operation(last)
        if last not in OPS and not has_formula(last):
            called = ", ".join(b.__name__ for b in BUILTINS)
            help = f"only model functions, the operations of moonlet, and `{called}` can be called. Compute other settings before calling `build`"
            instead = (help, *instead)
        return self.wrong(f, node.func, f"`{name}` cannot be called in a model function", *instead)

    def of_numbers(self, f: Frame, node: ast.Call, name: str) -> str | None:
        """For a function of `math` that gets no tensor: the operation of the same name would refuse it."""
        given = [self.b.expressions.eval(f, a).value for a in node.args]
        if not given or not all(isinstance(v, Setting) and isinstance(v.value, int | float) for v in given):
            return None
        if name == "sqrt" and len(given) == 1:
            n = ast.unparse(node.args[0])
            return f"write `{n if isinstance(node.args[0], ast.Name | ast.Attribute | ast.Constant) else f'({n})'} ** 0.5`"
        return "compute this number before `build`, and give it to the model as a setting, such as `scale: float`"

    def function(self, f: Frame | None, node: ast.AST | None, fn: FunctionType) -> Def:
        try:
            return self.b.reader.function(fn)
        except ModelError as e:
            if f is None or node is None:
                raise
            for p in e.problems:
                self.b.problems.append(p if p.place else dataclasses.replace(p, place=f.d.file.place(node), calls=self.b.stack))
            raise Reported from None

    def match(self, f: Frame, node: ast.Call, name: str, params: list[Param]) -> dict[str, ast.expr]:
        """Which argument is for which input, as Python decides it."""
        out: dict[str, ast.expr] = {}
        places = [p for p in params if not p.keyword_only]
        usage = f"it is called as `{name}({', '.join(p.name + ('=…' if p.keyword_only else '') for p in params if not (p.keyword_only and p.default))})`"
        bad = False
        if len(node.args) > len(places):
            self.wrong(f, node.args[len(places)], f"`{name}` gets too many values", usage)
            raise Reported
        for p, a in zip(places, node.args):
            out[p.name] = a
        for k in node.keywords:
            to = next((p for p in params if p.name == k.arg and not p.positional_only), None)
            if to is None:
                self.wrong(f, k, f"`{name}` does not take `{k.arg}`", *(near(k.arg or "", [p.name for p in params]) or (usage,)))
                bad = True
            elif to.name in out:
                self.wrong(f, k, f"`{name}` gets `{k.arg}` twice", usage)
                bad = True
            else:
                out[to.name] = k.value
        missing = [p.name for p in params if p.name not in out and not p.default]
        if missing and not bad:
            self.wrong(f, node, f"`{name}` needs more: {codes(missing)}", usage)
        if missing or bad:
            raise Reported
        return out

    def call_function(self, f: Frame, node: ast.Call, d: Def) -> Expr:
        if d.empty:
            # its keys can be axes, which only an operation takes
            return NOTHING
        args = self.match(f, node, d.node.name, d.params)
        given = {k: (self.b.expressions.eval(f, n), n) for k, n in args.items()}
        r = self.b.functions.enter(f, node, d, given)
        if r is None:
            return NOTHING
        call, results = r
        values = join(", ", [given[p.name][0].text for p in d.params if p.type])
        v = results[0] if len(results) == 1 else Several(results)
        return Expr(v, concat(call, "(", values, Renamed(call), ")"))
