"""The lines of a function."""

import ast
from typing import Any

from .._source import Reported, Shape, names_of
from .._text import Mark, Text, concat, join
from .._words import code
from ..errors import ModelError
from . import twice
from .part import Part
from .values import UNKNOWN, Frame, Setting, Several, Stacked, Tensor, Unknown, Value, what

MAX_LINES = 200_000


def all_good(all: list[bool]) -> bool:
    return False not in all


class Lines(Part):
    def block(self, f: Frame, body: list[ast.stmt]) -> bool:
        """Whether the lines have returned."""
        for s in body:
            try:
                if self.line(f, s):
                    return True
            except Reported:
                if isinstance(s, (ast.If, ast.For)):
                    # what follows depends on it
                    raise
                for n in ast.walk(s):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        f.values[n.id] = UNKNOWN
        return False

    def write(self, f: Frame, s: ast.stmt, text: Text) -> None:
        f.lines.append(Mark(f.d.file, s, text))
        if len(f.lines) > MAX_LINES:
            self.wrong(f, s, f"this function has more than {MAX_LINES} lines")
            raise ModelError(self.b.problems)

    def line(self, f: Frame, s: ast.stmt) -> bool:
        self.b.spend(f, s)
        match s:
            case ast.Assign(targets=[target], value=value):
                self.assign(f, s, names_of(target) or [], value, None)
            case ast.AnnAssign(target=ast.Name() as target, annotation=note, value=ast.expr() as value):
                self.assign(f, s, [target], value, note)
            case ast.Return(value=ast.expr() as value):
                self.leave(f, s, value)
                return True
            case ast.If(test=test, body=a, orelse=b):
                return self.block(f, a if self.b.expressions.setting(f, test, "a condition") else b)
            case ast.For():
                return self.loop(f, s)
        return False

    def assign(self, f: Frame, s: ast.stmt, names: list[ast.Name], value: ast.expr, note: ast.expr | None) -> None:
        if len(names) > 1 and isinstance(value, (ast.Tuple, ast.List)):
            self.wrong(f, value, "several values cannot be given names in one line", "write one line for each")
            raise Reported
        e = self.b.expressions.eval(f, value)
        v = e.value
        ty: Text = ""
        if note:
            t = self.b.reader.read_type(f.d.file, note, f.d.axes, f.d.find, f.d.node.name)
            if not isinstance(t, Shape) or t.open or not isinstance(v, (Tensor, Unknown)):
                self.wrong(f, note, "only a tensor can have a type here, and it is a shape like `{tok, hidden}`")
                raise Reported
            want = Tensor(tuple(self.b.names.axis(f, n) for n in t.axes))
            if isinstance(v, Tensor) and not self.b.expressions.fits(f, names[0], want, v, code(names[0].id), ("declared", "result")):
                raise Reported
            ty = concat(" : ", Mark(f.d.file, note, self.b.groups.write_type(t, f.axes)))
        if v is UNKNOWN:
            raise Reported
        if isinstance(v, Setting):
            all: Any = (v.value,)
            if len(names) > 1:
                r = self.b.expressions.compute(f, value, tuple, v.value).value
                if not isinstance(r, Setting):
                    raise Reported
                all = r.value
            values: tuple[Value, ...] = tuple(map(Setting, all))
        else:
            values = v.values if isinstance(v, Several) else (v,)
        if len(values) != len(names):
            self.wrong(
                f,
                value,
                f"the right side has {len(values)} value{'s' * (len(values) != 1)}, but the left side has {len(names)} name{'s' * (len(names) != 1)}",
            )
            raise Reported
        if isinstance(v, Stacked) and v.part:
            self.wrong(f, value, "a part of the layers can only be used in `for … in …:`")
            raise Reported
        f.values |= {n.id: x for n, x in zip(names, values, strict=True)}
        if not isinstance(v, Setting) and all_good([self.b.reader.name(f.d.file, n, n.id) for n in names]):
            left = join(", ", [Mark(f.d.file, n, n.id) for n in names])
            self.write(f, s, concat(left, ty, " = ", e.text))

    def leave(self, f: Frame, s: ast.stmt, value: ast.expr) -> None:
        all = value.elts if isinstance(value, ast.Tuple) else [value]
        results: list[Value] = []
        texts: list[Text] = []
        for k, n in enumerate(all):
            good = True
            e = self.b.expressions.eval(f, n)
            if isinstance(e.value, Several):
                self.wrong(f, n, f"this is {what(e.value)}", "give each a name first: `a, b = …`")
            elif not isinstance(e.value, (Tensor, Unknown)):
                self.wrong(f, n, f"a model function returns tensors, but this is {what(e.value)}")
            elif isinstance(e.value, Tensor) and (want := self.said(f, k)):
                lost = [name for name, a in f.axes.items() if a in want.axes and a not in e.value.axes]
                help = twice.diagonal(f, lost[0]) if len(lost) == 1 else []
                good = self.b.expressions.fits(f, n, want, e.value, f"the result of `{f.d.node.name}`", ("declared", "result"), *help)
            results.append(e.value if isinstance(e.value, Tensor) and good else UNKNOWN)
            texts.append(e.text)
        if not all:
            self.wrong(f, value, "a model function has to return a tensor")
            results = [UNKNOWN]
        self.write(f, s, concat("return ", join(", ", texts)))
        f.results = tuple(results)

    def said(self, f: Frame, k: int) -> Tensor | None:
        """Result `k` as the head of the function has it. `None` if the text of the model does not say it, or if an axis is not there yet."""
        all = f.d.returns or []
        if k >= len(all) or all[k].open or f.above and any(t.open for t in all):
            return None
        axes = tuple(a for n in all[k].names if (a := f.axes[n]))
        return Tensor(axes) if len(axes) == len(all[k].names) else None

    def loop(self, f: Frame, s: ast.For) -> bool:
        over = self.b.expressions.eval(f, s.iter).value
        names = names_of(s.target) or []
        match over:
            case Unknown():
                raise Reported
            case Stacked():
                self.b.loops.layers(f, s, over, names)
                return False
            case Setting(value=v):
                r = self.b.expressions.compute(f, s.iter, iter, v).value
                if not isinstance(r, Setting):
                    raise Reported
                for x in r.value:
                    self.b.spend(f, s)
                    all: tuple[Any, ...] = (x,)
                    if isinstance(s.target, ast.Tuple):
                        t = self.b.expressions.compute(f, s.target, tuple, x).value
                        all = t.value if isinstance(t, Setting) else ()
                    if len(all) != len(names):
                        self.wrong(f, s.target, f"there are {len(names)} names for {len(all)} values")
                        raise Reported
                    f.values |= {n.id: Setting(x) for n, x in zip(names, all, strict=True)}
                    if self.block(f, s.body):
                        return True
                return False
        self.wrong(
            f,
            s.iter,
            f"a loop needs a `Stack` or something known now, but this is {what(over)}",
            "the number of rounds cannot depend on a tensor",
        )
        raise Reported
