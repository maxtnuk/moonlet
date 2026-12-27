"""Functions of a program that stand for one instruction of the system, whose inside is not compared.

    ops={"delta_rule": chunk_gated_delta_rule}                               # the sizes say which axes the result has
    ops={"delta_rule": (chunk_gated_delta_rule, "[1, tok, khead·per, vd]")}  # or this does

The recording has a line for each function, and two for each call, with all operations of the call between them:

    op delta_rule chunk_gated_delta_rule model.py:613 [1, tok, khead·per, vd]
    call 0 op::delta_rule(query=%7, key=%8, chunk_size=64) @ model.py:962
    called 0 -> [%31, none]

A function is seen wherever it was imported, since it is its code that is watched. Of one that stands in a wrapper it is the function inside.
A module is seen by its hooks. A call within another one of these belongs to the inside of that one.
"""

from __future__ import annotations

import inspect
import os
import re
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import CodeType, FrameType, FunctionType, MethodType
from typing import Any

import torch

from moonlet._recorded_names import dimension

from ._inputs import parts

type Stated = Callable[..., Any] | tuple[Callable[..., Any] | str, ...]
"""A function, or one with the axes of each of its results."""

_WATCH = sys.monitoring
_TOOL = "moonlet.torch"


def axes(text: str) -> str:
    """`[1, tok, khead·per]` as the recording has it, also from `1, tok, khead * per`."""
    inside = text.strip().removeprefix("[").removesuffix("]")
    if not inside.strip() or re.search(r"[\[\]]", inside):
        raise ValueError(f'`{text!r}` is not the axes of a result, such as `"[1, tok, heads·hd]"`, with 1 for a dimension of one cell')
    return "[" + ", ".join(dimension(a) for a in inside.split(",")) + "]"


class _Function:
    """What is watched, under the name of the instruction."""

    def __init__(self, op: str, given: Stated) -> None:
        f, *said = given if isinstance(given, tuple) else (given,)
        if not re.fullmatch(r"\w+", op):
            raise ValueError(
                f"`ops`: `{op}` is not the name of an instruction, as in the line `op {re.sub(r'\W+', '_', op)} …` of the model"
            )
        if any(not isinstance(a, str) for a in said):
            raise TypeError(f'`ops`: `{op}` must be a function, or a function with the axes of its results: `(f, "[tok, hidden]")`')
        self.op, self.axes = op, [axes(a) for a in said if isinstance(a, str)]
        self.module = f if isinstance(f, torch.nn.Module) else None
        self.of = f.__self__ if isinstance(f, MethodType) else None
        inner = inspect.unwrap(f.forward if isinstance(f, torch.nn.Module) else f)  # type: ignore[arg-type]
        inner = inner.__func__ if isinstance(inner, MethodType) else inner
        if not isinstance(inner, FunctionType):
            raise TypeError(
                f"`ops`: `{op}` is a `{type(f).__name__}`, and only functions that are written in Python and modules can be watched"
            )
        code = inner.__code__
        if code.co_flags & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR):
            raise TypeError(f"`ops`: `{inner.__name__}` gives its results bit by bit, so no call of it can stand for one instruction")
        self.inner, self.code = inner, code
        self.name = inner.__name__
        if self.module is not None:
            self.name = _name_of(self.module) or type(f).__name__
            # a module that is there for a function holds it
            held = (inspect.unwrap(g) for g in map(_content, inner.__closure__ or ()) if isinstance(g, FunctionType))
            code = next((g.__code__ for g in held if g.__name__ == self.name), code)
        self.place = f"{os.path.basename(code.co_filename)}:{code.co_firstlineno}"

    def is_in(self, frame: FrameType) -> bool:
        """Whether this frame is a call of this function, and not of another one with the same code, such as from a function that makes functions."""
        cells = zip(self.code.co_freevars, self.inner.__closure__ or (), strict=False)
        here = frame.f_locals
        first = self.code.co_varnames[:1]
        own = self.of is None or bool(first) and here.get(first[0]) is self.of
        return own and all(_content(c) is here.get(name) for name, c in cells)

    def arguments(self, frame: FrameType) -> dict[str, Any]:
        """What a call was given, by the names of the function."""
        code, here = self.code, frame.f_locals
        names = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
        given = {n: here[n] for n in names[self.of is not None :]}
        end = code.co_argcount + code.co_kwonlyargcount
        if code.co_flags & inspect.CO_VARARGS:
            given |= _numbered(code.co_varnames[end], here[code.co_varnames[end]])
            end += 1
        if code.co_flags & inspect.CO_VARKEYWORDS:
            given |= here[code.co_varnames[end]]
        return given

    def bound(self, args: Sequence[Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """What a call gives to a module, whose `forward` can be in a wrapper that takes everything."""
        assert self.module is not None
        try:
            call = inspect.signature(self.module.forward).bind(*args, **kwargs)
        except TypeError:
            return _numbered("args", args) | dict(kwargs)
        call.apply_defaults()
        given: dict[str, Any] = {}
        for name, value in call.arguments.items():
            kind = call.signature.parameters[name].kind
            given |= _numbered(name, value) if kind is kind.VAR_POSITIONAL else value if kind is kind.VAR_KEYWORD else {name: value}
        return given


def _numbered(name: str, values: Iterable[Any]) -> dict[str, Any]:
    return {f"{name}.{k}": v for k, v in enumerate(values)}


def _name_of(module: torch.nn.Module) -> str | None:
    """The name of a module that stands in a file as a function does."""
    file = sys.modules.get(type(module).__module__)
    return next((name for name, value in vars(file).items() if value is module), None) if file else None


def _content(cell: Any) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # it has none yet
        return None


class Ops:
    """Watches the calls while a `Recorder` is open. `value` is how it writes a value, and `place` where a frame is in the source."""

    def __init__(self, ops: Mapping[str, Stated]) -> None:
        self._functions = [_Function(op, given) for op, given in ops.items()]
        for k, f in enumerate(self._functions):
            if other := next((g for g in self._functions[:k] if g.code is f.code and g.module is f.module and g.of is f.of), None):
                raise ValueError(f"`ops`: `{other.op}` and `{f.op}` are both `{f.name}`")
        self._hooks: list[Any] = []
        self._tool: int | None = None
        self._codes = {f.code for f in self._functions if f.module is None}
        self._count = 0
        self._inside: list[object] = []
        """The call that is going on, and those of the same functions within it: frames, or modules."""

    def begin(self, write: Callable[[str], None], value: Callable[[Any], str], place: Callable[[FrameType | None], str]) -> None:
        self._write, self._value, self._place, self._thread = write, value, place, threading.get_ident()
        # first, because nobody calls `end` after an error here
        if self._codes:
            self._tool = next((k for k in range(6) if _WATCH.get_tool(k) is None), None)
            if self._tool is None:
                raise RuntimeError("`ops`: other tools, such as a debugger and a profiler, have taken all places of `sys.monitoring`")
        for f in self._functions:
            write(" ".join(["op", f.op, f.name, f.place, *f.axes]))
            if f.module is not None:
                self._watch_module(f, f.module)
        if self._tool is None:
            return
        _WATCH.use_tool_id(self._tool, _TOOL)
        events = _WATCH.events
        _WATCH.register_callback(self._tool, events.PY_START, self._started)
        _WATCH.register_callback(self._tool, events.PY_RETURN, self._returned)
        _WATCH.register_callback(self._tool, events.PY_UNWIND, self._raised)
        for code in self._codes:
            _WATCH.set_local_events(self._tool, code, events.PY_START | events.PY_RETURN)
        # this one is only there for all code
        _WATCH.set_events(self._tool, events.PY_UNWIND)

    def end(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        if self._tool is not None:
            # `free_tool_id` leaves these on. Before Python 3.14 the next call of the function would still be written, to a closed file
            for code in self._codes:
                _WATCH.set_local_events(self._tool, code, _WATCH.events.NO_EVENTS)
            _WATCH.set_events(self._tool, _WATCH.events.NO_EVENTS)
            for event in (_WATCH.events.PY_START, _WATCH.events.PY_RETURN, _WATCH.events.PY_UNWIND):
                _WATCH.register_callback(self._tool, event, None)
            _WATCH.free_tool_id(self._tool)
            self._tool = None
        self._inside.clear()

    def _call(self, f: _Function, key: object, given: Callable[[], Mapping[str, Any]], caller: FrameType | None) -> None:
        if not self._inside:
            # `None` is no value, and an argument that is left out is one too
            text = ", ".join(f"{name}={self._value(v)}" for name, v in given().items() if v is not None)
            self._write(f"call {self._count} op::{f.op}({text}) @ {self._place(caller)}")
        self._inside.append(key)

    def _done(self, key: object, out: str) -> None:
        if not any(k is key for k in self._inside):
            return
        # those within it that did not end by themselves
        while self._inside.pop() is not key:
            pass
        if not self._inside:
            self._write(f"called {self._count} {out}")
            self._count += 1

    def _results(self, out: Any) -> str:
        return f"-> [{', '.join(self._value(part) for _, part in parts(out))}]"

    # a function

    def _started(self, code: CodeType, _: int) -> None:
        if threading.get_ident() == self._thread:
            frame = sys._getframe(1)
            f = next((f for f in self._functions if f.module is None and f.code is code and f.is_in(frame)), None)
            if f is not None:
                self._call(f, frame, lambda: f.arguments(frame), frame.f_back)

    def _returned(self, _code: CodeType, _: int, out: Any) -> None:
        if self._inside and threading.get_ident() == self._thread:
            self._done(sys._getframe(1), self._results(out) if len(self._inside) == 1 else "")

    def _raised(self, _code: CodeType, _: int, _error: BaseException) -> None:
        if self._inside and threading.get_ident() == self._thread:
            self._done(sys._getframe(1), "raised")

    # a module

    def _watch_module(self, f: _Function, module: torch.nn.Module) -> None:
        def before(_: Any, args: Any, kwargs: dict[str, Any]) -> None:
            self._call(f, module, lambda: f.bound(args, kwargs), None)

        def after(_module: Any, _args: Any, _kwargs: Any, out: Any) -> None:
            # it is also called if `forward` raised, and then there is nothing
            self._done(module, "raised" if out is None else self._results(out) if len(self._inside) == 1 else "")

        self._hooks.append(module.register_forward_pre_hook(before, with_kwargs=True))
        self._hooks.append(module.register_forward_hook(after, with_kwargs=True, always_call=True, prepend=True))
