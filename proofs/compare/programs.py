"""Small random programs, as system files and as the numbers that check.lean reads."""

import copy
import re
from dataclasses import dataclass
from pathlib import Path

AXES = "abcdefg"
KEEP, SUM, WHOLE = range(3)
RULES = {"keep": KEEP, "sum": SUM, "whole": WHOLE}
# the instructions with a proof that they obey their rules, with the numbers that check.lean gives them
PROVED = {"add": 1, "mul": 2, "matmul": 3, "silu": 4, "softmax": 5, "topk": 6, "amax": 6}


@dataclass
class Def:
    """An `op` line. `*` is an attribute like the others here."""

    text: str
    name: str
    operands: list  # the attributes of each
    results: list  # the attributes and the element type of each
    rules: dict
    new: dict  # {"over": "k"} for k ≤ over
    linear: list  # the numbers of the operands
    many: set  # attributes with ...
    numbers: list


def read_def(text):
    """Reads an `op` line. The standard ones are those of moonlet itself, so that a rule changed there is compared without a change here."""
    left, right = text.split(" → ")
    keys = lambda braces: [k.removesuffix("...") for k in braces.split(", ")]
    operands = re.findall(r"(\w+)\{(.*?)\}", left)
    place = {name: i for i, (name, _) in enumerate(operands)}
    rules = {k: WHOLE for _, o in operands for k in keys(o)} | {"*": KEEP}
    rules |= {k: RULES[r] for r, k in re.findall(r"(keep|sum|whole) (\w+|\*)", right)}
    linear = [[place[n] for n in g.strip("()").split(", ")] for g in re.findall(r"linear (\w+|\(.*?\))", right)]
    results = [(keys(r), elem) for r, elem in re.findall(r"\{(.*?)\}(?: (i32))?", right)]
    new = {over: k for k, over in re.findall(r"(\w+) ≤ (\w+)", right)}
    return Def(
        text,
        text.split()[1],
        [keys(o) for _, o in operands],
        results,
        rules,
        new,
        linear,
        set(re.findall(r"(\w+)\.\.\.", left)),
        re.findall(r"(\w+)=(\w+)", left),
    )


STANDARD = [
    read_def(t) for t in (Path(__file__).parents[2] / "crates/moonlet/src/ops/standard.ops").read_text().splitlines() if t.startswith("op ")
]


def random_def(r):
    """An instruction that a file defines (SPEC-PROVISIONAL 3). No operand is in two linear clauses, which Lean does not cover."""
    n = r.randint(1, 3)
    has = {k: r.sample(range(n), r.randint(1, n)) for k in "pq"[: r.randint(0, 2)]}
    operands = [["*"] * (r.random() < 0.85) + [k for k in has if i in has[k]] for i in range(n)]
    operands = [o or ["*"] for o in operands]
    rules = {k: r.choice(["keep", "sum", "whole", "whole"]) for k in has}
    if any("*" in o for o in operands):
        rules["*"] = r.choice(["keep"] * 5 + ["sum", "whole"])
    new = {k: k + "n" for k in has if rules[k] == "whole" and r.random() < 0.4}
    many = {k for k in has if k not in new and r.random() < 0.3}
    results = []
    for i in range(r.randint(1, 2)):
        stay = [k for k in rules if k not in new and (rules[k] == "keep" or rules[k] == "whole" and r.random() < 0.6)]
        results.append(sorted(stay) + [k for k in new.values() if i == 0 or r.random() < 0.8])
    order = r.sample(range(n), n)
    linear = [order[:1], order[1:]] if r.random() < 0.5 else [order]
    braces = lambda keys: "{" + ", ".join(k + "..." * (k in many) for k in keys) + "}"
    clauses = [f"{rule} {k}" for k, rule in rules.items()] + [f"{k} ≤ {over}" for over, k in new.items()]
    clauses += [
        "linear " + ("xyz"[g[0]] if len(g) == 1 else "(" + ", ".join("xyz"[i] for i in g) + ")") for g in linear if g and r.random() < 0.7
    ]
    text = "op foo " + ", ".join("xyz"[i] + braces(o) for i, o in enumerate(operands)) + " → " + ", ".join(map(braces, results))
    return read_def(text + " " + ", ".join(clauses))


@dataclass
class Line:
    op: str  # load, all_reduce, all_gather, or the name of its definition
    args: list  # value, and the axes in the brackets, each with its split
    outs: list  # value, axes, digits marked +
    define: Def | None = None
    names: dict | None = None  # the axes of each attribute
    group: str = ""
    axis: str = ""
    order: tuple = ()


class Program:
    """The right program is made first, and `change` puts one mistake into it."""

    def __init__(self, r):
        self.r = r
        digits = r.choice(
            [{"chip": [("chip", n)]} for n in (2, 3, 4)]
            + [{"chip": [("chip.a", a), ("chip.b", b)]} for a, b in ((2, 3), (3, 2), (2, 2))]
        )
        self.levels = {"node": [("node", 2)]} | digits if r.random() < 0.5 else digits
        self.count = {d: n for ds in self.levels.values() for d, n in ds}
        self.level = {d: l for l, ds in self.levels.items() for d, _ in ds}
        self.size = {a: r.choice([2, 3, 4, 6, 6, 8, 12, 12]) for a in AXES}
        self.lines, self.made = [], 0
        self.load(self.splits(r.sample(AXES, r.randint(1, 3)), []))
        for _ in range(r.randint(1, 5)):
            self.step()

    def prod(self, digits):
        n = 1
        for d in digits:
            n *= self.count[d]
        return n

    def types(self, lines):
        return {v: (axes, plus) for l in lines for v, axes, plus in l.outs}

    def of(self, digits, level):
        """Communication works on a level, and types name its digits."""
        return [d for d in digits if self.level[d] == level]

    def partial(self, types):
        """The partial sums, each with a chance of one half. Callers prefer them: they are rare, and O3 is about nothing else."""
        return [v for v, (_, plus) in types.items() if plus and self.r.random() < 0.5]

    def foo(self):
        """The instruction that this file defines: one for each file, because all have the same name."""
        return next((l.define for l in self.lines if l.op == "foo"), None) or random_def(self.r)

    # ---- right programs

    def splits(self, axes, busy):
        """Splits that keep N1 and L2. `busy` are the digits that the value or the other operands have already."""
        free = self.r.sample(list(self.count), len(self.count))
        out = []
        for a in axes:
            ds = []
            while (free := [d for d in free if d not in busy]) and self.r.random() < 0.5 and self.size[a] % self.prod([*ds, free[0]]) == 0:
                ds.append(free.pop(0))
            out.append((a, ds))
        return out

    def emit(self, line):
        """Writes the right results, so that only `change` makes mistakes in them."""
        for axes, plus in self.infer(line, self.types(self.lines)):
            self.made += 1
            line.outs.append((f"v{self.made}", axes, plus))
        self.lines.append(line)
        return line.outs[0][0]

    def load(self, axes):
        self.made += 1
        self.lines.append(Line("load", [], [(f"v{self.made}", axes, [])]))
        return f"v{self.made}"

    def right_order(self, split, level):
        """AG5 by numbering the devices, and not by the formula of Lean or Rust."""
        gathered, order = self.of(split, level), []
        for k in range(self.prod(gathered)):
            at, n = {}, 0
            for d in reversed(gathered):
                k, at[d] = divmod(k, self.count[d])
            for d, count in self.levels[level]:
                n = n * count + at[d] if d in at else n
            order.append(n)
        return tuple(order)

    def step(self):
        r, types = self.r, self.types(self.lines)
        x = r.choice(self.partial(types) or list(types)[-3:])
        axes, plus = types[x]
        if plus and r.random() < 0.3:
            return self.emit(Line("all_reduce", [(x, None)], [], group=self.level[r.choice(plus)]))
        last = [
            (a, self.level[ds[-1]])
            for a, ds in axes
            if ds and ds[-len(self.of(ds, self.level[ds[-1]])) :] == self.of(ds, self.level[ds[-1]])
        ]
        if last and r.random() < 0.3:
            a, level = r.choice(last)
            return self.emit(Line("all_gather", [(x, None)], [], group=level, axis=a, order=self.right_order(dict(axes)[a], level)))
        # most instructions of the list are alike, so those that make and read partial sums come more often
        often = [d for d in STANDARD if d.linear] + [d for d in STANDARD if d.new or d.many] * 3
        define = self.foo() if r.random() < 0.25 else r.choice(often if plus or r.random() < 0.6 else STANDARD)
        return self.compute(define, x, axes, plus)

    def compute(self, d, x, axes, plus, careless=False):
        """A line that reads `x` as some operand, with loads that fit for the others. Nothing, if `x` cannot be read.

        If it is careless, only the rules about partial sums can be broken: O3, and N1 for what is cut.
        """
        r, at = self.r, self.r.randrange(len(d.operands))
        together = next((g for g in d.linear if at in g), [])
        if plus and not together and not careless:
            return None
        partial = [] if careless else plus
        busy = [*partial, *(s for _, ds in axes for s in ds)]
        if r.random() < (0.7 if careless else 0.3):
            cut = dict(self.splits([a for a, ds in axes if not ds], busy))
            axes = [(a, ds or cut[a]) for a, ds in axes]
            busy = [*partial, *(s for _, ds in axes for s in ds)]
        split, rest, names = dict(axes), [a for a, _ in axes], {}
        other = r.sample([a for a in AXES if a not in split], len(AXES) - len(split))
        for k in dict.fromkeys(k for o in d.operands for k in o if k != "*"):
            pool = [a for a in rest if not (d.rules[k] == WHOLE and split[a])] if k in d.operands[at] else other
            if d.rules[k] == SUM and r.random() < 0.8:
                pool = [a for a in pool if split.get(a)] or pool  # this makes a partial sum
            if not pool:
                return None
            names[k] = r.sample(pool, min(len(pool), r.randint(1, 2) if k in d.many else 1))
            if k not in d.operands[at]:
                split |= {a: [] for a in names[k]} if d.rules[k] == WHOLE else dict(self.splits(names[k], busy))
                busy += [s for a in names[k] for s in split[a]]
            rest = [a for a in rest if a not in names[k]]
            other = [a for a in other if a not in names[k]]
        if rest and ("*" not in d.operands[at] or d.rules["*"] == WHOLE and any(split[a] for a in rest)):
            return None
        for over, k in d.new.items():
            fits = [a for a in other if self.size[a] <= self.size[names[over][0]]]
            if not fits:
                return None
            names[k] = [fits[0]]
            other.remove(fits[0])
        args = []
        for i, keys in enumerate(d.operands):
            if i == at or plus and i in together and not (careless and r.random() < 0.5):
                if keys != d.operands[at]:
                    return None
                args.append((x, axes))
                continue
            mine = [a for k in keys if k != "*" for a in names[k]]
            if "*" in keys:
                more = r.sample(other, min(len(other), r.choice([0, 0, 1, 2])))
                split |= {a: [] for a in more} if d.rules["*"] == WHOLE else dict(self.splits(more, busy))
                busy += [s for a in more for s in split[a]]
                other = [a for a in other if a not in more]
                mine += [a for a in rest if r.random() < 0.7] + more
            r.shuffle(mine)
            # some are loaded whole, and cut where they are read
            args.append((self.load([(a, split[a] if r.random() < 0.7 else []) for a in mine]), [(a, split[a]) for a in mine]))
        return self.emit(Line(d.name, args, [], d, names))

    def infer(self, line, types):
        """The results of a line whose operands are right. Of others, something near enough to be an interesting mistake."""
        read = [(types[v][0] if axes is None else axes, types[v][1]) for v, axes in line.args]
        plus = list(dict.fromkeys(d for _, p in read for d in p))
        if line.op == "all_reduce":
            return [(read[0][0], [d for d in plus if self.level[d] != line.group])]
        if line.op == "all_gather":
            return [([(a, [d for d in ds if a != line.axis or self.level[d] != line.group]) for a, ds in read[0][0]], plus)]
        axes = {}
        for x, _ in read:
            axes = dict(x) | axes if not axes else axes | {a: ds for a, ds in x if a not in axes}
        key = {a: k for k in line.define.rules if k != "*" for a in line.names[k]}
        plus += [d for a, ds in axes.items() if line.define.rules[key.get(a, "*")] == SUM for d in ds if d not in plus]
        results = []
        for has, _ in line.define.results:
            out = []
            for a, ds in axes.items():
                k = key.get(a, "*")
                if k in has:
                    out.append((a, ds))
                elif line.define.new.get(k) in has:
                    out.append((line.names[line.define.new[k]][0], []))
            results.append((out, plus))
        return results

    # ---- one mistake

    def change(self):
        r, lines = self.r, self.lines
        inner = [
            (v, ax, a, d)
            for v, (ax, _) in self.types(lines).items()
            for a, ds in ax
            for d in ds[:-1]
            if self.level[d] != self.level[ds[-1]]
        ]
        if inner and r.random() < 0.25:  # AG3: right but for the place of the digit
            v, ax, a, d = r.choice(inner)
            self.emit(Line("all_gather", [(v, None)], [], group=self.level[d], axis=a, order=self.right_order(dict(ax)[a], self.level[d])))
            return
        sums = self.partial(self.types(lines))
        if sums and r.random() < 0.6:
            x = r.choice(sums)
            # if the axis with the digit stays, N1 for the result refuses the line anyway
            summing = [d for d in STANDARD if SUM in d.rules.values()]
            define = r.choice([self.foo(), self.foo(), r.choice(summing), r.choice(STANDARD)])
            if self.compute(define, x, *self.types(lines)[x], careless=True):
                return
        at = r.choice([i for i, l in enumerate(lines) if l.op != "load"] * 4 + list(range(len(lines))))
        line = lines[at] = copy.deepcopy(lines[at])
        before = self.types(lines[:at])
        if not line.args or r.random() < 0.35:
            k = r.randrange(len(line.outs))
            v, axes, plus = line.outs[k]
            what = r.choice(["plus", "split", "axes"])
            if what == "plus":
                plus = r.sample(plus, len(plus) - 1) if plus and r.random() < 0.5 else [*plus, r.choice(list(self.count))]
            line.outs[k] = (v, self.other_axes(axes, what), plus)
        else:
            self.change_reading(line, before)
            if r.random() < 0.6:
                line.outs = [(v, *t) for (v, *_), t in zip(line.outs, self.infer(line, before))]
        # later lines would only repeat that the value is wrong
        if r.random() < 0.7:
            del lines[at + 1 :]

    def change_reading(self, line, before):
        """The operands and attributes. The results stay as they were, unless `change` makes them fit."""
        r = self.r
        k = r.randrange(len(line.args))
        v, axes = line.args[k]
        what = r.choice(
            ["value", "group", "group", "axis", "order", "order", "order"]
            if axes is None
            else ["value", "split", "split", "axes", "op"] + ["name"] * 3 * bool(line.names)
        )
        if what == "value":
            v = r.choice(self.partial(before) or list(before))
            line.args[k] = (v, axes and (axes if r.random() < 0.3 else before[v][0]))
        elif what == "group":
            line.group = r.choice(list(self.levels))
        elif what == "axis":
            line.axis = r.choice(AXES)
        elif what == "order" and line.order:
            order = r.sample(line.order, len(line.order))
            line.order = tuple(r.choice([order, order, order[1:] or [0], [*line.order, len(order)], [*order[1:], 0]]))
        elif what == "op":
            like = [
                d
                for d in STANDARD
                if [*map(len, d.operands)] == [*map(len, line.define.operands)] and not d.new and d.many == line.define.many
            ]
            if like and not line.define.new and line.op != "foo":
                old, line.define = line.define, r.choice(like)
                line.op = line.define.name
                line.names = {
                    n: line.names[o] for o, n in zip([k for k in old.rules if k != "*"], [k for k in line.define.rules if k != "*"])
                }
        elif what == "name":
            key = r.choice(list(line.names))
            axis = r.choice([*AXES, *line.names[key]])
            line.names[key] = r.choice([[*line.names[key], axis], [axis]]) if key in line.define.many else [axis]
        elif what in ("split", "axes"):
            line.args[k] = (v, self.other_axes(axes, what))

    def other_axes(self, axes, what):
        """For results and brackets alike."""
        r, axes = self.r, list(axes)
        if what == "split" and axes:
            k = r.randrange(len(axes))
            a, ds = axes[k]
            d = r.choice(list(self.count))
            axes[k] = (a, r.choice([[d], [*ds, d], ds[::-1], ds[1:], ds[:-1]]))
        elif what == "axes":
            r.shuffle(axes)
            axes = r.choice([axes, axes, axes[1:], [*axes, (r.choice(AXES), [])], [(r.choice(AXES), ds) for _, ds in axes[:1]] + axes[1:]])
        return axes

    # ---- the two forms

    def text(self):
        """The system file, and the name of each line in it."""
        link = {"chip": "nvswitch", "node": "ib"}
        n = {l: self.prod(d for d, _ in ds) for l, ds in self.levels.items()}
        out = ["topology", "  level chip device", f"  level node = chip × {n['chip']}  nvswitch bw=900"]
        out += [f"  level pod = node × {n['node']}  ib bw=50"] if "node" in n else []
        defined = {l.define.text for l in self.lines if l.op == "foo"}
        out += ["", *defined, *[""] * bool(defined), "program"]
        out += [f"  split {l} = " + " × ".join(f"{d}:{n}" for d, n in ds) for l, ds in self.levels.items() if len(ds) > 1]
        types, elem, made, rows = self.types(self.lines), {}, {}, []
        for i, l in enumerate(self.lines):
            ref = f"{link[l.group] if l.group else 'chip'}:i{i}"
            after = dict.fromkeys(made[v] for v, _ in l.args)
            outs = []
            for k, (v, axes, plus) in enumerate(l.outs):
                elem[v] = (l.define and l.define.results[k][1]) or (elem[l.args[0][0]] if l.args else "f64")
                placed = {d for _, ds in axes for d in ds} | set(plus)
                same = "".join(f" ^{d}" for d in self.count if d not in placed) if placed else " ^"
                marks = "".join(f" +{d}" for d in plus) + same  # a change can put a digit twice into `plus`
                outs.append(f"{v} : {{{self.show(axes, True)}}} {elem[v]}{marks}")
                made[v] = ref
            rows.append(
                (ref, after, f"  {ref}: {self.instruction(l, types)} → {', '.join(outs)}" + f"  after({', '.join(after)})" * bool(after))
            )
        done = set()
        while rows:  # the order of SPEC 1.2: other binaries than the leaf first, then by name
            firsts = {row[0].split(":")[0]: row for row in reversed(rows)}
            row = next(firsts[b] for b in sorted(firsts, key=lambda b: (b == "chip", b)) if done.issuperset(firsts[b][1]))
            rows.remove(row)
            done.add(row[0])
            out.append(row[2])
        return "\n".join([*out, f"  return {self.lines[0].outs[0][0]}", ""]), [made[l.outs[0][0]] for l in self.lines]

    def show(self, axes, sizes=False):
        split = lambda ds: "/" + (ds[0] if len(ds) == 1 else "(" + "·".join(ds) + ")") if ds else ""
        return ", ".join(a + f":{self.size[a]}" * sizes + split(ds) for a, ds in axes)

    def named(self, level, digits):
        """What `group=` says of devices that differ in these digits (L12)."""
        names = [d for d, _ in self.levels[level] if d in digits]
        return "·".join(names) if 0 < len(names) < len(self.levels[level]) else level

    def instruction(self, l, types):
        """The part of a line before the arrow."""
        if l.op == "load":
            return f"load {l.outs[0][0]} ← ext"
        order = lambda ns: "[" + " ".join(map(str, ns)) + "]"
        if l.op == "all_reduce":
            here = self.of(types[l.args[0][0]][1], l.group)
            n = self.prod(here)
            return f"all_reduce {l.args[0][0]} group={self.named(l.group, here)} op=sum order={order(range(n)) if n > 1 else 'any'}"
        if l.op == "all_gather":
            here = self.of(dict(types[l.args[0][0]][0]).get(l.axis, []), l.group)
            return f"all_gather {l.args[0][0]} group={self.named(l.group, here)} axis={l.axis} order={order(l.order)}"
        d = l.define
        old = [k for k in l.names if k not in d.new.values()]
        attrs = [f"{k}={','.join(l.names[k])}" for k in old] + [f"{k}={a}:{self.size[a]}" for k in d.new.values() for a in l.names[k]]
        return " ".join(
            [
                l.op,
                ", ".join(f"{v}[{self.show(axes)}]" for v, axes in l.args),
                *attrs,
                *(f"{k}={2 if kind == 'decimal' else 0}" for k, kind in d.numbers),
            ]
        )

    def numbers(self):
        """What check.lean reads. Names are their places, and every list has its length before it."""
        digit, level = {d: i for i, d in enumerate(self.count)}, {l: i for i, l in enumerate(self.levels)}
        many = lambda xs, one: [len(xs := list(xs))] + [n for x in xs for n in one(x)]
        flat = lambda x: [x]
        value = lambda v: int(v[1:])
        axis = lambda a: [AXES.index(a)]
        digits = lambda ds: many(ds, lambda d: [digit[d]])
        axes = lambda xs: many(xs, lambda x: axis(x[0]) + digits(x[1]))

        def op(l):
            d, keys = l.define, [k for k in l.names if k not in l.define.new.values()]
            made = lambda k: lambda res: [1 if k in res[0] else 2 + axis(l.names[d.new[k]][0])[0] if d.new.get(k) in res[0] else 0]
            attr = lambda k: [d.rules[k]] + many(l.names[k], axis) + many(d.results, made(k))
            operands = many(d.operands, lambda o: ["*" in o] + many([i for i, k in enumerate(keys) if k in o], flat))
            return (
                [PROVED.get(d.name, 0)]
                + operands
                + many(keys, attr)
                + [d.rules["*"]]
                + many(d.results, lambda res: ["*" in res[0]])
                + many(d.linear, lambda g: many(g, flat))
            )

        def line(l):
            out = many(l.outs, lambda o: [value(o[0])] + axes(o[1]) + digits(o[2]))
            if l.op == "load":
                return [*out, 0, value(l.outs[0][0])]
            x = value(l.args[0][0])
            if l.op == "all_reduce":
                return [*out, 1, x, level[l.group]]
            if l.op == "all_gather":
                return [*out, 2, x, level[l.group], *axis(l.axis), *many(l.order, flat)]
            return [*out, 3, *op(l), *many(l.args, lambda a: [value(a[0])] + axes(a[1]))]

        world = (
            many(self.size.values(), flat)
            + many(self.count.values(), flat)
            + many(self.levels.values(), lambda ds: digits(d for d, _ in ds))
        )
        return " ".join(str(int(n)) for n in world + many(self.lines, line))
