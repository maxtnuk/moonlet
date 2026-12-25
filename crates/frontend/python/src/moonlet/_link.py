"""How fast a link is. `moonlet.cost` shows this to users."""

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["Link"]


@dataclass(frozen=True)
class Link:
    """What `Topology` and `Hardware` need to know about one kind of link."""

    bw: float
    """GB/s in each direction, as `Topology.group` takes it."""
    latency: float
    """Seconds, for `Hardware.latency`."""

    @staticmethod
    def measure(ranks: Sequence[int] | None = None) -> Link:
        """Measures the link between these ranks with PyTorch, or between all, in a few seconds. For a program that `torchrun` starts.

        Every rank has to call it, with the same `ranks`, and all get the same answer. For each level of a topology, give one device of each
        part that it joins: `[0, 1]` for two chips of a node, and `[0, 2]` for two nodes with two chips each. The others wait, so the link is
        not shared.

        It uses the process group of the program, NCCL or Gloo. If there is none, it makes one, which stays until the
        program ends."""
        # here and not above, because nothing else in moonlet.cost needs PyTorch
        from ._link_torch import measured  # noqa: PLC0415

        return Link(*measured(ranks))
