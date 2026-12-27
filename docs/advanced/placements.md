# More ways to divide

`{"chip": "ffn"}` divides an axis, and the compiler does the rest. These pages are about entries that say more, and about what the rest is. They begin with Python, and show the text of the plan. [All lines of a placement](../placements/lines.md) has every form at a glance.

| You want to | Write | Read |
|---|---|---|
| put each block of layers on another node | `{"node": "layer"}` | [Put layers on different nodes](../placements/pipeline.md) |
| say what becomes of a value in the middle | `{"a -> chip": "h"}`, `{"k ->": "whole"}` | [Divide along another axis from here on](../placements/again.md) |
| keep the pieces of a result, as for a cache | `{"chip": ["kv", "k.kv"]}` | [Keep a result divided](../placements/divided-results.md) |
| divide 32 entries over 3 chips | `{"chip": "ffn"}` | [Divide a size that does not come out even](../placements/uneven.md) |
| compute an axis in pieces, one after the other | `{"chip": "ffn", "time": "tok:8"}` | [Compute in pieces](../placements/in-pieces.md) |
| have a shorter file for many layers | `moonlet compile --loops` | [Write layers as a loop](../placements/loops.md) |
| know why the result communicates, and in which order | `moonlet compile --stop-after divide` | [Rules for the communication](../placements/communication.md) |
| know why a value is gathered in the middle | | [When a step needs the whole axis](../placements/gathering.md) |
| say that links form a ring, or that a core has a small memory | | [Links and memories of a topology](topologies.md) |
| say that only some chips are on the same switch | | [Switches and network cards](switches.md) |
| know what a result is called | | [Names of the results](../placements/lines.md#names-of-the-results) |

Which of two placements is better is on the pages under [Compare and make faster](faster.md).
