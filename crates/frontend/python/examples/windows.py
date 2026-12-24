"""What can be done with a window: a filter for each channel, and max pooling."""

from moonlet.model import build
from moonlet.ops import amax, sum, window


# each channel by itself, and no token sees a later one
def filtered[tok, channel, k](x: {tok, channel}, w: {channel, k}) -> {tok, channel}:
    return sum(window(x, tok, to=(tok, k), size=4, before=3) * w, over=k)


# the largest of 3 rows, for every second row
def pooled[row, channel, out, a](x: {row, channel}) -> {out, channel}:
    return amax(window(x, row, to=(out, a), size=3, stride=2, before=1, after=1), over=a)


if __name__ == "__main__":
    print(build(filtered, {"tok": 8, "channel": 2, "k": 4}).text)
    print(build(pooled, {"row": 8, "channel": 2}).text, end="")
