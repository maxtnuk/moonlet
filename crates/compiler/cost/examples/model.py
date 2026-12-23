#!/usr/bin/env python3
"""Example of a cost model without Rust: reads only the JSON of `moonlet-cost --facts`. All times are estimates.

  moonlet-cost --facts a.system.moonlet b.system.moonlet | python3 examples/model.py
"""
import json
import sys

LATENCY = 1e-6  # illustrative value, in seconds


def comm(f):
    """Latency + bytes × sharing ÷ bandwidth. None if it cannot be determined."""
    k = f["group_size"]
    # the share of the value on one direction of a link: one ring; two rings, one each way, on a ring of three or more; direct with full
    each = {"ring": (k - 1) / k / 2 if k > 2 else (k - 1) / k, "full": 1 / k}.get(f["shape"], (k - 1) / k)
    if f["kind"] == "all_reduce" and f["order"] != "any":
        # an order that is promised: the first device receives all values, and sends the sum to all
        values = {"ring": k // 2, "full": 1}.get(f["shape"], k - 1)
        ring = {"all_reduce": values * f["bytes_in"]}
    else:
        ring = {"all_reduce": 2 * each * f["bytes_in"], "all_gather": each * f["bytes_out"], "send": f["bytes_in"]}
    if f["kind"] not in ring or any(link["bw"] is None for link in f["links"]):
        return None
    return LATENCY + max((ring[f["kind"]] * link["sharing"] / (link["bw"] * 1e9) for link in f["links"]), default=0)


for file in json.load(sys.stdin)["files"]:
    times = [(i["at"], comm(i["comm"])) for i in file["instrs"] if "comm" in i]
    print(file["file"])
    for at, t in times:
        print(f"  {at}  " + ("no time" if t is None else f"estimate {t:.6e} s"))
    print(f"  communication total  estimate {sum(t for _, t in times if t is not None):.6e} s ({sum(t is None for _, t in times)} without a time)")
