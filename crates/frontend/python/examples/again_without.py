"""The model of again.py, without the entry that divides a value again."""

from again import chips, model

from moonlet.placement import Placement, compile

if __name__ == "__main__":
    plan = compile(Placement(model, chips, {"chip": "tok"}))
    plan.show("without.html")
    print(*plan.gathers)
