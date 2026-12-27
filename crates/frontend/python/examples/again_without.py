"""The model of again.py, without the entry that divides a value again."""

from again import chips, model

from moonlet.placement import Placement

if __name__ == "__main__":
    plan = Placement(model, chips, {"chip": "tok"}).compile()
    plan.show("without.html")
    print(*plan.gathers)
