"""The plan for the MLP of pytorch_module.py, to compare a PyTorch program with."""

from pytorch_module import placement

from moonlet.placement import compile

if __name__ == "__main__":
    plan = compile(placement)
    plan.save("plan.system.moonlet")
    plan.show("missing.html")
