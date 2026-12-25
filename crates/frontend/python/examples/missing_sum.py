"""Two runs of a PyTorch program, compared with the plan for the MLP of pytorch_module.py."""

from pytorch_module import placement

from moonlet.placement import compile

if __name__ == "__main__":
    plan = compile(placement)
    plan.show("missing.html")
    llama = "examples/llama-mlp"
    print(plan.follow(f"{llama}/logs/no-reduce", inputs=f"{llama}/inputs"))
    print(plan.follow(f"{llama}/logs/right", inputs=f"{llama}/inputs"))
