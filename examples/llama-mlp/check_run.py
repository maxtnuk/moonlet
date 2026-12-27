"""Whether a run of distributed.py did what plan.py says: python check_run.py run/right"""

import sys

from plan import placement

from moonlet.view import show

if __name__ == "__main__":
    run = sys.argv[1]
    plan = placement.compile()
    answer = plan.follow(run, inputs="inputs")
    print(answer)
    show(run, "layer.html")
    sys.exit(not answer)  # 0 only if it matches
