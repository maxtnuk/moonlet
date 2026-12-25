"""Whether a run of distributed.py did what plan.py says: python check_run.py logs/right"""

import sys

from plan import placement

from moonlet.placement import compile
from moonlet.view import show

if __name__ == "__main__":
    logs = sys.argv[1]
    plan = compile(placement)
    answer = plan.follow(logs, inputs="inputs")
    print(answer)
    show(logs, "logs.html")
    sys.exit(not answer)  # 0 only if it matches
