# Security

Please report a vulnerability in private: on the page of this repository on GitHub, open **Security** and choose **Report a vulnerability**. Do not open an issue for it.

Say what somebody could do, and add the smallest file or program that shows it. Look first at [what a recording contains](.github/ISSUE_TEMPLATE/wrong-answer.yml) before you attach one.

Only the newest version gets fixes. There is no promise yet of how fast.

## What to know

- **A model or a placement in Python is a program.** Running somebody's `plan.py` runs their code. The text files of Moonlet are only read.
- **`plan.start` and `moonlet run` talk over ports of this computer,** without a password. Other computers cannot reach them, but other users of the same one can.
- **`moonlet build` compiles** Rust source that it generates from a plan. Do not build a plan from somebody whom you do not trust.

A wrong answer, such as `matches` for a wrong program, is no vulnerability but an important bug: [open an issue](.github/ISSUE_TEMPLATE/wrong-answer.yml).
