"""Imported first by the modules for writing, dividing and compiling models, which need Python 3.14: they and
the models themselves have annotations with names that come later, and an older Python computes annotations at once."""

import sys

from ._words import needs_new_python

if sys.version_info < (3, 14):
    raise ImportError(needs_new_python())
