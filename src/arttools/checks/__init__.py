"""Checks of the documentation and of the simulator on a real NPU: ``art-tools check``.

A check is a module of ``arttools.checks.core`` or ``arttools.checks.tile``; its parts are the functions marked ``@part``, in the order of the file. A part gets
a ``Report`` and tells it what the NPU did and what was expected, from the simulator, from the data of the documentation or from a number in the
code. ``report.py`` has the parts' tools, ``runner.py`` runs them."""
