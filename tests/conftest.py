# -*- coding: utf-8 -*-

# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 David Hobbs  <david.hobbs@fysik.lu.se>.

"""The modules live in the repository root (one level up)."""

import os
import sys

# As in ExoPlanetLab.py: Apple's Accelerate must be single-threaded for the
# forked worker pools (issue #3); set before numpy is imported.
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
