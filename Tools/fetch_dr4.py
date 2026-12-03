#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 David Hobbs  <david.hobbs@fysik.lu.se>.

"""Download the Gaia DR4 epoch astrometry of many sources into the cache.

    python3 Tools/fetch_dr4.py 4318465066420528000 1457486023639239296
    python3 Tools/fetch_dr4.py --file ids.txt --chunk 100
    python3 Tools/fetch_dr4.py --file ids.txt --cache /data/dr4

A file of source ids has one id per line (anything after '#' is ignored;
the first number on a line is taken, so a jobs file or a CSV with the id in
the first column works too). Sources already in the cache are skipped, so an
interrupted download can simply be started again. Runs with
source_mode = "gaia_dr4" then find the files without network.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gaia_dr4_epoch as g  # noqa: E402


def read_ids(path):
    ids = []
    with open(path) as fh:
        for line in fh:
            m = re.search(r'\d{6,}', line.split('#')[0])
            if m:
                ids.append(int(m.group(0)))
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('ids', nargs='*', type=int, help='Gaia DR4 source ids')
    ap.add_argument('--file', help='file with one source id per line')
    ap.add_argument('--cache', help='cache folder (default: EXOPLANETLAB_DR4_CACHE, '
                                    'else ~/.cache/exoplanetlab/dr4)')
    ap.add_argument('--chunk', type=int, default=100,
                    help='sources per request (default 100)')
    a = ap.parse_args(argv)
    ids = list(a.ids) + (read_ids(a.file) if a.file else [])
    if not ids:
        ap.error('give source ids or --file')
    cache = a.cache or g.default_cache_dir()
    print(f"Cache: {cache}")
    paths, failed = g.fetch_epoch_astrometry_many(ids, cache_dir=cache, chunk=a.chunk)
    print(f"{len(paths)} of {len(set(ids))} sources in the cache.")
    for sid, exc in failed.items():
        print(f"  NOT FETCHED {sid}: {exc}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
