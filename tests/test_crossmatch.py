"""Gaia -> Hipparcos cross-match (hipparcos.gaia_crossmatch), with a faked
archive reply: query routing by release and choice of the HIP number."""

import sys
import types

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

import const
import hipparcos


def _fake_gaia(monkeypatch, table, seen):
    class Job:
        def get_results(self):
            return table

    class Gaia:
        @staticmethod
        def launch_job(q):
            seen.append(q)
            return Job()

    mod = types.ModuleType('astroquery.gaia')
    mod.Gaia = Gaia
    monkeypatch.setitem(sys.modules, 'astroquery.gaia', mod)


def _reply(hips, probable, dist):
    n = len(hips)
    return Table({
        'radial_velocity': np.full(n, 12.5),
        'radial_velocity_error': np.full(n, 0.3),
        'original_ext_source_id': MaskedColumn([h or 0 for h in hips],
                                               mask=[h is None for h in hips]),
        'angular_distance': np.asarray(dist, float),
        'probable_match': np.asarray(probable, bool),
    })


def test_default_release_is_dr4():
    assert const.GAIA_RELEASE == 'gaiadr4'


def test_dr4_goes_through_the_dr3_neighbourhood(monkeypatch):
    seen = []
    _fake_gaia(monkeypatch, _reply([64426], [True], [0.3]), seen)
    assert hipparcos.gaia_crossmatch(1, release='gaiadr4') == (64426, 12.5, 0.3)
    assert 'gaiadr4.gaia_source' in seen[0]
    assert 'gaiadr4.dr3_neighbourhood' in seen[0]
    assert 'gaiadr3.hipparcos2_best_neighbour' in seen[0]


def test_improbable_and_missing_matches_are_skipped(monkeypatch):
    seen = []
    _fake_gaia(monkeypatch, _reply([111, None, 222], [False, True, True], [0.1, 0.2, 0.5]), seen)
    assert hipparcos.gaia_crossmatch(1)[0] == 222


def test_no_match_gives_none(monkeypatch):
    seen = []
    _fake_gaia(monkeypatch, _reply([None], [True], [0.3]), seen)
    assert hipparcos.gaia_crossmatch(1) == (None, 12.5, 0.3)


def test_dr3_keeps_the_query_of_version_1_0(monkeypatch):
    seen = []
    t = _reply([5], [True], [0.0])
    t.remove_columns(['angular_distance', 'probable_match'])
    _fake_gaia(monkeypatch, t, seen)
    assert hipparcos.gaia_crossmatch(1, release='gaiadr3') == (5, 12.5, 0.3)
    assert 'neighbourhood' not in seen[0] and 'gaiadr3.gaia_source' in seen[0]
