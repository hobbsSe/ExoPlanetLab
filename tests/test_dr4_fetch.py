"""Download and reading of Gaia DR4 Archive epoch astrometry (gaia_dr4_epoch).

The offline tests fake the Archive reply. The network test fetches one real
source; it runs only with EXOPLANETLAB_NETWORK_TESTS=1.
"""

import io
import os
import zipfile

import numpy as np
import pytest
from astropy.io.votable.tree import Param, VOTableFile
from astropy.table import Table

import gaia_dr4_epoch as g

SID = 4318465066420528000


def _archive_votable(path, source_id=SID, drop=()):
    """Write a small VOTable in the DR4 Archive layout: per-source PARAMs."""
    n = 5
    cols = {c: np.arange(n, dtype=float) for c in g.REQUIRED_COLUMNS
            if c not in g._PER_SOURCE_PARAMS and c not in drop}
    cols['transit_id'] = np.arange(n, dtype=np.int64)
    vot = VOTableFile.from_table(Table(cols))
    tab = vot.get_first_table()
    for name, dtype, value in (('source_id', 'long', source_id),
                               ('solution_id', 'long', 123),
                               ('ra0', 'double', 294.8),
                               ('dec0', 'double', 14.9)):
        tab.params.append(Param(vot, name=name, datatype=dtype, value=value))
    vot.to_xml(str(path))


def _zip_reply(tmp_path, **kw):
    xml = tmp_path / 'reply.xml'
    _archive_votable(xml, **kw)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.write(xml, f'EPOCH_ASTROMETRY_Gaia_DR4_{kw.get("source_id", SID)}.xml')
    return buf.getvalue()


def test_reader_turns_params_into_columns(tmp_path):
    p = tmp_path / 'a.xml'
    _archive_votable(p)
    df = g.read_epoch_votable(str(p))
    assert len(df) == 5
    assert (df['source_id'] == SID).all()
    assert np.allclose(df['ra0'], 294.8) and np.allclose(df['dec0'], 14.9)


def test_missing_column_is_named(tmp_path):
    p = tmp_path / 'a.xml'
    _archive_votable(p, drop=('centroid_pos_al',))
    with pytest.raises(ValueError, match='centroid_pos_al'):
        g.read_epoch_votable(str(p))


def test_fetch_downloads_once_then_uses_the_cache(tmp_path, monkeypatch):
    calls = []
    reply = _zip_reply(tmp_path)

    def fake(params, timeout):
        calls.append(params)
        return reply

    monkeypatch.setattr(g, '_download', fake)
    cache = tmp_path / 'cache'
    p1 = g.fetch_epoch_astrometry(SID, cache_dir=str(cache))
    p2 = g.fetch_epoch_astrometry(SID, cache_dir=str(cache))
    assert p1 == p2 == g.cached_epoch_file(SID, str(cache))
    assert len(calls) == 1
    assert calls[0]['RELEASE'] == 'Gaia DR4'
    assert calls[0]['RETRIEVAL_TYPE'] == 'EPOCH_ASTROMETRY'
    assert calls[0]['DATA_STRUCTURE'] == 'DATAMODEL_STANDARD'
    assert (g.read_epoch_votable(p1)['source_id'] == SID).all()


def test_fetch_failure_says_how_to_get_the_file(tmp_path, monkeypatch):
    calls = []

    def broken(params, timeout):
        calls.append(1)
        raise OSError('connection refused')

    monkeypatch.setattr(g, '_download', broken)
    monkeypatch.setattr(g, '_RETRY_WAITS', (0, 0))
    with pytest.raises(RuntimeError, match='EXOPLANETLAB_DR4_FILE'):
        g.fetch_epoch_astrometry(SID, cache_dir=str(tmp_path))
    assert len(calls) == 3
    assert not os.path.exists(g.cached_epoch_file(SID, str(tmp_path)))


def test_fetch_retries_after_a_refusal(tmp_path, monkeypatch):
    reply = _zip_reply(tmp_path)
    calls = []

    def flaky(params, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise OSError('HTTP Error 429')
        return reply

    monkeypatch.setattr(g, '_download', flaky)
    monkeypatch.setattr(g, '_RETRY_WAITS', (0, 0))
    p = g.fetch_epoch_astrometry(SID, cache_dir=str(tmp_path / 'cache'))
    assert len(calls) == 2 and os.path.isfile(p)


def test_reply_for_another_source_is_refused(tmp_path, monkeypatch):
    reply = _zip_reply(tmp_path, source_id=1457486023639239296)
    monkeypatch.setattr(g, '_download', lambda params, timeout: reply)
    with pytest.raises(RuntimeError, match='no epoch astrometry'):
        g.fetch_epoch_astrometry(SID, cache_dir=str(tmp_path))


def test_bad_reply_leaves_no_cache_file(tmp_path, monkeypatch):
    reply = _zip_reply(tmp_path, drop=('scan_pos_angle',))
    monkeypatch.setattr(g, '_download', lambda params, timeout: reply)
    with pytest.raises(ValueError, match='scan_pos_angle'):
        g.fetch_epoch_astrometry(SID, cache_dir=str(tmp_path))
    assert os.listdir(tmp_path) == ['reply.xml']


@pytest.mark.skipif(os.environ.get('EXOPLANETLAB_NETWORK_TESTS') != '1',
                    reason='network test: set EXOPLANETLAB_NETWORK_TESTS=1')
def test_real_fetch_gaia_bh3(tmp_path):
    p = g.fetch_epoch_astrometry(SID, cache_dir=str(tmp_path))
    df = g.read_epoch_votable(p)
    assert (df['source_id'] == SID).all()
    assert len(df) == 77     # transits of Gaia BH3 in DR4


# ── Many sources ────────────────────────────────────────────────────────────

def _zip_many(tmp_path, sids, drop_for=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        for sid in sids:
            xml = tmp_path / f'r{sid}.xml'
            _archive_votable(xml, source_id=sid,
                             drop=('gates',) if sid in drop_for else ())
            zf.write(xml, f'EPOCH_ASTROMETRY_Gaia_DR4_{sid}.xml')
    return buf.getvalue()


def test_many_in_chunks_skips_the_cache_and_reports_failures(tmp_path, monkeypatch):
    ids = [11, 12, 13, 14, 15]
    cache = str(tmp_path / 'cache')
    os.makedirs(cache)
    _archive_votable(g.cached_epoch_file(11, cache), source_id=11)   # already cached
    requests = []

    def fake(params, timeout):
        asked = [int(x) for x in params['ID'].split(',')]
        requests.append(asked)
        # 13 is missing from the reply, 15 comes without a needed column
        return _zip_many(tmp_path, [s for s in asked if s != 13], drop_for=(15,))

    monkeypatch.setattr(g, '_download', fake)
    paths, failed = g.fetch_epoch_astrometry_many(ids, cache_dir=cache, chunk=2,
                                                  verbose=False)
    assert requests == [[12, 13], [14, 15]]
    assert sorted(paths) == [11, 12, 14]
    assert sorted(failed) == [13, 15]
    assert isinstance(failed[13], RuntimeError)
    assert isinstance(failed[15], ValueError) and 'gates' in str(failed[15])
    assert not os.path.exists(g.cached_epoch_file(15, cache))
    # a second call downloads nothing that is already cached
    requests.clear()
    g.fetch_epoch_astrometry_many(ids, cache_dir=cache, chunk=2, verbose=False)
    assert requests == [[13, 15]]


def test_many_a_failed_request_does_not_stop_the_others(tmp_path, monkeypatch):
    def fake(params, timeout):
        asked = [int(x) for x in params['ID'].split(',')]
        if 21 in asked:
            raise OSError('HTTP Error 500')
        return _zip_many(tmp_path, asked)

    monkeypatch.setattr(g, '_download', fake)
    monkeypatch.setattr(g, '_RETRY_WAITS', (0, 0))
    paths, failed = g.fetch_epoch_astrometry_many([21, 22, 23], cache_dir=str(tmp_path / 'c'),
                                                  chunk=1, verbose=False)
    assert sorted(paths) == [22, 23] and sorted(failed) == [21]
