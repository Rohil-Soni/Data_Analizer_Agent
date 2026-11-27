"""Large-data benchmark (§4.1 targets). Skipped by default; run with:  pytest -m slow

Targets for 5M rows (~400 MB CSV) on a 16 GB laptop: load ≤ 60 s, profile ≤ 30 s,
an aggregate ≤ 3 s, peak memory ≤ 4 GB.
"""

import threading
import time

import pytest

pytestmark = pytest.mark.slow

ROWS = 5_000_000


class PeakRSS:
    """Polls this process's resident memory in a background thread."""

    def __init__(self, interval: float = 0.05):
        import psutil

        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


@pytest.fixture(scope="module")
def big_csv(tmp_path_factory):
    from make_big_data import build

    import pyarrow as pa
    import pyarrow.csv as pacsv

    path = tmp_path_factory.mktemp("big") / "big_sales.csv"
    pacsv.write_csv(pa.Table.from_pandas(build(ROWS), preserve_index=False), path)
    return path


def test_five_million_rows_within_targets(big_csv, tmp_path):
    from analyser.datastore import DataStore
    from analyser.ingestion import load_path
    from analyser.profiling import profile_dataframe
    from analyser.tools import run_tool

    with PeakRSS() as mem:
        t0 = time.perf_counter()
        res = load_path(big_csv, cache_dir=tmp_path / "cache")
        load_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        profile = profile_dataframe(res.df, "big")
        profile_s = time.perf_counter() - t0

        store = DataStore(res.df)
        t0 = time.perf_counter()
        r = run_tool(
            "aggregate",
            {"metrics": [{"column": "revenue", "function": "sum"}], "group_by": ["product_category", "region"]},
            store,
        )
        agg_s = time.perf_counter() - t0

    assert len(res.df) == ROWS and profile.n_rows == ROWS
    assert r.ok and len(r.table) == 20
    assert str(res.df["region"].dtype) == "category"
    print(f"load {load_s:.1f}s  profile {profile_s:.1f}s  aggregate {agg_s:.2f}s  peak {mem.peak / 2**30:.2f} GB")
    assert load_s <= 60
    assert profile_s <= 30
    assert agg_s <= 3
    assert mem.peak <= 4 * 2**30

    t0 = time.perf_counter()
    again = load_path(big_csv, cache_dir=tmp_path / "cache")
    assert again.cache_path and len(again.df) == ROWS
    assert time.perf_counter() - t0 < load_s
