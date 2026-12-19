"""Stage 5: Book #6 feed generator — same shapes as the other books,
blank-not-fake, bounded, positional market candles."""
import json

import pytest

from book6 import engine as eng, feeds
from test_book6_engine import make_bars, seat_dict, seeded


@pytest.fixture()
def book(tmp_path):
    e, bars, anchor = seeded(tmp_path)
    e.step_many(bars[bars.index >= anchor])
    return e, tmp_path


def test_all_feeds_build_and_are_json_bounded(book):
    e, tmp_path = book
    out = feeds.build_all(e, trial_ledger_path=None, champ_db=None)
    assert set(out) == {"snapshot", "ledger", "market0", "market1",
                        "vision", "race"}
    for name, payload in out.items():
        blob = json.dumps(payload)
        assert len(blob) < 12_000, (name, len(blob))
        json.loads(blob)  # round-trips, no NaN/Infinity tokens
        assert "NaN" not in blob and "Infinity" not in blob


def test_snapshot_blank_not_fake(book):
    e, _ = book
    s = feeds.build_all(e, trial_ledger_path=None, champ_db=None)["snapshot"]
    assert s["equity"] == 100_000.0 and s["position"] is None
    assert s["mode"] == "shadow" and s["variant"] == "A+meta"
    assert s["g1"]["verdict"] == "FAILED"
    assert s["q"] is None                    # no model -> blank
    assert s["trade_stats"]["n_trades"] == 0
    assert s["trade_stats"]["win_rate"] is None   # unearned stat = null
    assert s["desk"]["book"] == 6
    assert s["trial_ledger"] == {"count": None, "max": 150}


def test_market_positional_candles(book):
    e, _ = book
    m = feeds.build_all(e, trial_ledger_path=None, champ_db=None)
    for part in ("market0", "market1"):
        assert m[part]["step"] == 3600
        assert isinstance(m[part]["start"], int)
        for c in m[part]["candles"]:
            assert len(c) == 5               # [o,h,l,c,v] positional
    assert m["market1"]["entry_price"] is None
    assert m["market1"]["stop_price"] is None


def test_vision_rows_and_race(book):
    e, _ = book
    out = feeds.build_all(e, trial_ledger_path=None, champ_db=None)
    v = out["vision"]
    assert v["p_up"] is None and v["q"] is None
    assert len(v["f"]) == 27                 # 25 core + 2 gated
    assert all(len(r) == 4 for r in v["f"])  # [key,label,value,raw]
    r = out["race"]
    assert r["b6"]["eq"] == 100_000.0
    assert r["placebo"]["label"]             # simulated, labeled as such
    assert "simulated" in r["placebo"]["label"]
    assert r["champ"]["eq"] is None          # no champ db -> blank
    assert r["bh"]["label"]


def test_write_feeds_to_dir(book, tmp_path):
    e, _ = book
    paths = feeds.write_feeds(e, tmp_path / "feeds" / "book6",
                              trial_ledger_path=None, champ_db=None)
    assert {p.name for p in paths} == {
        "snapshot.json", "ledger.json", "market0.json", "market1.json",
        "vision.json", "race.json"}
    for p in paths:
        json.loads(p.read_text())
