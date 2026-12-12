#!/usr/bin/env python3
"""verify_push.py — scripted field-for-field verifier for dashboard feed pushes.

Compares a generated feed file (the source of truth) against a stored read-back
file (get_dashboard output), recursively, in order, with types checked.

Exit codes:
    0  clean — stored state matches the feed exactly (modulo JSON
       int/float normalisation and float representation noise)
    1  MISMATCH — at least one differing leaf; the exact paths/values are
       printed, and one incident record per differing leaf is appended to
       the durable incident log (unless --no-log)
    2  input error — unreadable file, bad JSON, or a --stored-path /
       --feed-path that does not exist in its document (fail closed: a
       missing comparison target is never a pass)

Rules this enforces (Kass's order, 2026-11-24):
  - A string where a number belongs (or vice versa) is a FAIL, not a
    rounding difference. Row order matters. A missing or extra row is a
    FAIL. A missing or extra key is a FAIL.
  - Numbers compare with int/float equivalence (0.0 == 0, 75.0 == 75) and
    a tight tolerance for float representation noise only
    (rel_tol=1e-9, abs_tol=1e-9) — enough for 75524.778 vs
    75524.77799999999, far too tight for 46.75 vs 46.93 or 74 vs 74.37.
  - The verifier never invents values: unknown stays unknown, and a
    missing path fails instead of defaulting.

Desk normalisation (learned from live read-backs, 2026-11-25 — the
first protocol runs flagged hundreds of false positives because the
stored shape is NOT the feed shape; the VALUES matched):
  - Market candles: the feed carries positional [o,h,l,c,v] rows timed
    by start + i*step; the desks store {o,h,l,c,v,t} dicts. Candles are
    matched BY TIMESTAMP, never by position — the desks accumulate/roll
    their candle arrays differently (Book #1 keeps a rolling 96, the
    others accumulate since the desk started), so a positional slice
    compares the wrong candles. --stored-slice/--feed-slice are ignored
    for market candles.
  - Ledger rows: feed [ts, side, price, qty, fee] vs stored
    {ts, side, price, qty, fee} dicts. Closed rows: feed
    [close_ts, qty, pnl] vs stored {close_ts, qty, pnl} dicts. The feed
    rows are canonicalised to dicts before comparing; the mapping is the
    feed's documented positional contract, keyed off the stored dict's
    key set (unknown row shapes still fail loudly, never silently pass).
  - Vision part feeds: the desk strips the push-metadata keys 'part'
    and 'desk' on store (compare-if-present: skipped only when the
    stored side lacks them). The scored 'groups' are SPLIT across the
    two vision parts (part 0 carries trend+momentum, part 1 volume+other
    on the gated desk) while the desk MERGES them, so a part feed's
    groups compare as feed-groups SUBSET-OF stored-groups; stored-only
    groups belong to the other part.
  - Book #1's snapshot (feed-name 'trading' only): the oldest desk
    stores a TRANSFORMED snapshot — as_of->timestamp, btc->btc_quantity,
    stop_price->stop_loss, agent_stance->stance, day_pnl->daily_pnl,
    equity_curve ([ts, equity] pairs) -> equity_history ([{equity, t}]
    dicts); it never stores btc_value, day_reward, last_candle,
    trade_stats.gross_loss/gross_profit, activity.last_trade_ts/
    trades_total; it renames stacker_p_up to up_probability (compared
    as-is); it derives starting_balance (100000), daily_pnl_pct and
    trades itself (ignored on the stored side — starting_balance is not
    in the feed at all); and it stores 0 for daily_calendar win_pct on
    zero-trade days where the feed carries null. The
    verifier renames/drops exactly those keys (and prints the coverage
    note) instead of flagging them; the dropped values are still covered
    elsewhere (day_reward is a deterministic function of the verified
    day_pnl; up_probability lives in the vision feed; last_candle in
    the market feed; starting_balance in the desk block).
  - Snapshot desk.status (gated desk, first seen 2026-11-27): the
    feed never carries status inside the desk block; the desk copies
    the snapshot's top-level status there on store. The verifier
    drops a stored-only desk.status only when it equals the feed's
    top-level status; any other value fails loudly.
  - Race desk.status (HA desk, same evening): race feeds carry no
    top-level status at all, and the desk still stamps 'live' into
    the stored desk block. The verifier drops a stored-only
    desk.status of exactly 'live' in a section with no top-level
    status — the desk's actual status is verified separately by the
    snapshot block's top-level status every run. A stored 'paused'
    (or any other value) still fails loudly.
  - Veto gate.brain (gated desk, same evening): the veto feed's
    top-level gate carries run/threshold/label only; the desk copies
    the feed's desk.gate.brain into the stored gate block. The
    verifier drops a stored-only gate.brain only when it equals the
    feed's desk.gate.brain; any other value fails loudly. The other
    desks store the snapshot verbatim and are compared as-is.
  - Veto gate stored only under desk.gate (gated desk, first seen
    2026-12-04 19:03 EST run): the stored veto section carries no
    top-level gate key at all — the identical identity sits in
    stored desk.gate. The verifier drops the feed's top-level gate
    only when stored desk.gate equals the feed's own desk.gate and
    its run/threshold/label equal the feed's top-level gate; any
    difference fails loudly.
  - Snapshot desk.paper / desk.starting_balance hoist (shadow desk,
    first seen 2026-11-28 01:26Z): the feed carries paper and
    starting_balance ONLY inside the desk block; the desk hoists both
    to the stored top level on store and strips desk.paper from the
    stored desk block. The verifier drops the stored-only top-level
    copies only when they equal the feed's desk values, and drops the
    feed's desk.paper only on the same equality; any other value
    fails loudly.
  - Dropped nulls (training desk, first seen 2026-11-28 00:18 EST):
    the desk drops null-valued keys on store (training snapshot
    reads.c2 is null in the feed and absent from the stored
    snapshot). The verifier drops a feed key only when its value is
    null AND the stored side omits it; a null the desk does store,
    or a non-null value the desk omits, still fails loudly. Nulls
    inside list rows are values, never dropped.

Incident log: one JSON object per line in
    goals/tradingagent-muse-learning-trading-bot/hidden_files/push_incidents.jsonl
Each mismatch appends one record per differing leaf with run id, timestamp,
block, field, stored vs feed values, and the attempt number. When a
re-verification (attempt > 1) comes back clean, a resolution record is
appended marking which attempt healed the run. Incident ids are
timestamp+run based — never a reused running number.

Usage:
    .venv/bin/python -m src.dashboards.verify_push \
        --feed /tmp/master_feed.json --stored /tmp/master_stored.json \
        --run-id <cron run id> --job trading-agent-master-feed \
        --desk tradingagent-master-live-desk --feed-name master --attempt 1

    For a per-book snapshot push (feed file is the snapshot JSON, stored
    state carries it under "snapshot"):
        ... --feed /tmp/b5_snapshot.json --stored /tmp/b5_stored.json \
            --stored-path snapshot --block snapshot --book "Book #5" ...

    For a ledger/market/vision/race/veto/gate/fillctx push the feed file
    is the action args JSON itself; --stored-path is the key under which
    the desk stores that section (e.g. "ledger", "market", "vision",
    "race", "vetoes", "gate", "fills"). If the desk stores it at top
    level, omit --stored-path. When the feed is a partial update to a
    whole-desk state, add --subset so only the feed's own keys are
    compared against the stored state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

DEFAULT_LOG = os.path.expanduser(
    "~/workspace/goals/tradingagent-muse-learning-trading-bot/"
    "hidden_files/push_incidents.jsonl"
)

# Path segments that name a feed block, for incident records.
KNOWN_BLOCKS = (
    "recent_decisions",
    "decision_log",
    "equity_curve",
    "dd_curve",
    "ledger",
    "closed",
    "fills",
    "market",
    "vision",
    "race",
    "vetoes",
    "veto",
    "gate",
    "weekhour",
    "daily_calendar",
    "snapshot",
    "indicators",
    "models",
    "rows",
)

REL_TOL = 1e-9
ABS_TOL = 1e-9

# --- Desk-normalisation maps (see module docstring) -----------------------
# Stored-dict key set -> feed positional row order. The stored dict's key
# set is the discriminator; an unlisted key set is never canonicalised.
_ROW_FIELDS_BY_STORED_KEYS = {
    frozenset({"ts", "side", "price", "qty", "fee"}): ("ts", "side", "price", "qty", "fee"),
    frozenset({"close_ts", "qty", "pnl"}): ("close_ts", "qty", "pnl"),
}
_MARKET_STORED_KEYS = frozenset({"o", "h", "l", "c", "v", "t"})
_MARKET_FEED_KEYS = ("o", "h", "l", "c", "v")

# Vision part feeds: push-metadata keys the desk strips on store.
_VISION_META_KEYS = ("part", "desk")

# Book #1 snapshot (feed-name 'trading' only): feed key -> stored key.
_TRADING_SNAPSHOT_RENAMES = {
    "as_of": "timestamp",
    "btc": "btc_quantity",
    "stop_price": "stop_loss",
    "agent_stance": "stance",
    "day_pnl": "daily_pnl",
    "equity_curve": "equity_history",
    "stacker_p_up": "up_probability",
}
# Feed keys the Book #1 desk never stores (see docstring for coverage).
# NOTE (2026-11-25 live validation): starting_balance is NOT in the feed
# at all — the desk derives it (100000) itself, so it is ignored on the
# stored side, not compared.
_TRADING_SNAPSHOT_DROP_KEYS = {
    "btc_value", "day_reward", "last_candle",
}
_TRADING_SNAPSHOT_DROP_SUBKEYS = {
    "trade_stats": {"gross_loss", "gross_profit"},
    "activity": {"last_trade_ts", "trades_total"},
}
# Stored-only keys the Book #1 desk derives itself.
_TRADING_SNAPSHOT_IGNORE_STORED = {"daily_pnl_pct", "trades", "starting_balance"}


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numbers_equal(a, b) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _parse_path(path: str):
    """Split a dotted path like 'books[4].decision_log[7][0]' into segments."""
    segs = []
    cur = ""
    i = 0
    while i < len(path):
        c = path[i]
        if c == ".":
            if cur:
                segs.append(cur)
                cur = ""
            i += 1
        elif c == "[":
            if cur:
                segs.append(cur)
                cur = ""
            j = path.index("]", i)
            segs.append(int(path[i + 1 : j]))
            i = j + 1
        else:
            cur += c
            i += 1
    if cur:
        segs.append(cur)
    return segs


def _navigate(doc, path: str, label: str):
    if not path:
        return doc
    node = doc
    for seg in _parse_path(path):
        if isinstance(seg, int):
            if not isinstance(node, list) or seg < 0 or seg >= len(node):
                raise KeyError(f"{label}: path {path!r} missing at [{seg}]")
            node = node[seg]
        else:
            if not isinstance(node, dict) or seg not in node:
                raise KeyError(f"{label}: path {path!r} missing key {seg!r}")
            node = node[seg]
    return node


def _fmt_path(segs) -> str:
    out = ""
    for s in segs:
        if isinstance(s, int):
            out += f"[{s}]"
        else:
            out += ("." if out else "") + str(s)
    return out


def _is_market_pair(feed_rows, stored_rows) -> bool:
    """True when feed rows are positional [o,h,l,c(,v)] candles and stored
    rows are {o,h,l,c,v,t} dicts."""
    if not feed_rows or not stored_rows:
        return False
    f0, s0 = feed_rows[0], stored_rows[0]
    return (
        isinstance(f0, list)
        and len(f0) in (4, 5)
        and all(_is_number(v) for v in f0)
        and isinstance(s0, dict)
        and set(s0.keys()) == _MARKET_STORED_KEYS
    )


def _diff_market(feed_rows, stored_rows, segs, market_time):
    """Compare market candles matched by timestamp (t = start + i*step).
    Extra stored candles are history / the other part and are ignored."""
    start, step = market_time
    stored_by_t = {}
    for r in stored_rows:
        t = r.get("t")
        if t is not None:
            stored_by_t[t] = r
    for i, row in enumerate(feed_rows):
        t = start + i * step
        if t not in stored_by_t:
            yield (segs + [i], row, f"<MISSING candle at t={t}>")
            continue
        s = stored_by_t[t]
        keys = _MARKET_FEED_KEYS[: len(row)]
        yield from diff(
            {k: row[j] for j, k in enumerate(keys)},
            {k: s[k] for k in keys},
            segs + [i],
        )


def _row_fields_for(stored_row):
    """Positional field order for a stored dict row, or None if the row
    shape is not one of the known feed contracts."""
    if not isinstance(stored_row, dict):
        return None
    return _ROW_FIELDS_BY_STORED_KEYS.get(frozenset(stored_row.keys()))


def _looks_like_named_rows(feed_rows, stored_rows) -> bool:
    """True when feed rows are positional lists and stored rows are named
    dicts of a known feed contract (ledger / closed)."""
    if not feed_rows or not stored_rows:
        return False
    if not all(isinstance(r, list) for r in feed_rows):
        return False
    if not all(isinstance(r, dict) for r in stored_rows):
        return False
    fields = _row_fields_for(stored_rows[0])
    if fields is None:
        return False
    return all(len(r) == len(fields) for r in feed_rows)


def diff(feed, stored, segs=None, ctx=None):
    """Yield (path_segments, feed_value, stored_value) for every difference.

    ctx (optional): {"market_time": (start, step), "vision_part": bool}.
    market_time comes from the feed file's top-level start/step and is
    used to match market candles by timestamp. vision_part marks a vision
    part feed (its 'groups' are a subset of the desk's merged groups).
    """
    segs = segs or []
    ctx = ctx or {}
    if _is_number(feed) and _is_number(stored):
        if not _numbers_equal(feed, stored):
            yield (segs, feed, stored)
        return
    if isinstance(feed, bool) or isinstance(stored, bool):
        if feed is not stored:
            yield (segs, feed, stored)
        return
    if feed is None or stored is None:
        if feed is not stored:
            yield (segs, feed, stored)
        return
    if isinstance(feed, str) or isinstance(stored, str):
        if not (isinstance(feed, str) and isinstance(stored, str)) or feed != stored:
            yield (segs, feed, stored)
        return
    if isinstance(feed, dict) and isinstance(stored, dict):
        for key in feed:
            if key not in stored:
                # Vision part feeds: 'part'/'desk' are push metadata the
                # desk strips on store — skipped only when the stored
                # side lacks them (compare-if-present).
                if ctx.get("vision_part") and key in _VISION_META_KEYS:
                    continue
                yield (segs + [key], feed[key], "<MISSING>")
            else:
                # Vision part feeds: 'groups' is split across the two
                # parts while the desk merges them — stored-only groups
                # belong to the other part, not to this push.
                if (
                    ctx.get("vision_part")
                    and key == "groups"
                    and isinstance(feed[key], dict)
                    and isinstance(stored[key], dict)
                ):
                    for gkey in feed[key]:
                        if gkey not in stored[key]:
                            yield (segs + [key, gkey], feed[key][gkey], "<MISSING>")
                        else:
                            yield from diff(
                                feed[key][gkey], stored[key][gkey],
                                segs + [key, gkey], ctx,
                            )
                    continue
                yield from diff(feed[key], stored[key], segs + [key], ctx)
        for key in stored:
            if key not in feed:
                yield (segs + [key], "<ABSENT>", stored[key])
        return
    if isinstance(feed, list) and isinstance(stored, list):
        # Market candles match by timestamp, never by position.
        if ctx.get("market_time") and _is_market_pair(feed, stored):
            yield from _diff_market(feed, stored, segs, ctx["market_time"])
            return
        # Ledger/closed rows: canonicalise the feed's positional rows to
        # the stored dicts' named fields, then compare as dicts.
        if _looks_like_named_rows(feed, stored):
            fields = _row_fields_for(stored[0])
            feed = [
                {k: r[j] for j, k in enumerate(fields)} if isinstance(r, list) else r
                for r in feed
            ]
        if len(feed) != len(stored):
            yield (
                segs + ["<len>"],
                f"{len(feed)} rows",
                f"{len(stored)} rows",
            )
        for i in range(min(len(feed), len(stored))):
            yield from diff(feed[i], stored[i], segs + [i], ctx)
        return
    # Type mismatch (e.g. list vs dict, number vs string already handled above).
    yield (segs, feed, stored)


def _block_for_path(segs, fallback: str) -> str:
    for s in segs:
        if isinstance(s, str) and s in KNOWN_BLOCKS:
            return s
    return fallback


def _book_for_path(segs, override):
    if override:
        return override
    for i, s in enumerate(segs):
        if s == "books" and i + 1 < len(segs) and isinstance(segs[i + 1], int):
            return f"Book #{segs[i + 1] + 1}"
    return None


def _row_ts_for_path(feed_doc, segs):
    """If the differing leaf sits in a list row whose first element looks
    like an ISO timestamp, return it (decision_log / recent_decisions rows)."""
    try:
        node = feed_doc
        for s in segs:
            if isinstance(node, (list, dict)) and s in node:
                node = node[s]
            elif isinstance(node, list) and isinstance(s, int) and 0 <= s < len(node):
                node = node[s]
            else:
                return None
        # Walk back up: find the enclosing row list.
        parent = feed_doc
        for s in segs[:-1]:
            if isinstance(parent, dict):
                parent = parent[s]
            elif isinstance(parent, list):
                parent = parent[s]
        if isinstance(parent, list) and parent and isinstance(parent[0], str):
            ts = parent[0]
            if len(ts) >= 10 and ts[4] == "-" and ts[7] == "-":
                return ts
    except Exception:
        return None
    return None


def _row_key(row):
    """Timestamp key of a feed row: first element of a positional row, or
    the ts/timestamp field of a dict row."""
    if isinstance(row, list) and row and isinstance(row[0], str):
        return row[0]
    if isinstance(row, dict):
        for k in ("ts", "timestamp", "t"):
            if k in row:
                return row[k]
    return None


def _parse_slice(spec: str, label: str):
    """Parse 'a:b' (either side may be empty) into a slice object."""
    if ":" not in spec:
        raise ValueError(f"{label}: slice must be 'a:b', got {spec!r}")
    a, b = spec.split(":", 1)
    try:
        start = int(a) if a.strip() else None
        stop = int(b) if b.strip() else None
    except ValueError:
        raise ValueError(f"{label}: slice bounds must be integers, got {spec!r}")
    return slice(start, stop)


def _normalize_desk_derived(feed_node, stored_node):
    """Drop stored-only fields the desk derives itself (gated
    snapshot desk.status, HA race desk.status, gated veto gate.brain,
    gated veto gate stored only under desk.gate, shadow snapshot
    desk.paper / desk.starting_balance hoist — all first seen
    2026-11-27/28 or 2026-12-04): the feed never carries these values
    where the desk stores them; the desk copies them from a value the
    feed DOES carry. Returns (feed, stored, notes). The excuses, and
    only these:
      - desk.status: the stored value equals the feed's top-level
        status (snapshot feeds carry it; the desk copies it into the
        desk block), or the stored value is 'live' and the feed
        carries no top-level status at all (race feeds carry none;
        the desk's liveness is verified separately by the snapshot
        block's top-level status every run).
      - gate.brain: the stored value equals the feed's own
        desk.gate.brain (veto feeds carry the brain only inside the
        desk block; the desk copies it into the stored top-level
        gate block).
      - gate stored only under desk.gate: the stored veto section
        carries no top-level gate, but stored desk.gate equals the
        feed's own desk.gate and its run/threshold/label equal the
        feed's top-level gate (the feed's top-level gate is dropped
        from the comparison — every value it carries is verified at
        its stored location).
      - paper / starting_balance: the stored top-level value equals
        the feed's desk value (snapshot feeds carry them only inside
        the desk block; the desk hoists them to the top level on
        store and strips desk.paper from the stored desk block).
        The feed's desk.paper is dropped only on the same equality.
    Anything else — a stored 'paused', a gate.brain that does not
    equal the feed's desk.gate.brain, a stored desk.gate that does
    not equal the feed's desk.gate, a top-level gate that disagrees
    with the stored desk.gate, a hoisted value that does not
    equal the feed's desk value, or a feed-carried value that
    differs from the stored one — is left alone and fails loudly
    below."""
    import copy

    feed = copy.deepcopy(feed_node)
    stored = copy.deepcopy(stored_node)
    notes = []
    if (
        isinstance(feed.get("desk"), dict)
        and isinstance(stored.get("desk"), dict)
        and "status" not in feed["desk"]
        and "status" in stored["desk"]
    ):
        top = feed.get("status")
        if top is not None and stored["desk"]["status"] == top:
            stored["desk"].pop("status")
            notes.append(
                "desk-derived, ignored on the stored side: desk.status "
                f"(equals top-level status {top!r})"
            )
        elif top is None and stored["desk"]["status"] == "live":
            stored["desk"].pop("status")
            notes.append(
                "desk-derived, ignored on the stored side: desk.status "
                "'live' (feed carries no top-level status; desk status "
                "is verified via the snapshot block)"
            )
    # The desk copies the feed's desk.gate.brain into the stored
    # top-level gate block (gated veto, 2026-11-27): the veto feed's
    # gate carries run/threshold/label only.
    feed_gate = feed.get("desk") if isinstance(feed.get("desk"), dict) else {}
    feed_brain = feed_gate.get("gate", {}).get("brain") if isinstance(feed_gate.get("gate"), dict) else None
    if (
        isinstance(feed.get("gate"), dict)
        and isinstance(stored.get("gate"), dict)
        and "brain" not in feed["gate"]
        and feed_brain is not None
        and stored["gate"].get("brain") == feed_brain
    ):
        stored["gate"].pop("brain")
        notes.append(
            "desk-derived, ignored on the stored side: gate.brain "
            f"(equals feed desk.gate.brain {feed_brain!r})"
        )
    # The desk stores the veto feed's top-level gate ONLY under
    # desk.gate (gated desk, 2026-12-04 19:03 EST run): the stored
    # veto section carries no top-level gate key at all, while the
    # identical identity sits in stored desk.gate. Excused only when
    # the stored desk.gate equals the feed's own desk.gate AND its
    # run/threshold/label equal the feed's top-level gate — every
    # value the top-level gate carries is then verified at its stored
    # location. Any difference is left alone and fails loudly below.
    if (
        isinstance(feed.get("gate"), dict)
        and "gate" not in stored
        and isinstance(feed.get("desk"), dict)
        and isinstance(feed["desk"].get("gate"), dict)
        and isinstance(stored.get("desk"), dict)
        and isinstance(stored["desk"].get("gate"), dict)
        and stored["desk"]["gate"] == feed["desk"]["gate"]
        and all(
            stored["desk"]["gate"].get(k) == feed["gate"].get(k)
            for k in ("run", "threshold", "label")
        )
    ):
        feed.pop("gate")
        notes.append(
            "desk-derived, ignored on the feed side: top-level gate "
            "(stored under desk.gate with identical run/threshold/label)"
        )
    # The shadow desk hoists desk.paper / desk.starting_balance to the
    # stored top level on store (2026-11-28 01:26Z run): the snapshot
    # feed carries them only inside the desk block, and the desk
    # strips desk.paper from the stored desk block. Excused only
    # when the stored top-level value equals the feed's desk value;
    # the feed's desk.paper is dropped only on the same equality, so
    # a hoisted value that differs still fails loudly below.
    feed_desk = feed.get("desk") if isinstance(feed.get("desk"), dict) else {}
    for key in ("paper", "starting_balance"):
        if (
            key in feed_desk
            and key not in feed
            and key in stored
            and stored[key] == feed_desk[key]
        ):
            value = feed_desk[key]
            stored.pop(key)
            notes.append(
                "desk-derived, ignored on the stored side: top-level "
                f"{key} (equals feed desk.{key} {value!r})"
            )
            if key == "paper":
                feed["desk"].pop(key, None)
                notes.append(
                    "desk-derived, ignored on the feed side: desk.paper "
                    f"(desk hoists it to the top level, equals {value!r})"
                )
    return feed, stored, notes


def _normalize_dropped_nulls(feed_node, stored_node):
    """Drop feed keys whose value is None where the stored side omits
    the key (training snapshot reads.c2, first seen 2026-11-28
    00:18 EST run): the desk drops null-valued keys on store, so a
    feed null the desk omits is not a slip — the value is null
    either way, and nothing is misrepresented. Returns (feed,
    stored, notes). Only the exact excuse is dropped: a feed key
    the stored side DOES carry is compared as-is (null vs a value
    still fails loudly below), and a non-null feed value missing
    from stored is left alone and fails loudly. Nulls inside list
    rows are values, not keys, and are never dropped."""
    import copy

    feed = copy.deepcopy(feed_node)
    stored = copy.deepcopy(stored_node)
    notes = []

    def walk(f, s, path):
        if isinstance(f, dict) and isinstance(s, dict):
            for key in list(f.keys()):
                child_path = f"{path}.{key}" if path else key
                if key not in s:
                    if f[key] is None:
                        del f[key]
                        notes.append(
                            "feed null dropped on store by desk: "
                            f"{child_path} (feed carries null, desk omits the key)"
                        )
                    continue
                walk(f[key], s[key], child_path)
        elif isinstance(f, list) and isinstance(s, list):
            for i in range(min(len(f), len(s))):
                walk(f[i], s[i], f"{path}[{i}]")

    walk(feed, stored, "")
    return feed, stored, notes


def _normalize_trading_snapshot(feed_node, stored_node):
    """Rewrite a Book #1 ('trading') snapshot feed into the oldest desk's
    stored shape (see module docstring). Returns (feed, stored, notes);
    the notes name every rename/drop so the reduced coverage is visible,
    never silent."""
    import copy

    feed = copy.deepcopy(feed_node)
    stored = copy.deepcopy(stored_node)
    notes = []
    for old, new in _TRADING_SNAPSHOT_RENAMES.items():
        if old not in feed:
            continue
        if old == "equity_curve":
            curve = feed.pop(old)
            hist = []
            for row in curve:
                if isinstance(row, list) and len(row) == 2:
                    ts, eq = row if isinstance(row[0], str) else (row[1], row[0])
                    hist.append({"equity": eq, "t": ts})
                else:
                    hist.append(row)
            feed[new] = hist
        else:
            feed[new] = feed.pop(old)
        notes.append(f"renamed {old} -> {new} (desk stores {new})")
    for key in sorted(_TRADING_SNAPSHOT_DROP_KEYS):
        if key in feed:
            feed.pop(key)
            notes.append(f"not stored by this desk, unverified here: {key}")
    for parent, subkeys in _TRADING_SNAPSHOT_DROP_SUBKEYS.items():
        if isinstance(feed.get(parent), dict):
            for sk in sorted(subkeys):
                if sk in feed[parent]:
                    feed[parent].pop(sk)
                    notes.append(f"not stored by this desk, unverified here: {parent}.{sk}")
    for key in sorted(_TRADING_SNAPSHOT_IGNORE_STORED):
        if key in stored:
            stored.pop(key)
            notes.append(f"desk-derived, ignored on the stored side: {key}")
    # The feed nulls daily_calendar win_pct on zero-trade days; the desk
    # stores 0. That representation difference is not a slip — but only
    # on zero-trade days: a null win_pct on a traded day is left alone
    # and fails loudly below.
    if isinstance(feed.get("daily_calendar"), list):
        for row in feed["daily_calendar"]:
            if (
                isinstance(row, dict)
                and row.get("win_pct") is None
                and row.get("trades") == 0
            ):
                row["win_pct"] = 0
                notes.append(
                    f"win_pct None -> 0 on no-trade day {row.get('date')} "
                    "(feed nulls it, desk stores 0)"
                )
    return feed, stored, notes


def _market_time_from(feed_doc):
    """(start_epoch, step_seconds) from a market feed file, or None."""
    try:
        start = feed_doc.get("start")
        step = feed_doc.get("step")
        if step is None or start is None:
            return None
        step = int(step)
        if isinstance(start, (int, float)):
            return (int(start), step)
        if isinstance(start, str):
            from datetime import datetime

            dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
            return (int(dt.timestamp()), step)
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def diff_rows_by_ts(feed_rows, stored_rows, ctx=None):
    """Compare two row lists matched on timestamp (for part feeds whose
    rows land merged into a larger stored section, e.g. market0/market1).
    Every feed row must exist in stored with identical values; extra
    stored rows are ignored (they belong to the other part)."""
    ctx = ctx or {}
    stored_by_ts = {}
    for r in stored_rows:
        k = _row_key(r)
        if k is not None:
            stored_by_ts[k] = r
    out = []
    for row in feed_rows:
        k = _row_key(row)
        if k is None:
            out.append((["<row>"], row, "<NO TIMESTAMP KEY>"))
            continue
        if k not in stored_by_ts:
            out.append(([k], row, "<MISSING>"))
            continue
        out.extend(diff(row, stored_by_ts[k], [k], ctx))
    return out


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_incidents(log_path, records) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feed", required=True, help="generated feed file (source of truth)")
    ap.add_argument("--stored", required=True, help="stored read-back file (get_dashboard)")
    ap.add_argument("--feed-path", default="", help="dot path into the feed doc (default: whole doc)")
    ap.add_argument("--stored-path", default="", help="dot path into the stored doc (default: whole doc)")
    ap.add_argument("--run-id", default="", help="cron run id (or scheduled time)")
    ap.add_argument("--job", default="", help="cron job id")
    ap.add_argument("--desk", default="", help="dashboard slug")
    ap.add_argument("--feed-name", default="", help="feed name (master, champ, ...)")
    ap.add_argument("--block", default="feed", help="block label for incident records")
    ap.add_argument("--book", default="", help="book label, e.g. 'Book #5'")
    ap.add_argument("--attempt", type=int, default=1, help="push attempt number (1-based)")
    ap.add_argument("--incident-log", default=DEFAULT_LOG)
    ap.add_argument("--no-log", action="store_true", help="do not append to the incident log")
    ap.add_argument("--subset", action="store_true",
                    help="compare only the feed doc's top-level keys against the "
                         "same keys in the stored doc (for feeds that are a "
                         "partial update to a whole-desk state, e.g. ledger); "
                         "stored-only keys are ignored, feed-only keys are "
                         "mismatches")
    ap.add_argument("--match-rows", action="store_true",
                    help="match rows by timestamp instead of by position: "
                         "--feed-path and --stored-path must point at row "
                         "lists; every feed row must exist in stored with "
                         "identical values (extra stored rows are ignored, "
                         "they belong to the other part)")
    ap.add_argument("--feed-slice", default="",
                    help="slice 'a:b' applied to the feed node when it is a "
                         "list (e.g. compare one part of a merged section)")
    ap.add_argument("--stored-slice", default="",
                    help="slice 'a:b' applied to the stored node when it is "
                         "a list (e.g. market part 0 is stored candles "
                         "0:48, part 1 is 48:96)")
    args = ap.parse_args(argv)

    try:
        with open(args.feed, encoding="utf-8") as fh:
            feed_doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"INPUT ERROR: cannot read feed file {args.feed}: {exc}", file=sys.stderr)
        return 2
    try:
        with open(args.stored, encoding="utf-8") as fh:
            stored_doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"INPUT ERROR: cannot read stored file {args.stored}: {exc}", file=sys.stderr)
        return 2

    try:
        feed_node = _navigate(feed_doc, args.feed_path, "feed")
    except KeyError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        stored_node = _navigate(stored_doc, args.stored_path, "stored")
    except KeyError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    ctx = {
        "market_time": _market_time_from(feed_doc),
        "vision_part": isinstance(feed_doc.get("part"), int),
    }

    # Book #1's desk stores a transformed snapshot (renames + drops);
    # normalise the feed into the desk's shape before comparing.
    if (
        args.feed_name == "trading"
        and isinstance(feed_node, dict)
        and isinstance(stored_node, dict)
    ):
        feed_node, stored_node, notes = _normalize_trading_snapshot(feed_node, stored_node)
        for n in notes:
            print(f"NOTE (Book #1 snapshot shape): {n}")

    # Every section's desk block: the desk may stamp desk.status on
    # store (gated snapshot, HA race, 2026-11-27) and copy
    # desk.gate.brain into a stored top-level gate block (gated veto,
    # same evening) — or store the veto gate only under desk.gate
    # (gated veto, 2026-12-04). The feed never carries those values
    # where the desk stores them. Drop them only on the documented
    # excuses; anything else fails loudly.
    if isinstance(feed_node, dict) and isinstance(stored_node, dict):
        feed_node, stored_node, notes = _normalize_desk_derived(feed_node, stored_node)
        for n in notes:
            print(f"NOTE (desk shape): {n}")

    # The desk drops null-valued keys on store (training snapshot
    # reads.c2, 2026-11-28): a feed null the stored side omits is
    # not a slip — the value is null either way. Drop only that
    # exact excuse; a null the desk DOES store, or a non-null value
    # the desk omits, still fails loudly below.
    if isinstance(feed_node, dict) and isinstance(stored_node, dict):
        feed_node, stored_node, notes = _normalize_dropped_nulls(feed_node, stored_node)
        for n in notes:
            print(f"NOTE (desk shape): {n}")

    # Market candles match by timestamp, never by position: the desks
    # accumulate/roll their candle arrays differently, so a positional
    # slice compares the wrong candles. Skip slices for market pairs.
    is_market = (
        isinstance(feed_node, list)
        and isinstance(stored_node, list)
        and ctx["market_time"] is not None
        and _is_market_pair(feed_node, stored_node)
    )
    if is_market:
        print("NOTE: market candles matched by timestamp (slices ignored)")
    else:
        try:
            if args.feed_slice:
                if not isinstance(feed_node, list):
                    print("INPUT ERROR: --feed-slice needs a list", file=sys.stderr)
                    return 2
                feed_node = feed_node[_parse_slice(args.feed_slice, "feed")]
            if args.stored_slice:
                if not isinstance(stored_node, list):
                    print("INPUT ERROR: --stored-slice needs a list", file=sys.stderr)
                    return 2
                stored_node = stored_node[_parse_slice(args.stored_slice, "stored")]
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2

    if args.subset:
        if not isinstance(feed_node, dict) or not isinstance(stored_node, dict):
            print("INPUT ERROR: --subset needs dicts on both sides", file=sys.stderr)
            return 2
        stored_node = {k: stored_node[k] for k in feed_node if k in stored_node}

    if args.match_rows:
        if not isinstance(feed_node, list) or not isinstance(stored_node, list):
            print("INPUT ERROR: --match-rows needs lists on both sides", file=sys.stderr)
            return 2
        mismatches = diff_rows_by_ts(feed_node, stored_node, ctx)
    else:
        mismatches = list(diff(feed_node, stored_node, ctx=ctx))
    ts = _utcnow()
    if not mismatches:
        print(f"CLEAN: {args.feed_name or 'feed'} matches stored state "
              f"({args.feed} vs {args.stored})")
        if not args.no_log and args.attempt > 1 and args.run_id:
            append_incidents(args.incident_log, [{
                "type": "resolution",
                "run_id": args.run_id,
                "ts_utc": ts,
                "job": args.job,
                "desk": args.desk,
                "feed": args.feed_name,
                "block": args.block,
                "healed_attempt": args.attempt,
                "notes": f"re-verification clean on attempt {args.attempt}",
            }])
            print(f"resolution recorded for run {args.run_id} "
                  f"(healed on attempt {args.attempt})")
        return 0

    print(f"MISMATCH: {len(mismatches)} differing field(s) "
          f"({args.feed} vs {args.stored})")
    records = []
    for i, (segs, fval, sval) in enumerate(mismatches):
        path = _fmt_path(segs)
        print(f"  {path}: feed={fval!r} stored={sval!r}")
        row_ts = _row_ts_for_path(feed_doc, segs)
        if row_ts is None and segs and isinstance(segs[0], str) \
                and len(segs[0]) >= 10 and segs[0][4] == "-":
            row_ts = segs[0]  # --match-rows paths start with the row timestamp
        records.append({
            "id": f"{ts}_{args.job or 'push'}_{_block_for_path(segs, args.block)}_"
                  f"{segs[-1] if segs else 'root'}_{i}",
            "run_id": args.run_id,
            "ts_utc": ts,
            "job": args.job,
            "desk": args.desk,
            "feed": args.feed_name,
            "block": _block_for_path(segs, args.block),
            "book": _book_for_path(segs, args.book or None),
            "field": str(segs[-1]) if segs else "root",
            "row_ts": row_ts,
            "path": path,
            "stored": sval,
            "feed_value": fval,
            "attempts": args.attempt,
            "healed": False,
            "healed_attempt": None,
            "notes": f"attempt {args.attempt} diff: stored {sval!r} vs feed {fval!r}",
        })
    if not args.no_log:
        append_incidents(args.incident_log, records)
        print(f"{len(records)} incident(s) appended to {args.incident_log}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
