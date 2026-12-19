# Book #6 seat

`seat.json` is the hash-pinned seat manifest. The engine
(`src/book6/engine.py`) refuses to step if the file's `seat_hash`
does not match its contents, or if the seat differs from the one
`data/paper_book6.db` was seeded with. Loud failure is by design —
history is never rewritten under a quietly edited variant.

## Current seat (2026-12-18, stage 5)

- Variant **A+meta** (as designed; long-only is parameterizable but
  NOT seated — picking it after stage-4 numbers would be selection)
- Mode **shadow**: decisions recorded, no fills, $100,000 flat.
  G1 failed at stage 4 (DSR ~0.74 < 0.95, null p = 0.267,
  AUC 0.467), so Book #6 does not trade until Kass rules.
- Meta model: **none seated** (none was persisted at stage 4).
  q is blank, never faked; A+meta paper entries block with
  `no_seat_model` until a gate is seated here with its sha256.
- Crown-following policy: seat re-pins only on a recorded crowning
  ruling + Kass approval; never auto-follows a nightly challenger.
  Book #5 stays locked on Era 3, untouched.

## Re-seating procedure (Kass's call alone)

1. Edit `seat.json` (variant/mode/model), recompute `seat_hash`
   via `book6.engine.seat_hash`, record the ruling + date in the
   seat's `seat_policy` note.
2. Archive the old DB/state (`data/paper_book6.db`,
   `data/book6_state.json`) — do not delete history.
3. Re-seed flat $100,000 at a fresh 6h anchor, regenerate feeds,
   verify the desk at phone width before calling it live.
