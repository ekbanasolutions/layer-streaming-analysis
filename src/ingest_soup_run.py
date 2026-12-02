"""Ingest a cloud-exported ``soup_run.json`` snapshot into the local tracker.

``run_resident.sh`` for a study too large for a 24 GB card
(``qwen35_27b_dolly``, ``qwen3_32b_dolly``) trains off-machine, so the local
``~/.soup/experiments.db`` never sees that arm — ``diff_loss_curves.py`` and
``consolidate_results.py`` fail with ``run not found``. ``eval_benchmark.py``'s
export step already writes a self-contained snapshot into the arm's output
directory: every tracker table row for the run id, with raw ``details_json``.
This script loads those rows back in, so every local script then works
unchanged, as if the run had happened here. A ``--base`` snapshot is the
same file with only ``eval_results``; pass that path on the command line.
"""

from __future__ import annotations

import limit_threads  # noqa: F401  — before numpy/torch

import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def snap_run_id(snap: dict) -> str:
    """Run id from the training row, or from the first table that has one."""
    if snap.get("runs"):
        return snap["runs"][0]["run_id"]
    for rows in snap.values():
        if rows and isinstance(rows[0], dict) and rows[0].get("run_id"):
            return rows[0]["run_id"]
    raise SystemExit("snapshot has no run_id")


def _eval_already(conn, row: dict) -> bool:
    return (
        conn.execute(
            """SELECT 1 FROM eval_results
               WHERE run_id = ? AND benchmark = ? AND score = ? AND details_json = ?
               LIMIT 1""",
            (row["run_id"], row["benchmark"], row["score"], row["details_json"]),
        ).fetchone()
        is not None
    )


def ingest_snapshot(tracker, snap: dict) -> dict:
    """Insert one snapshot's rows into the local tracker; per-table row counts.

    The snapshot's ``id`` columns are dropped: local tables are AUTOINCREMENT,
    so exporting rows with ids would collide with existing local rows. Any
    local table with a ``run_id`` column is covered, mirroring how
    ``export_soup_run`` builds the snapshot, so a new Soup table needs no
    change here. An already-fully-ingested run (runs row plus metric rows) is
    skipped, making a replay a no-op instead of a duplicate. A base snapshot
    has no runs row; an eval row already stored with the same score is skipped,
    and a later score is inserted beside it.
    """
    conn = tracker._get_conn()
    run_id = snap_run_id(snap)
    if snap.get("runs"):
        existing = conn.execute("SELECT COUNT(*) FROM metrics WHERE run_id = ?", (run_id,)).fetchone()[0]
        if existing and conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
            print(f"{run_id}: already ingested ({existing} metric rows), skipped")
            return {}
    counts: dict = {}
    tables = [
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
    ]
    for table in tables:
        rows = snap.get(table) or []
        if table == "eval_results" and not snap.get("runs"):
            rows = [row for row in rows if not _eval_already(conn, row)]
        if not rows:
            continue
        # Table names come from the local schema, not the JSON; the only thing
        # taken from the JSON is which of those tables it supplies rows for.
        local_cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        usable = [col for col in local_cols if col != "id" and col in rows[0]]
        conn.executemany(
            f"INSERT OR REPLACE INTO {table} ({', '.join(usable)}) VALUES ({', '.join('?' * len(usable))})",
            [tuple(row[col] for col in usable) for row in rows],
        )
        counts[table] = len(rows)
    conn.commit()
    return counts


def _backup_db(tracker) -> Path:
    """One-time sqlite backup before any write. Never overwritten."""
    target = Path(tracker.db_path).with_suffix(".db.backup-ingest")
    if target.exists():
        return target
    dst = sqlite3.connect(target)
    with dst:
        tracker._get_conn().backup(dst)
    dst.close()
    print(f"backup: {target}")
    return target


def pending_snapshots(tracker, studies: list[str]) -> list[Path]:
    """Exports of configured resident arms that have no local runs row.

    A cloud-trained arm is exactly a run the local tracker never saw whose
    ``output/<arm>/soup_run.json`` exists. Explicit CLI paths skip discovery.
    """
    from load_config import load_config, run_name

    out: list[Path] = []
    for study in studies:
        config = load_config(study)
        run_id = run_name(config, "resident")
        if tracker.get_run(run_id) is not None:
            continue
        path = ROOT / config["resident"]["output"] / "soup_run.json"
        if path.is_file():
            out.append(path)
    return out


def _synthetic_snap(run_id: str) -> dict:
    """Snapshot whose snapshot-side ``id`` values would collide if kept."""
    return {
        "runs": [
            {
                "run_id": run_id,
                "created_at": "2026-01-01T00:00:00",
                "status": "completed",
                "config_json": "{}",
                "run_kind": "train",
                "total_steps": 20,
                "final_loss": 0.5,
            }
        ],
        "metrics": [
            {"id": 900, "run_id": run_id, "step": 10, "loss": 2.0, "timestamp": "2026-01-01T00:00:01"},
            {"id": 901, "run_id": run_id, "step": 20, "loss": 0.5, "val_loss": 0.4, "timestamp": "2026-01-01T00:00:02"},
        ],
        "eval_results": [
            {
                "id": 500,
                "run_id": run_id,
                "model_path": "hub/id",
                "benchmark": "gsm8k",
                "score": 0.25,
                "details_json": '{"exact_match,strict-match": 0.25}',
                "created_at": "2026-01-01T00:00:03",
            }
        ],
    }


def self_check() -> int:
    """Ingest a synthetic snapshot into a temporary tracker and verify it.

    Checks: local AUTOINCREMENT ids replace the snapshot's (no collision), a
    column missing from the snapshot doesn't block the rest of the row,
    ``details_json`` round-trips, the backup file is written, and a replay is
    a no-op. The temporary directory is removed on return.
    """
    from soup_cli.experiment.tracker import ExperimentTracker

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tracker = ExperimentTracker(db_path=Path(tmp) / "experiments.db")
        snap = _synthetic_snap("ingest_test_resident")

        counts = ingest_snapshot(tracker, snap)
        if counts != {"runs": 1, "metrics": 2, "eval_results": 1}:
            raise SystemExit(f"ingest counts {counts}")
        ids = [row[0] for row in tracker._get_conn().execute("SELECT id FROM metrics ORDER BY id")]
        if ids != [1, 2]:
            raise SystemExit(f"snapshot ids were not dropped: {ids}")
        run = tracker.get_run("ingest_test_resident")
        if run is None or run["status"] != "completed":
            raise SystemExit(f"runs row not readable after ingest: {run}")
        evals = tracker.get_eval_results("ingest_test_resident")
        if not evals or evals[0]["details_json"] != '{"exact_match,strict-match": 0.25}':
            raise SystemExit(f"eval row damaged: {evals}")

        backup = Path(tracker.db_path).with_suffix(".db.backup-ingest")
        if _backup_db(tracker) != backup or not backup.is_file():
            raise SystemExit(f"backup not written at {backup}")

        replay = ingest_snapshot(tracker, snap)
        if replay != {}:
            raise SystemExit(f"replay should be a skipped no-op: {replay}")
        n = tracker._get_conn().execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        if n != 2:
            raise SystemExit(f"replay duplicated rows: {n}")

        base = {
            "eval_results": [
                {
                    "id": 7,
                    "run_id": "s_base",
                    "model_path": "hub/id",
                    "benchmark": "gsm8k",
                    "score": 0.1,
                    "details_json": '{"exact_match,strict-match": 0.1}',
                    "created_at": "2026-01-02T00:00:00",
                }
            ]
        }
        if ingest_snapshot(tracker, base) != {"eval_results": 1}:
            raise SystemExit("base snapshot was not ingested")
        if ingest_snapshot(tracker, base) != {}:
            raise SystemExit("base replay should be a no-op")
        base["eval_results"][0]["score"] = 0.9
        base["eval_results"][0]["details_json"] = '{"exact_match,strict-match": 0.9}'
        if ingest_snapshot(tracker, base) != {"eval_results": 1}:
            raise SystemExit("a new base score should be inserted")
        n_eval = tracker._get_conn().execute(
            "SELECT COUNT(*) FROM eval_results WHERE run_id = 's_base'"
        ).fetchone()[0]
        if n_eval != 2:
            raise SystemExit(f"base scores {n_eval}")

    print("ingest_soup_run self-check ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. ``--self-check``, explicit snapshot paths, or discovery."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "snapshots",
        nargs="*",
        help="soup_run.json paths; none given = discover configured arms missing locally",
    )
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()

    from consolidate_results import _studies
    from soup_cli.experiment.tracker import ExperimentTracker

    paths = [Path(p) for p in args.snapshots]
    tracker = ExperimentTracker()
    if not paths:
        paths = pending_snapshots(tracker, _studies())
        if not paths:
            print("nothing pending: every configured resident arm has a local runs row")
            return 0
        print(f"pending: {[str(path) for path in paths]}")
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"no such snapshot: {path}")
    _backup_db(tracker)
    for path in paths:
        snap = json.loads(path.read_text())
        counts = ingest_snapshot(tracker, snap)
        if counts:
            run_id = snap_run_id(snap)
            n = tracker._get_conn().execute(
                "SELECT COUNT(*) FROM metrics WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            print(f"{path}: {json.dumps(counts)} — {run_id} now has {n} metric rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())