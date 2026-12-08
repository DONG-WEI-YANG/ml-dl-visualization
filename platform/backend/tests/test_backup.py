"""Scheduled database snapshots: verified copies, retention, admin API."""
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import backup
from app.config import settings
from app.main import app

client = TestClient(app)


def _admin():
    resp = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    db = tmp_path / "live.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
    monkeypatch.setattr(settings, "database_path", db)
    monkeypatch.setattr(settings, "backup_dir", str(tmp_path / "backups"))
    return db


def _snap(kind, when):
    return backup.Snapshot(Path(f"app-{when:%Y%m%d-%H%M%S}-{kind}.db"), when, kind)


def test_snapshot_is_a_verified_copy_and_leaves_no_partial(tmp_db):
    snap = backup.take_snapshot("manual")
    assert snap.path.parent == tmp_db.parent / "backups"
    with sqlite3.connect(snap.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 100
    assert not list(snap.path.parent.glob("*.partial"))
    assert [s.path for s in backup.list_snapshots()] == [snap.path]


def test_snapshot_never_overwrites(tmp_db):
    t = datetime(2026, 12, 8, 3, 0, tzinfo=backup.TAIPEI)
    backup.take_snapshot("auto", now=t)
    with pytest.raises(FileExistsError):
        backup.take_snapshot("auto", now=t)


def test_retention_keeps_daily_then_weekly_and_manual_separately():
    start = datetime(2026, 12, 31, 3, 0, tzinfo=backup.TAIPEI)
    autos = [_snap("auto", start - timedelta(days=d)) for d in range(60)]     # 60 daily snapshots
    extra_same_day = _snap("auto", start - timedelta(hours=1))                 # older one on day 0
    manuals = [_snap("manual", start - timedelta(days=d, hours=2)) for d in range(5)]
    snaps = sorted(autos + [extra_same_day] + manuals, key=lambda s: s.taken_at, reverse=True)

    keep = backup.snapshots_to_keep(snaps, keep_daily=14, keep_weekly=8, keep_manual=3)

    kept_auto = sorted((s for s in snaps if s.path in keep and s.kind == "auto"), key=lambda s: s.taken_at)
    days = {s.taken_at.date() for s in kept_auto}
    assert all((start - timedelta(days=d)).date() in days for d in range(14))  # last 14 days
    assert extra_same_day.path not in keep                                    # one per day
    weeks = {s.taken_at.isocalendar()[:2] for s in kept_auto}
    assert len(weeks) == 8                                                    # 8 distinct weeks
    assert len(kept_auto) <= 14 + 8
    assert {s.path for s in manuals[:3]} <= keep and manuals[3].path not in keep


def test_prune_deletes_files_outside_retention(tmp_db, monkeypatch):
    monkeypatch.setattr(settings, "backup_keep_daily", 2)
    monkeypatch.setattr(settings, "backup_keep_weekly", 0)
    base = datetime(2026, 12, 8, 3, 0, tzinfo=backup.TAIPEI)
    for d in range(4):
        backup.take_snapshot("auto", now=base - timedelta(days=3 - d))
    names = [s.path.name for s in backup.list_snapshots()]
    assert names == ["app-20261208-030000-auto.db", "app-20261207-030000-auto.db"]
    assert backup.has_auto_snapshot_for(base.date())
    assert not backup.has_auto_snapshot_for((base - timedelta(days=3)).date())


def test_scheduler_is_off_outside_production(monkeypatch):
    monkeypatch.setattr(settings, "backup_enabled", None)
    monkeypatch.setattr(settings, "app_env", "test")
    assert backup.auto_backup_enabled() is False
    monkeypatch.setattr(settings, "app_env", "production")
    assert backup.auto_backup_enabled() is True
    monkeypatch.setattr(settings, "backup_enabled", False)
    assert backup.auto_backup_enabled() is False


def test_admin_backup_api(tmp_db):
    headers = _admin()
    assert client.get("/api/admin/backups").status_code in (401, 403)
    assert client.post("/api/admin/backups").status_code in (401, 403)

    created = client.post("/api/admin/backups", headers=headers)
    assert created.status_code == 201
    assert created.json()["kind"] == "manual"
    listing = client.get("/api/admin/backups", headers=headers).json()
    assert [s["name"] for s in listing["snapshots"]] == [created.json()["name"]]
    assert listing["retention"] == {"daily": 14, "weekly": 8, "manual": 10}
    assert listing["auto_enabled"] is False
