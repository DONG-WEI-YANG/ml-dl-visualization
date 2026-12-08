"""Scheduled, verified SQLite snapshots of the main database.

Snapshots are taken with the SQLite online backup API (consistent even while
the app writes, unlike copying the file), verified in a local temp dir, then
copied whole into the backup directory, which on HF is the mounted private
bucket. Only finished files get their final name, so a crash never leaves a
half-written ``.db`` that looks valid.

Retention for automatic snapshots: the newest per day for ``keep_daily``
days, plus the newest per ISO week for ``keep_weekly`` weeks. Manual
snapshots are kept separately (newest ``keep_manual``).
"""
import asyncio
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

TAIPEI = timezone(timedelta(hours=8))  # fixed offset: no tzdata needed in slim images
_NAME = re.compile(r"^app-(\d{8}-\d{6})-(auto|manual)\.db$")
_lock = threading.Lock()
_task: asyncio.Task | None = None


def copy_database(source: Path, destination: Path) -> None:
    """Consistent backup of ``source`` into a NEW file; never overwrites."""
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if source == destination:
        raise ValueError("Source and destination must differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of existing databases.
    with destination.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst)
                if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise RuntimeError("Backup integrity check failed")
                if dst.execute("PRAGMA foreign_key_check").fetchall():
                    raise RuntimeError("Backup foreign-key check failed")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Snapshot:
    path: Path
    taken_at: datetime  # Asia/Taipei
    kind: str  # "auto" | "manual"

    def as_dict(self) -> dict:
        return {
            "name": self.path.name,
            "kind": self.kind,
            "taken_at": self.taken_at.isoformat(timespec="seconds"),
            "size_bytes": self.path.stat().st_size,
        }


def backup_dir() -> Path:
    return Path(settings.backup_dir) if settings.backup_dir else Path(settings.database_path).parent / "backups"


def auto_backup_enabled() -> bool:
    if settings.backup_enabled is not None:
        return settings.backup_enabled
    return settings.app_env == "production"


def list_snapshots(directory: Path | None = None) -> list[Snapshot]:
    directory = directory or backup_dir()
    if not directory.is_dir():
        return []
    snaps = []
    for path in directory.iterdir():
        m = _NAME.match(path.name)
        if m and path.is_file():
            taken = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=TAIPEI)
            snaps.append(Snapshot(path, taken, m.group(2)))
    return sorted(snaps, key=lambda s: s.taken_at, reverse=True)


def snapshots_to_keep(snaps: list[Snapshot], keep_daily: int, keep_weekly: int, keep_manual: int) -> set[Path]:
    """Pure retention rule, separated from deletion so it can be tested."""
    keep: set[Path] = set()
    manual = [s for s in snaps if s.kind == "manual"]
    keep.update(s.path for s in manual[:keep_manual])

    days: set = set()
    weeks: set = set()
    for s in (s for s in snaps if s.kind == "auto"):  # newest first
        day = s.taken_at.date()
        week = s.taken_at.isocalendar()[:2]
        if day not in days and len(days) < keep_daily:
            days.add(day)
            keep.add(s.path)
        if week not in weeks and len(weeks) < keep_weekly:
            weeks.add(week)
            keep.add(s.path)
    return keep


def prune(directory: Path | None = None) -> list[str]:
    snaps = list_snapshots(directory)
    keep = snapshots_to_keep(snaps, settings.backup_keep_daily, settings.backup_keep_weekly, settings.backup_keep_manual)
    removed = []
    for s in snaps:
        if s.path not in keep:
            s.path.unlink(missing_ok=True)
            removed.append(s.path.name)
    return removed


def take_snapshot(kind: str = "auto", now: datetime | None = None) -> Snapshot:
    """Create one verified snapshot, then apply retention. Serialized by a lock."""
    if kind not in ("auto", "manual"):
        raise ValueError("kind must be auto or manual")
    source = Path(settings.database_path)
    directory = backup_dir()
    with _lock:
        now = (now or datetime.now(TAIPEI)).astimezone(TAIPEI)
        final = directory / f"app-{now:%Y%m%d-%H%M%S}-{kind}.db"
        if final.exists():
            raise FileExistsError(final.name)
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "snapshot.db"
            copy_database(source, local)          # consistent + verified, on local disk
            partial = directory / (final.name + ".partial")
            shutil.copyfile(local, partial)        # sequential write into the bucket
            os.replace(partial, final)             # only complete files get a .db name
        snap = Snapshot(final, now, kind)
        removed = prune(directory)
    logger.info("Database snapshot %s written (%d bytes); pruned %d", final.name, final.stat().st_size, len(removed))
    return snap


def has_auto_snapshot_for(day, directory: Path | None = None) -> bool:
    return any(s.kind == "auto" and s.taken_at.date() == day for s in list_snapshots(directory))


async def _daily_loop(check_every: float = 3600, first_delay: float = 90) -> None:
    """Hourly check; take today's (Taipei) snapshot if it doesn't exist yet.
    Checking instead of sleeping 24h means restarts never skip or double a day."""
    await asyncio.sleep(first_delay)
    while True:
        try:
            if not has_auto_snapshot_for(datetime.now(TAIPEI).date()):
                await asyncio.to_thread(take_snapshot, "auto")
        except Exception:
            logger.exception("Scheduled database snapshot failed")
        await asyncio.sleep(check_every)


def start_scheduler() -> None:
    global _task
    if not auto_backup_enabled():
        logger.info("Automatic database snapshots disabled (APP_ENV=%s)", settings.app_env)
        return
    if _task is None or _task.done():
        _task = asyncio.create_task(_daily_loop())
        logger.info("Daily database snapshots enabled -> %s", backup_dir())


def stop_scheduler() -> None:
    global _task
    if _task and not _task.done():
        _task.cancel()
    _task = None
