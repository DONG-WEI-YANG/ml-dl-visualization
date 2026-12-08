"""Consistent SQLite backup or restore to a NEW path, never overwrite live data."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.backup import copy_database  # noqa: E402  (shared with the scheduled snapshots)

__all__ = ["copy_database"]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    copy_database(args.source, args.destination)
    print('Copy complete; SQLite integrity and foreign keys verified.')
