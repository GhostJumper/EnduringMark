"""Local secret key and SQLite database of issued watermarks."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .payload import new_id

PROJECT_ROOT = Path(os.environ.get("ENDURINGMARK_ROOT") or Path(__file__).resolve().parents[2])


def default_home() -> Path:
    home = os.environ.get("ENDURINGMARK_HOME") or os.environ.get("WATERMARK_HOME")
    return Path(home) if home else PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Record:
    image_id: int
    created_at: str
    source_name: str
    source_sha256: str
    recipient: str
    note: str
    width: int
    height: int
    settings: dict


_COLUMNS = "id, created_at, source_name, source_sha256, recipient, note, width, height, settings"


class Store:
    def __init__(self, home: Path | None = None):
        self.home = Path(home) if home else default_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "watermarks.db"
        self.key = self._load_key()
        with closing(self._connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, source_name TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL, recipient TEXT NOT NULL, note TEXT NOT NULL,
                    width INTEGER NOT NULL, height INTEGER NOT NULL, settings TEXT NOT NULL,
                    reference BLOB NOT NULL)"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30)

    def _load_key(self) -> bytes:
        path = self.home / "secret.key"
        try:
            with open(path, "x", encoding="ascii") as file:
                file.write(secrets.token_hex(32))
        except FileExistsError:
            pass
        else:
            if self.db_path.exists():
                path.unlink()
                raise RuntimeError(f"{path} is missing but the database exists. Restore the key from a backup.")
        key = bytes.fromhex(path.read_text("ascii").strip())
        if len(key) != 32:
            raise RuntimeError(f"{path} is damaged. Restore it from a backup.")
        return key

    def add(
        self, *, source_name: str, source_sha256: str, recipient: str, note: str,
        size: tuple[int, int], settings: dict, reference: bytes,
    ) -> int:
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as db, db:
            while True:
                image_id = new_id()
                try:
                    db.execute(
                        "INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (image_id, created, source_name, source_sha256, recipient, note, *size,
                         json.dumps(settings), reference),
                    )
                    return image_id
                except sqlite3.IntegrityError:
                    continue

    def remove(self, image_id: int) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM images WHERE id = ?", (image_id,)).rowcount == 1

    def ids(self) -> list[int]:
        with closing(self._connect()) as db:
            return [row[0] for row in db.execute("SELECT id FROM images")]

    def get(self, image_id: int) -> Record | None:
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT {_COLUMNS} FROM images WHERE id = ?", (image_id,)).fetchone()
        return Record(*row[:-1], json.loads(row[-1])) if row else None

    def list(self, limit: int = 100) -> list[Record]:
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT {_COLUMNS} FROM images ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [Record(*row[:-1], json.loads(row[-1])) for row in rows]

    def reference(self, image_id: int) -> bytes | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT reference FROM images WHERE id = ?", (image_id,)).fetchone()
        return row[0] if row else None

    def copies(self, source_sha256: str) -> list[int]:
        with closing(self._connect()) as db:
            return [row[0] for row in db.execute("SELECT id FROM images WHERE source_sha256 = ?", (source_sha256,))]

    def distinct_sources(self, limit: int) -> list[tuple[int, int, int]]:
        """One (id, width, height) per distinct source image, newest first."""
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT id, width, height FROM images GROUP BY source_sha256 "
                "ORDER BY MAX(created_at) DESC LIMIT ?", (limit,),
            ).fetchall()
