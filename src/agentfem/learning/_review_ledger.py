# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One durable per-controller allowance. No transaction spans a solve."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from ..provenance import content_fingerprint


def _limit(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Use a nonnegative integer review allowance.")
    return value


def _digest(db, identity, calls, used):
    # Small local control records only. No field arrays, project files or logs.
    rows = db.execute(
        "SELECT job,target,receipt,publication FROM reviews ORDER BY job"
    ).fetchall()
    if type(used) is not int or not len(rows) == used <= calls:
        raise ValueError("AFM-REVIEW-LEDGER: inconsistent reservation count.")
    return content_fingerprint([identity, calls, used, rows])


def _seal(db, identity, calls, used):
    digest = _digest(db, identity, calls, used)
    db.execute("UPDATE budget SET used=?, digest=? WHERE id=1", (used, digest))


class _ReviewLedger:
    """Each physical reservation is permanent, even on unknown exit or failure."""

    @staticmethod
    def create(path, limit):
        _limit(limit)
        path = Path(path).absolute()
        identity = uuid4().hex
        # Never repair a partial ledger in place, or follow a dangling symlink.
        with path.open("xb"):
            pass
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("PRAGMA user_version=1")
            db.execute(
                "CREATE TABLE budget (id INTEGER PRIMARY KEY, calls INTEGER NOT NULL,"
                "identity TEXT NOT NULL, used INTEGER NOT NULL, digest TEXT NOT NULL)"
            )
            db.execute("INSERT INTO budget VALUES (1,?,?,0,'')", (limit, identity))
            db.execute(
                "CREATE TABLE reviews (job TEXT PRIMARY KEY NOT NULL, target TEXT NOT NULL,"
                "receipt TEXT, publication TEXT)"
            )
            _seal(db, identity, limit, 0)
        return identity

    def __init__(self, path, limit, expected):
        self.path = Path(path).resolve(strict=True)
        self.limit = _limit(limit)
        if not self.path.is_file():
            raise ValueError("AFM-REVIEW-LEDGER: expected a local ledger file.")
        with self._transaction() as db:
            self.identity, _ = self._state(db)
        if expected is not None and self.identity != expected:
            raise ValueError("AFM-REVIEW-LEDGER: unexpected controller identity.")

    @contextmanager
    def _transaction(self, *, write=False):
        mode = "rw" if write else "ro"
        try:
            with (
                closing(
                    sqlite3.connect(self.path.as_uri() + "?mode=" + mode, uri=True)
                ) as db,
                db,
            ):
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        except sqlite3.Error as exc:
            raise ValueError(
                "AFM-REVIEW-LEDGER: cannot verify local ledger; check storage and locks."
            ) from exc

    def _state(self, db):
        (version,) = db.execute("PRAGMA user_version").fetchone()
        if version == 0:
            # Pre-release archives had no controller identity. They are not
            # authority for any new claim, recovery or publication.
            if db.execute("SELECT * FROM budget LIMIT 2").fetchall() != [
                (1, self.limit)
            ]:
                raise ValueError("AFM-REVIEW-LEDGER: incompatible legacy allowance.")
            (used,) = db.execute("SELECT COUNT(*) FROM reviews").fetchone()
            if used > self.limit:
                raise ValueError("AFM-REVIEW-LEDGER: invalid legacy count.")
            return None, used
        if version != 1:
            raise ValueError("AFM-REVIEW-LEDGER: unknown version.")
        header = db.execute(
            "SELECT id,calls,identity,used,digest FROM budget LIMIT 2"
        ).fetchall()
        if len(header) != 1 or header[0][:2] != (1, self.limit):
            raise ValueError("AFM-REVIEW-LEDGER: differs from original allowance.")
        _, _, identity, used, digest = header[0]
        if (
            not isinstance(identity, str)
            or not identity
            or digest != _digest(db, identity, self.limit, used)
        ):
            raise ValueError("AFM-REVIEW-LEDGER: inconsistent controller records.")
        return identity, used

    def _checked(self, db, *, write=False):
        identity, used = self._state(db)
        if identity != self.identity:
            raise ValueError("AFM-REVIEW-LEDGER: controller identity changed.")
        if write and identity is None:
            raise PermissionError(
                "AFM-REVIEW-LEDGER: legacy archive is inspection only."
            )
        return used

    def summary(self):
        """Read one coherent budget snapshot, without target or project access."""
        with self._transaction() as db:
            used = self._checked(db)
            rows = db.execute(
                "SELECT job, receipt IS NOT NULL, publication IS NOT NULL "
                "FROM reviews ORDER BY job"
            )
            jobs = {}
            for key, received, published in rows:
                if published and not received:
                    raise ValueError("AFM-REVIEW-LEDGER: publication without receipt.")
                jobs[key] = (
                    "published" if published else "receipt" if received else "reserved"
                )
            return {
                "schema": "agentfem.review-allowance.v1",
                "ledger_id": self.identity,
                "inspection_only": self.identity is None,
                "limit": self.limit,
                "reserved": used,
                "remaining": self.limit - used if self.identity is not None else 0,
                "jobs": jobs,
            }

    @property
    def remaining(self):
        with self._transaction() as db:
            used = self._checked(db)
            return self.limit - used if self.identity is not None else 0

    def claim(self, key, target, *, authorize):
        """Only the transaction inserting a new reservation can launch a job."""
        if type(authorize) is not bool:
            raise TypeError("Explicit boolean authorization required.")
        with self._transaction(write=True) as db:
            used = self._checked(db, write=True)
            found = db.execute(
                "SELECT target FROM reviews WHERE job=?", (key,)
            ).fetchone()
            if found is not None:
                if found != (target,):
                    raise ValueError("Review was reserved on another target.")
                return False
            if not authorize:
                raise PermissionError("Review requires explicit authorization.")
            if used == self.limit:
                raise PermissionError("Review budget exhausted.")
            db.execute("INSERT INTO reviews(job, target) VALUES (?, ?)", (key, target))
            _seal(db, self.identity, self.limit, used + 1)
            return True

    def read(self, key):
        with self._transaction() as db:
            self._checked(db)
            row = db.execute(
                "SELECT receipt, publication FROM reviews WHERE job=?", (key,)
            ).fetchone()
            if not row:
                raise KeyError("No such review reservation.")
            return tuple(json.loads(item) if item is not None else None for item in row)

    def retain(self, key, *, receipt=None, publication=None):
        if (receipt is None) == (publication is None):
            raise ValueError("Record one review transition.")
        field = "receipt" if receipt is not None else "publication"
        data = json.dumps(
            receipt if receipt is not None else publication,
            sort_keys=True,
            allow_nan=False,
        )
        with self._transaction(write=True) as db:
            used = self._checked(db, write=True)
            changed = db.execute(
                f"UPDATE reviews SET {field}=? WHERE job=? "
                f"AND ({field} IS NULL OR {field}=?) "
                "AND (?='receipt' OR receipt IS NOT NULL)",
                (data, key, data, field),
            )
            if changed.rowcount != 1:
                raise ValueError("Unknown review or conflicting receipt.")
            _seal(db, self.identity, self.limit, used)
