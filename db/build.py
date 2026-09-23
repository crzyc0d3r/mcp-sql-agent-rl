#!/usr/bin/env python3
"""Create and populate the demo company database.

Idempotent: running it again rebuilds ``company.db`` from scratch, so the
training loop always starts from identical data and runs are comparable.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "company.db"
SCHEMA = HERE / "schema.sql"

DEPARTMENTS = [
    (1, "Engineering", "Berlin", 4_200_000),
    (2, "Sales", "Chicago", 1_800_000),
    (3, "Research", "Berlin", 2_600_000),
    (4, "Support", "Lisbon", 900_000),
    (5, "Facilities", "Lisbon", 300_000),  # deliberately has no employees
]

EMPLOYEES = [
    (1, "Ada Okafor", 1, "Staff Engineer", 178_000, "2019-03-04"),
    (2, "Bo Lindqvist", 1, "Engineer", 131_000, "2021-07-19"),
    (3, "Chen Wei", 1, "Engineering Manager", 195_000, "2018-01-22"),
    (4, "Dara Silva", 2, "Account Executive", 112_000, "2022-02-14"),
    (5, "Emre Yilmaz", 2, "Sales Director", 168_000, "2017-11-02"),
    (6, "Fatima Haddad", 3, "Research Scientist", 186_000, "2020-06-30"),
    (7, "Gita Rao", 3, "Research Lead", 204_000, "2016-09-12"),
    (8, "Hugo Martins", 4, "Support Engineer", 88_000, "2023-04-03"),
    (9, "Ines Duarte", 4, "Support Lead", 104_000, "2021-10-25"),
    (10, "Jonas Berg", 1, "Engineer", 126_000, "2023-08-16"),
]

PROJECTS = [
    (1, "Ledger Rewrite", 1, 3, 1_400_000, "active"),
    (2, "Mobile Client", 1, 1, 620_000, "active"),
    (3, "Pipeline Migration", 1, None, 240_000, "active"),  # no lead: the LEFT JOIN case
    (4, "Enterprise Rollout", 2, 5, 780_000, "active"),
    (5, "Protein Folding Study", 3, 7, 1_950_000, "active"),
    (6, "Materials Survey", 3, 6, 410_000, "done"),
    (7, "Helpdesk Revamp", 4, 9, 150_000, "active"),
    (8, "Sales Data Cleanup", 2, 4, 95_000, "paused"),
]


def build(path: Path = DB_PATH) -> Path:
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SCHEMA.read_text(encoding="utf-8"))
        connection.executemany("INSERT INTO departments VALUES (?,?,?,?)", DEPARTMENTS)
        connection.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?)", EMPLOYEES)
        connection.executemany("INSERT INTO projects VALUES (?,?,?,?,?,?)", PROJECTS)
        connection.commit()
    finally:
        connection.close()
    return path


if __name__ == "__main__":
    print(f"built {build()}")
