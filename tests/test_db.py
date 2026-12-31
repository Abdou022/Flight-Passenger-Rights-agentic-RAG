"""The synthetic database: same rows at each rebuild, valid keys, useful cases present."""
import sqlite3
import sys
from contextlib import closing

import pytest

from agent import config

sys.path.insert(0, str(config.ROOT / "db"))
import seed  # noqa: E402

DELAY = "(strftime('%s', actual_arr) - strftime('%s', scheduled_arr)) / 60"
ROUTES = ("flights f JOIN airports o ON o.id = f.origin_id"
          " JOIN airports d ON d.id = f.destination_id")


@pytest.fixture
def conn(tmp_path):
    seed.build(tmp_path / "flights.db")
    with closing(sqlite3.connect(tmp_path / "flights.db")) as connection:
        yield connection


def test_seed_writes_where_the_agent_reads():
    assert seed.DB_PATH == config.DB_PATH


def test_rebuild_gives_the_same_rows(tmp_path):
    path = tmp_path / "flights.db"
    dumps = []
    for _ in range(2):  # the second build replaces an existing file
        counts = seed.build(path)
        with closing(sqlite3.connect(path)) as connection:
            dumps.append(list(connection.iterdump()))
    assert dumps[0] == dumps[1]
    assert counts == {"airlines": 10, "airports": 20, "flights": 200}


def test_foreign_keys(conn):
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    parents = [row[2] for row in conn.execute("PRAGMA foreign_key_list(flights)")]
    assert sorted(parents) == ["airlines", "airports", "airports"]


@pytest.mark.parametrize("change", [
    "UPDATE flights SET status = 'lost'",
    "UPDATE flights SET actual_arr = NULL WHERE status = 'delayed'",
    "UPDATE flights SET disruption_cause = NULL WHERE status = 'cancelled'",
    "UPDATE airports SET region = 'US'",
    "UPDATE airlines SET ca_size = 'medium'",
])
def test_check_constraints(conn, change):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(change)


def test_status_matches_the_delay(conn):
    """The meaning of each status, as written in schema.sql."""
    wrong = conn.execute(f"""SELECT COUNT(*) FROM flights WHERE
        (status IN ('on_time', 'denied_boarding') AND {DELAY} >= 15)
        OR (status = 'delayed' AND {DELAY} < 15)""").fetchone()[0]
    assert wrong == 0


def test_ca_size_is_set_only_for_airlines_flying_to_canada(conn):
    flying = conn.execute(f"SELECT DISTINCT airline_id FROM {ROUTES}"
                          " WHERE o.region = 'CA' OR d.region = 'CA'").fetchall()
    sized = conn.execute("SELECT id FROM airlines WHERE ca_size IS NOT NULL").fetchall()
    assert set(flying) == set(sized)


def test_useful_cases_exist(conn):
    # Within the EU, the UK and Canada: delays over 3 h and cancellations
    for region in ("EU", "UK", "CA"):
        for case in (f"{DELAY} >= 180", "status = 'cancelled'"):
            count = conn.execute(f"SELECT COUNT(*) FROM {ROUTES} WHERE o.region = ?"
                                 f" AND {case}", (region,)).fetchone()[0]
            assert count > 0, (region, case)
    # From the EU, in each distance band of the regulation: delays under and over 3 h
    for band in ("distance_km <= 1500", "distance_km > 1500 AND distance_km <= 3500",
                 "distance_km > 3500"):
        for case in (f"{DELAY} < 180", f"{DELAY} >= 180"):
            count = conn.execute(f"SELECT COUNT(*) FROM {ROUTES} WHERE o.region = 'EU'"
                                 f" AND status = 'delayed' AND {band} AND {case}").fetchone()[0]
            assert count > 0, (band, case)
    causes = conn.execute("SELECT COUNT(DISTINCT disruption_cause) FROM flights").fetchone()[0]
    assert causes == 8
