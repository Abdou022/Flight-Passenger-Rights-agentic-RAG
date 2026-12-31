"""Rebuild db/flights.db from scratch with synthetic data.

Usage (from the project root):  python db/seed.py

The airlines and airports are real (with real coordinates), but ALL FLIGHTS ARE
FICTIONAL. The random seed and the dates are fixed, so the rows never change.
"""
import math
import random
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).with_name("flights.db")
SCHEMA_PATH = Path(__file__).with_name("schema.sql")

SEED = 22  # chosen so that every useful case appears (see tests/test_db.py)
FIRST_DAY = datetime(2026, 10, 1)
FLIGHTS_PER_NUMBER = 4  # each flight number flies once in each 15-day period

# iata, name, country, is_eu_carrier, is_uk_carrier, ca_size
AIRLINES = [
    ("AF", "Air France", "France", 1, 0, "large"),
    ("LH", "Lufthansa", "Germany", 1, 0, "large"),
    ("FR", "Ryanair", "Ireland", 1, 0, None),
    ("BA", "British Airways", "United Kingdom", 0, 1, "large"),
    ("U2", "easyJet", "United Kingdom", 0, 1, None),
    ("AC", "Air Canada", "Canada", 0, 0, "large"),
    ("WS", "WestJet", "Canada", 0, 0, "large"),
    ("4N", "Air North", "Canada", 0, 0, "small"),
    ("DL", "Delta Air Lines", "United States", 0, 0, "large"),
    ("EK", "Emirates", "United Arab Emirates", 0, 0, None),
]

# iata, city, country, region, lat, lon
AIRPORTS = [
    ("CDG", "Paris", "France", "EU", 49.0097, 2.5479),
    ("NCE", "Nice", "France", "EU", 43.6584, 7.2159),
    ("FRA", "Frankfurt", "Germany", "EU", 50.0379, 8.5622),
    ("MAD", "Madrid", "Spain", "EU", 40.4983, -3.5676),
    ("DUB", "Dublin", "Ireland", "EU", 53.4213, -6.2701),
    ("FCO", "Rome", "Italy", "EU", 41.8003, 12.2389),
    ("ATH", "Athens", "Greece", "EU", 37.9364, 23.9445),
    ("AMS", "Amsterdam", "Netherlands", "EU", 52.3105, 4.7683),
    ("LHR", "London", "United Kingdom", "UK", 51.4700, -0.4543),
    ("LGW", "London", "United Kingdom", "UK", 51.1537, -0.1821),
    ("EDI", "Edinburgh", "United Kingdom", "UK", 55.9500, -3.3725),
    ("MAN", "Manchester", "United Kingdom", "UK", 53.3537, -2.2750),
    ("YYZ", "Toronto", "Canada", "CA", 43.6777, -79.6248),
    ("YUL", "Montreal", "Canada", "CA", 45.4706, -73.7408),
    ("YVR", "Vancouver", "Canada", "CA", 49.1967, -123.1815),
    ("YYC", "Calgary", "Canada", "CA", 51.1215, -114.0076),
    ("YXY", "Whitehorse", "Canada", "CA", 60.7096, -135.0674),
    ("JFK", "New York", "United States", "other", 40.6413, -73.7781),
    ("DXB", "Dubai", "United Arab Emirates", "other", 25.2532, 55.3657),
    ("CMN", "Casablanca", "Morocco", "other", 33.3675, -7.5898),
]

# airline, origin, destination (each route is flown in both directions)
ROUTES = [
    ("AF", "CDG", "NCE"), ("AF", "CDG", "YUL"), ("AF", "CDG", "CMN"),
    ("LH", "FRA", "MAD"), ("LH", "FRA", "ATH"), ("LH", "FRA", "YYZ"),
    ("FR", "DUB", "MAD"), ("FR", "DUB", "ATH"),
    ("BA", "LHR", "EDI"), ("BA", "LHR", "FCO"), ("BA", "LHR", "YVR"),
    ("U2", "LGW", "NCE"), ("U2", "LGW", "AMS"), ("U2", "MAN", "ATH"),
    ("AC", "YYZ", "YVR"), ("AC", "YYZ", "LHR"), ("AC", "YUL", "CDG"),
    ("WS", "YYC", "YYZ"), ("WS", "YYC", "LGW"),
    ("4N", "YXY", "YVR"), ("4N", "YXY", "YYC"),
    ("DL", "JFK", "AMS"), ("DL", "JFK", "YYZ"),
    ("EK", "DXB", "LHR"), ("EK", "DXB", "FRA"),
]

# A value repeated in a list is more likely to be picked
STATUSES = ["on_time"] * 9 + ["delayed"] * 7 + ["cancelled"] * 3 + ["denied_boarding"]
DELAY_RANGES = [(15, 179), (15, 179), (180, 359), (360, 539), (540, 720)]  # minutes
CAUSES = (["weather"] * 3 + ["atc_restriction"] * 2 + ["airport_strike", "security_alert"]
          + ["technical_fault"] * 3 + ["crew_shortage"] * 2 + ["it_failure"])


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    """Great-circle distance between two points (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return round(2 * 6371 * math.asin(math.sqrt(a)))


def randint(rng: random.Random, low: int, high: int) -> int:
    """Random integer, both ends included.

    Only rng.random() is guaranteed to give the same sequence in every Python version.
    """
    return low + int(rng.random() * (high - low + 1))


def pick(rng: random.Random, options: list):
    """Random element of a list."""
    return options[randint(rng, 0, len(options) - 1)]


def make_flights() -> list[tuple]:
    """Generate the rows of the flights table (without the id)."""
    rng = random.Random(SEED)
    airline_ids = {row[0]: i for i, row in enumerate(AIRLINES, start=1)}
    airport_ids = {row[0]: i for i, row in enumerate(AIRPORTS, start=1)}
    coordinates = {row[0]: row[4:] for row in AIRPORTS}

    flight_numbers = []
    for i, (airline, a, b) in enumerate(ROUTES):
        flight_numbers.append((f"{airline}{100 + 2 * i}", airline, a, b))
        flight_numbers.append((f"{airline}{101 + 2 * i}", airline, b, a))

    flights = []
    for flight_no, airline, origin, destination in flight_numbers:
        km = distance_km(*coordinates[origin], *coordinates[destination])
        duration = 30 + 5 * round(km / 800 * 60 / 5)  # 800 km/h, rounded to 5 minutes
        # 12:00 to 21:00 UTC is a plausible departure time in Europe and in Canada
        dep_minute = 5 * randint(rng, 12 * 12, 21 * 12)
        for period in range(FLIGHTS_PER_NUMBER):
            day = 15 * period + randint(rng, 0, 14)
            dep = FIRST_DAY + timedelta(days=day, minutes=dep_minute)
            arr = dep + timedelta(minutes=duration)

            status = pick(rng, STATUSES)
            delay = randint(rng, -10, 14)
            cause = None
            if status == "delayed":
                delay = randint(rng, *pick(rng, DELAY_RANGES))
            if status == "denied_boarding":
                cause = "overbooking"
            elif status != "on_time":
                cause = pick(rng, CAUSES)
            actual_arr = None if status == "cancelled" else str(arr + timedelta(minutes=delay))

            flights.append((flight_no, airline_ids[airline], airport_ids[origin],
                            airport_ids[destination], str(dep), str(arr), actual_arr,
                            status, cause, km))
    return flights


def build(path: Path = DB_PATH) -> dict[str, int]:
    """Delete and rebuild the database, check the foreign keys, return the row counts."""
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:  # one transaction
            conn.executemany(
                "INSERT INTO airlines (iata, name, country, is_eu_carrier, is_uk_carrier,"
                " ca_size) VALUES (?, ?, ?, ?, ?, ?)", AIRLINES)
            conn.executemany(
                "INSERT INTO airports (iata, city, country, region, lat, lon)"
                " VALUES (?, ?, ?, ?, ?, ?)", AIRPORTS)
            conn.executemany(
                "INSERT INTO flights (flight_no, airline_id, origin_id, destination_id,"
                " scheduled_dep, scheduled_arr, actual_arr, status, disruption_cause,"
                " distance_km) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", make_flights())
        broken = conn.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            raise RuntimeError(f"Broken foreign keys: {broken}")
        return {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("airlines", "airports", "flights")}


if __name__ == "__main__":
    for table, count in build().items():
        print(f"{table}: {count} rows")
    print(f"Foreign keys OK. Database: {DB_PATH}")
