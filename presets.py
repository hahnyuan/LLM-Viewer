"""Load offline presets in the same order for CLI, API and browser."""
import json
from datetime import date
from pathlib import Path


def load_presets(filename):
    """Sort by vendor, newest release first, then name for ties."""
    entries = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    seen = set()
    for entry in entries:
        key = entry["id"]
        if key in seen:
            raise ValueError(f"Duplicate preset ID: {key}")
        if not entry["vendor"].strip():
            raise ValueError(f"Missing vendor for {key}")
        released = entry["released"]
        # Validate calendar dates without inventing a day for month-only records.
        stamp = released + "-01" if len(released) == 7 else released
        if date.fromisoformat(stamp).isoformat() != stamp:
            raise ValueError(f"Invalid release date for {key}")
        seen.add(key)
    entries.sort(key=lambda row: (row["name"].casefold(), row["id"]))
    entries.sort(key=lambda row: row["released"], reverse=True)
    entries.sort(key=lambda row: row["vendor"].casefold())
    return {entry["id"]: entry for entry in entries}
