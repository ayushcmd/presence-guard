"""Total time per problem, from logs/events.csv."""
import csv
from collections import defaultdict
from pathlib import Path

LOG_FILE = Path("logs") / "events.csv"


def main():
    if not LOG_FILE.exists():
        print("No events logged yet.")
        return
    totals = defaultdict(lambda: [0, 0.0])
    with LOG_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item = totals[(row["name"], row["event"])]
            item[0] += 1
            item[1] += float(row["seconds"])
    for (name, event), (count, seconds) in sorted(totals.items()):
        print(f"{name:20} {event:12} {count:3} times {seconds:8.1f} s")


if __name__ == "__main__":
    main()
