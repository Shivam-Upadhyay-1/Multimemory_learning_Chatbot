"""Run one offline consolidation ("sleep") cycle on the real memory store and print what it did.

    python scripts/sleep.py            # replay, dedupe, conflicts, episodes → facts / skills, decay, retrain
    python scripts/sleep.py --check    # only say whether a sleep is due (idle, interval, new memories)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.service import MemoryService  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    svc = MemoryService(start_worker=False)
    try:
        if args.check:
            print(svc.sleep_due())
            return
        rep = svc.sleep()
        print(json.dumps(rep.summary(), indent=2, default=str))
        for c in rep.consolidated:
            print(f"learned: {c['statement']}  <- {c['from']} ({c['action']}; {c['validation']})")
        for r in rep.rejected:
            print(f"rejected: {r['statement']} ({r['reason']})")
        for d in rep.duplicates:
            print(f"duplicate: {d['drop_tag']} archived, kept {d['keep_tag']}")
    finally:
        svc.close()


if __name__ == "__main__":
    main()
