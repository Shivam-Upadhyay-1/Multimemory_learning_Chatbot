"""Train the representation adapter (learned query adapter) on the real store and print whether it was switched on.

    python scripts/train_representation.py            # train; activates only if it beats the base embedding
    python scripts/train_representation.py --dry-run  # measure only, change nothing
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.service import MemoryService  # noqa: E402

if __name__ == "__main__":
    svc = MemoryService(start_worker=False)
    try:
        print(json.dumps(svc.repr.train(dry_run="--dry-run" in sys.argv), indent=2))
    finally:
        svc.close()
