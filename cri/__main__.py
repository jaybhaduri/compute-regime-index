"""python -m cri backfill | update | build"""
import sys

from . import pipeline

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("backfill", "update", "build"):
        sys.exit(__doc__)
    getattr(pipeline, command)()
