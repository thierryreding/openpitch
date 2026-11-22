# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for rclone in tests (CI has no rclone): ``copy SRC DST --files-from-raw
LIST`` to a local directory, with rclone's JSON log lines on stderr.

Supports --dry-run and --immutable, skips identical files, and ignores other options.
With FAKE_RCLONE_FAIL set, it fails like rclone does when a remote is not configured.
"""

import filecmp
import json
import os
import shutil
import sys
from pathlib import Path


def log(level, msg, **extra):
    print(json.dumps({"level": level, "msg": msg, **extra}), file=sys.stderr, flush=True)


def main():
    args = sys.argv[1:]
    if os.environ.get("FAKE_RCLONE_FAIL"):
        log("critical", "Failed to create file system: didn't find section in config file")
        return 1
    assert args[0] == "copy", args
    src, dst = Path(args[1]), Path(args[2])
    names = Path(args[args.index("--files-from-raw") + 1]).read_text().splitlines()
    dry_run, immutable = "--dry-run" in args, "--immutable" in args
    total = sum((src / n).stat().st_size for n in names)
    sent, failed = 0, False
    for name in names:
        source, target = src / name, dst / name
        if target.exists() and filecmp.cmp(source, target, shallow=False):
            continue
        if target.exists() and immutable:
            log(
                "error",
                "Source and destination exist but do not match: immutable file modified",
                object=name,
            )
            failed = True
            continue
        if not dry_run:
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        sent += source.stat().st_size
        log("notice", "stats", stats={"bytes": sent, "totalBytes": total})
    if failed:
        log("error", "Can't retry any of the errors - not attempting retries")
    log("notice", "stats", stats={"bytes": sent, "totalBytes": total})
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
