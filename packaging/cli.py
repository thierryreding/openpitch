# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point of the built ``openpitch`` command (packaging/openpitch.spec)."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from openpitch.cli import main

    sys.exit(main())
