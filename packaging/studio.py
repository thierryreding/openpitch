# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point of the built OpenPitch Studio (packaging/openpitch.spec)."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()  # Studio's jobs start worker processes (spawn)
    from openpitch.studio import main

    sys.exit(main())
