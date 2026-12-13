# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenPitch: football video tools for amateur coaches."""

import re
from importlib.metadata import PackageNotFoundError, version


def calendar_version(text: str) -> str:
    """``text`` with the month zero-padded: versions are ``YYYY.0M.P`` (docs/decisions/
    0034), and PEP 440 metadata drops the zero (``2027.1.0``). Other versions unchanged."""
    m = re.fullmatch(r"(\d{4})\.(\d{1,2})(\..*)?", text)
    if m is None:
        return text
    return f"{m[1]}.{int(m[2]):02d}{m[3] or ''}"


try:
    __version__ = calendar_version(version("openpitch"))
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"
