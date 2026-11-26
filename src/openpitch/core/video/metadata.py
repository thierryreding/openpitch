# SPDX-License-Identifier: GPL-3.0-or-later
"""Recording metadata that derived files (clips, recodes, joins, panoramas) copy from
their source: when it was recorded and where.

FFmpeg's MP4 muxer with ``use_metadata_tags`` (needed for the provenance tag, 0010)
stores ``creation_time`` twice, in the movie header and as a key of its own, and
FFmpeg reads such a file back as ``"<time>;<time>"``. Copying that string as it is
would double it again with every step, so the time is parsed and written once.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping

#: Tags copied as they are.
PLACE_KEYS = ("location", "com.apple.quicktime.location.ISO6709")


def format_creation_time(when: _dt.datetime) -> str:
    """``creation_time`` as FFmpeg writes it (UTC, microseconds, ``Z``)."""
    if when.tzinfo is not None:
        when = when.astimezone(_dt.UTC)
    return when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def recording_tags(metadata: Mapping[str, str], offset_s: float = 0.0) -> dict[str, str]:
    """The tags to write on a file derived from one with ``metadata``: the place, and
    the creation time once, moved by ``offset_s`` (a clip starting later). A creation
    time that cannot be read is dropped."""
    from openpitch.core.audio import parse_creation_time

    tags = {key: metadata[key] for key in PLACE_KEYS if key in metadata}
    created = parse_creation_time(metadata.get("creation_time"))
    if created is not None:
        tags["creation_time"] = format_creation_time(created + _dt.timedelta(seconds=offset_s))
    return tags
