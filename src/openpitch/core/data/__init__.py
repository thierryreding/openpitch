# SPDX-License-Identifier: GPL-3.0-or-later
"""Tidying up the files of videos (docs/decisions/0018, docs/design/data.md).

- ``compact``: rewrite a user file (annotations, labels) to its current state.
- ``status``: every file of a video, next to it and in the data directory or cache.
- ``tidy``: move data-directory copies back next to their videos, and delete machine
  output that is no longer needed.

Nothing here runs by itself: every change is a person's request.
"""
