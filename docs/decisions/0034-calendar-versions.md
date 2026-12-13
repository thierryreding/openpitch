# 0034: Versions are calendar versions, YYYY.0M.P

- Status: accepted
- Date: 2026-12-13

## Context
Coach builds (0033) need a version a coach can read: on the download, in the installer,
in Studio. Until now the package said `0.1.0.dev0` and nothing was released. OpenPitch is
an application, not a library others build on. A semantic version would promise an API
nobody depends on, and a coach can't tell from `0.4.2` how old their build is.

## Decision
- **The version is `YYYY.0M.P`:** the year and the zero-padded month of the release, and
  `P` counting the releases within that month, from 0. The first release of December
  2026 is `2026.12.0`, a second one that month `2026.12.1`, the first of January 2027
  `2027.01.0`.
- **A release is a tag `vYYYY.0M.P`** on main, whose `pyproject.toml` says that version.
  The Build workflow turns the tag into a draft release with the coach builds (0033).
- **Between releases** main says the next version with `.dev0` (PEP 440), e.g.
  `2026.12.0.dev0`. Whoever tags a release sets the real version first; if the month
  has changed, the version follows the month of the tag.
- **The month keeps its zero.** PEP 440 drops leading zeros, so Python's metadata stores
  `2027.1.0`. `openpitch.__version__` restores `2027.01.0`, and so do the file names of
  the builds and the installer. Both forms compare and sort the same.
- File formats are not versioned by this number: each JSONL record and data pack keeps
  its own schema version (docs/design/schema.md).

## Consequences
- The version says when a build was made, and a newer version is always newer.
- No release says anything about compatibility. Release notes do, and file schema
  versions guard the data.
- Releases need no planning of version numbers: tag in the month you release.
