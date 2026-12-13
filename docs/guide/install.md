# Installing OpenPitch

The coach build is OpenPitch Studio and the `openpitch` command in one program folder,
without Python or anything else to install first. It runs on laptops without a capable
GPU: detection is not in it, and Studio opens the results that were made elsewhere
(data packs). Decision 0033 records how it is built.

## Windows
Download one of these from a release, or from the latest run of the Build workflow on
GitHub (Actions, Build, the run, Artifacts):

- `OpenPitch-<version>-windows-x64-setup.exe`: the installer. It installs for your user
  only, so it needs no administrator rights. It adds OpenPitch Studio to the Start menu,
  and an "OpenPitch command prompt" where `openpitch` works.
- `OpenPitch-<version>-windows-x64.zip`: the same program folder. Unpack it anywhere, for
  example where installing is not allowed, and start `OpenPitch Studio.exe` in it.

The builds are not signed yet. Windows SmartScreen says "Windows protected your PC" the
first time: click **More info**, then **Run anyway**. If the download was a zip, you may
need to unblock it first: right-click it, Properties, tick **Unblock**, OK.

A new version installs over the old one. Uninstall it under Settings, Apps.

## Checking that it works
Start Studio and open a video. For a panorama, its `.stitch.json` goes next to it, or
the video is a clip or recode of one. The virtual camera (V) and the overview (Shift+V)
should then be available.

Studio can also check itself. In the OpenPitch command prompt:

```bat
start /wait "" "OpenPitch Studio" --self-test %TEMP%\openpitch-test
type %TEMP%\openpitch-test\selftest.log
```

Studio opens briefly, writes a small panorama, shows it through the virtual camera and
the overview, runs a worker process, and closes. `selftest.log` ends with "self-test
passed", or says what went wrong. That log is what to send when Studio does not work on
a laptop. The installer puts the program in `%LOCALAPPDATA%\Programs\OpenPitch`.

## Building
The build is made by `.github/workflows/build.yml` on a Windows runner, for version
tags and on demand (Actions, Build, Run workflow). A tag's build becomes a draft
release. To build by hand, on the system the build is for:

```sh
uv sync --extra studio --extra cv --group build
uv run python packaging/build.py --self-test
iscc /DAppVersion=<version> packaging\windows\openpitch.iss   # Windows installer
```

`packaging/build.py` runs PyInstaller with `packaging/openpitch.spec` into
`dist/OpenPitch/`, adds the licences of everything bundled (`licenses/`), tests the
result with `--self-test` and zips the folder. The version is the package version in
`pyproject.toml`, a calendar version `YYYY.0M.P` (decision 0034). To release, set it
(e.g. `2026.12.0`, without `.dev0`), commit, and tag `v2026.12.0`. Then set main to the
next version with `.dev0`. A module that the build misses shows up in the self-test,
and is added to the spec's hidden imports.
