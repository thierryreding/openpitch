# SPDX-License-Identifier: GPL-3.0-or-later
"""Compacting annotations and labels files (docs/decisions/0018): the loaded state
before and after must be equal, on generated histories."""

import random
import shutil

import pytest

from openpitch.core.data.compact import (
    CompactError,
    compact,
    file_kind,
    loaded_state,
    plan,
)
from openpitch.core.schema.annotations import (
    Annotations,
    Delete,
    Event,
    Generator,
    VideoRef,
    View,
    auto_id,
)
from openpitch.core.schema.labels import Label, Labels

VIDEO = VideoRef(content_hash="opfp1:" + "cd" * 32, path_hint="game.mp4", time_base="1/1000")
STAGE = "whistles"


def _suggestions(rng: random.Random, run: int) -> list[Event]:
    out = []
    for _ in range(rng.randint(1, 5)):
        start = rng.randrange(0, 50) * 1000
        end = start + rng.randint(1, 20) * 1000
        out.append(
            Event(
                id=auto_id(VIDEO.content_hash, STAGE, "period", start, end),
                event_type="period",
                pts_start=start,
                pts_end=end,
                source="auto",
                status="suggested",
                generator=Generator(stage=STAGE, params=f"run{run % 2}"),
                confidence=rng.random(),
            )
        )
    # Ids are unique per moment; a run never suggests one twice.
    return list({e.id: e for e in out}.values())


def _area(rng: random.Random) -> list[tuple[float, float]]:
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(rng.randint(3, 6))]


def _annotations_history(path, seed: int, steps: int = 80) -> list[list[Event]]:
    rng = random.Random(seed)
    a = Annotations.open(path, VIDEO)
    runs = []
    for step in range(steps):
        live = a.events
        choice = rng.random()
        if choice < 0.2:
            start = rng.randrange(0, 60) * 1000
            a.put(Event(pts_start=start, pts_end=start + 500, title=f"clip {step}"))
        elif choice < 0.35 and live:  # move a clip, or adjust a suggestion (confirms it)
            e = rng.choice(live)
            if e.is_span:
                moved = {"pts_start": e.pts_start + 10, "pts_end": e.pts_end + 10}
            else:
                moved = {"pts": e.pts + 10}
            status = "confirmed" if e.source == "auto" else None
            a.put(e.model_copy(update={**moved, "status": status}))
        elif choice < 0.45 and live:  # delete: a clip goes, a suggestion is rejected
            suggested = [e for e in live if e.source == "auto"]
            pool = suggested if suggested and rng.random() < 0.7 else live
            a.delete(rng.choice(pool).id)
        elif choice < 0.55:
            run = _suggestions(rng, step)
            runs.append(run)
            a.seed(run, STAGE)
        elif choice < 0.65 and any(e.suggested for e in live):
            a.confirm(rng.choice([e for e in live if e.suggested]).id)
        elif choice < 0.8:
            view_id = rng.choice(["main", "main", "twin"])
            a.put_view(View(id=view_id, area=_area(rng) if rng.random() < 0.8 else None))
        elif choice < 0.85 and a.views:  # a view deleted by a tombstone
            view_id = rng.choice(a.views).id
            a._append(Delete(id=view_id))
            a._views.pop(view_id)
        elif choice < 0.9 and a.rejected:  # a rejected suggestion brought back by hand
            old = rng.choice(list(a.rejected.values()))
            a.put(old.model_copy(update={"status": "confirmed"}))
        else:
            start = rng.randrange(0, 60) * 1000
            a.put(Event(pts=start, event_type="goal", note="n" * rng.randint(0, 3)))
    return runs


@pytest.mark.parametrize("seed", range(40))
def test_compacted_annotations_load_the_same(tmp_path, seed):
    path = tmp_path / "game.mp4.annotations.jsonl"
    runs = _annotations_history(path, seed)
    before = loaded_state(path)
    original = path.read_bytes()
    p = plan(path)
    result = compact(path)

    assert loaded_state(path) == before
    assert result.backup is not None and result.backup.read_bytes() == original
    assert result.after == len(p.keep) == len(path.read_text().splitlines())
    assert result.after <= result.before
    assert plan(path).history == 0
    assert not compact(path).changed  # compact already: left alone

    # A re-run of the generator does the same on the compacted file as on the original.
    copy = tmp_path / "original.jsonl"
    copy.write_bytes(original)
    for run in runs[-2:]:
        a, b = Annotations.load(path), Annotations.load(copy)
        assert a.seed(run, STAGE) == b.seed(run, STAGE)
        assert loaded_state(path)[1:] == loaded_state(copy)[1:]


@pytest.mark.parametrize("seed", range(20))
def test_compacted_labels_load_the_same(tmp_path, seed):
    rng = random.Random(seed)
    path = tmp_path / "game.mp4.labels.jsonl"
    labels = Labels.open(path, VIDEO)
    for _ in range(80):
        frame = rng.randrange(0, 15)
        choice = rng.random()
        x, y = rng.uniform(0, 100), rng.uniform(0, 100)
        if choice < 0.4:
            labels.set_ball(frame, frame * 33, (x, y, x + 8, y + 8))
        elif choice < 0.5:
            labels.set_ball(frame, frame * 33, None)
        elif choice < 0.65:
            labels.put(
                Label(
                    frame=frame,
                    pts=frame * 33,
                    cls="ball",
                    bbox=(x, y, x + 5, y + 5),
                    verdict="not",
                )
            )
        elif choice < 0.75 and labels.labels:
            labels.delete(rng.choice(labels.labels).id)
        elif choice < 0.85:
            labels.mark_done(frame, frame * 33, rng.sample(["ball", "person"], rng.randint(0, 2)))
        else:
            labels.undo_done(frame, frame * 33, "ball")
    before = loaded_state(path)
    result = compact(path, backup=False)
    assert loaded_state(path) == before
    assert result.backup is None
    assert not list(tmp_path.glob("*.bak"))


def test_compacting_drops_history_and_keeps_rejections(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    clip = a.put(Event(pts_start=0, pts_end=100))
    for shift in range(1, 4):  # moved three times
        a.put(clip.model_copy(update={"pts_start": shift, "pts_end": 100 + shift}))
    gone = a.put(Event(pts_start=500, pts_end=600))
    a.delete(gone.id)
    for _ in range(3):
        a.put_view(View(area=[(0, 0), (1, 0), (1, 1)]))
    rng = random.Random(1)
    first = _suggestions(rng, 0)
    a.seed(first, STAGE)
    a.seed(_suggestions(rng, 1), STAGE)  # replaces the first run's
    a.seed(first[:1], STAGE)  # brings the first back, replacing the second run's
    rejected = a.get(first[0].id)
    a.delete(rejected.id)

    result = compact(path)
    types = [line.split('"type":"')[1].split('"')[0] for line in path.read_text().splitlines()]
    assert types[0] == "header" and types.count("delete") == 1 and types.count("view") == 1
    assert result.before - result.after >= 8
    again = Annotations.load(path)
    assert rejected.id in again.rejected
    assert again.seed(first[:1], STAGE).kept_rejected == 1


def test_compacting_drops_a_torn_last_line_and_refuses_other_files(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    a.put(Event(pts_start=0, pts_end=100))
    with path.open("ab") as f:
        f.write(b'{"type":"event","pts_')
    assert plan(path).torn and plan(path).history == 0
    before = loaded_state(path)
    assert compact(path).changed
    assert loaded_state(path) == before and path.read_bytes().endswith(b"\n")

    other = tmp_path / "x.analysis.jsonl"
    other.write_text('{"type":"header","kind":"analysis"}\n')
    assert file_kind(other) is None
    with pytest.raises(CompactError):
        compact(other)


def test_a_second_backup_gets_its_own_name(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    clip = a.put(Event(pts_start=0, pts_end=100))
    a.put(clip.model_copy(update={"title": "x"}))
    first = compact(path).backup
    a = Annotations.load(path)
    a.put(clip.model_copy(update={"title": "y"}))
    second = compact(path).backup
    assert first != second and first.exists() and second.exists()
    assert second.name.endswith(".bak") and second.name != first.name


def test_studio_holding_the_file_reloads_after_compacting(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    held = Annotations.open(path, VIDEO)
    clip = held.put(Event(pts_start=0, pts_end=100))
    held.put(clip.model_copy(update={"title": "x"}))
    compact(path)
    assert held.changed_on_disk()
    later = held.put(Event(pts_start=200, pts_end=300))
    assert [e.id for e in Annotations.load(path).events] == [clip.id, later.id]
    bak = path.with_name(path.name + ".bak")
    assert len(bak.read_text().splitlines()) == 3  # the backup is not written to


def test_compacting_keeps_the_file_mode(tmp_path):
    src = tmp_path / "src.jsonl"
    a = Annotations.open(src, VIDEO)
    clip = a.put(Event(pts_start=0, pts_end=100))
    a.put(clip.model_copy(update={"title": "x"}))
    path = tmp_path / "game.mp4.annotations.jsonl"
    shutil.copy(src, path)
    path.chmod(0o444)
    compact(path)
    assert oct(path.stat().st_mode & 0o777) == "0o444"


def test_compact_command(tmp_path):
    from click.testing import CliRunner

    from openpitch.cli import main

    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    clip = a.put(Event(pts_start=0, pts_end=100))
    a.put(clip.model_copy(update={"title": "x"}))
    result = CliRunner().invoke(main, ["data", "compact", str(path)])
    assert result.exit_code == 0, result.output
    assert "3 -> 2 lines, old file kept as game.mp4.annotations.jsonl.bak" in result.output
    result = CliRunner().invoke(main, ["data", "compact", "--no-backup", str(path)])
    assert "compact already" in result.output
    other = tmp_path / "notes.txt"
    other.write_text("hello\n")
    result = CliRunner().invoke(main, ["data", "compact", str(other)])
    assert result.exit_code != 0 and "not an annotations or labels file" in result.output
