# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch library dialog: every saved pitch, to edit, rename, duplicate, remove or
measure again on its map (docs/decisions/0021; ``openpitch.core.pitch.library``).

A pitch measured on a map keeps its picture and clicks, so Measure again on map opens
it as it was saved, to move a corner or fit a marking. Typing over a map pitch's length
or width makes it a given size; its map points stay.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from openpitch.core.pitch.library import (
    LibraryError,
    PitchEntry,
    edited,
    find_pitch,
    load_library,
    remove_pitch,
    save_pitch,
    update_pitch,
)
from openpitch.core.pitch.measure import MARKINGS
from openpitch.core.pitch.model import PitchDims
from openpitch.studio.pitchmap import MARKING_LABELS, MapMeasureDialog

COLUMNS = ["Name", "Size", "Source", "Fitted on the map", "Note"]


def _source(entry: PitchEntry) -> str:
    m = entry.measurement
    if entry.source == "map":
        return "map" + (f" (+-{m.length_error:.1f} m)" if m is not None else "")
    return "given" + (", map points kept" if m is not None and m.points else "")


class PitchLibraryDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pitch library")
        self.resize(1000, 560)
        self.entries: dict[str, PitchEntry] = {}
        #: Whether anything was saved, renamed or removed (the caller refreshes its list).
        self.changed = False

        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selected)
        left.addWidget(self.table, 1)
        row = QHBoxLayout()
        new = QPushButton("Measure new on map…")
        new.clicked.connect(self.measure_new)
        row.addWidget(new)
        row.addStretch(1)
        left.addLayout(row)
        layout.addLayout(left, 1)

        side = QVBoxLayout()
        form = QFormLayout()
        self.name = QLineEdit()
        form.addRow("Name", self.name)
        self.spins: dict[str, QDoubleSpinBox] = {}
        labels = {"length": "Length", "width": "Width", **MARKING_LABELS}
        for field in ["length", "width", *MARKINGS]:
            spin = QDoubleSpinBox()
            spin.setRange(0.1, 200.0 if field in ("length", "width") else 60.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setSuffix(" m")
            spin.setToolTip(
                MARKINGS.get(
                    field, "along the touchline" if field == "length" else "along the goal line"
                )
            )
            form.addRow(labels[field], spin)
            self.spins[field] = spin
        self.note = QLineEdit()
        form.addRow("Note", self.note)
        side.addLayout(form)
        self.message = QLabel()
        self.message.setWordWrap(True)
        side.addWidget(self.message)
        self.save_button = QPushButton("Save changes")
        self.save_button.clicked.connect(self.save_changes)
        self.again_button = QPushButton("Measure again on map…")
        self.again_button.clicked.connect(self.measure_again)
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(self.duplicate)
        self.remove_button = QPushButton("Remove…")
        self.remove_button.clicked.connect(self.remove)
        for button in (
            self.save_button,
            self.again_button,
            self.duplicate_button,
            self.remove_button,
        ):
            side.addWidget(button)
        side.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        side.addWidget(close)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(330)
        layout.addWidget(panel)
        self.refresh()

    # -- the list -------------------------------------------------------------------------

    def refresh(self, select: str | None = None) -> None:
        current = select or self.current_name()
        try:
            self.entries = load_library()
        except LibraryError as e:
            self.entries = {}
            self.message.setText(str(e))
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.entries))
        for i, entry in enumerate(self.entries.values()):
            d = entry.dims
            fitted = entry.measurement.markings if entry.measurement is not None else ()
            cells = [
                entry.name,
                f"{d.length:g} x {d.width:g} m",
                _source(entry),
                ", ".join(MARKING_LABELS[n].lower() for n in fitted if n in MARKING_LABELS),
                entry.note or "",
            ]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, entry.name)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        names = list(self.entries)
        row = next(
            (i for i, n in enumerate(names) if current and n.casefold() == current.casefold()),
            0 if names else -1,
        )
        if row >= 0:
            self.table.selectRow(row)
        self._selected()

    def current_name(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def current(self) -> PitchEntry | None:
        name = self.current_name()
        return self.entries.get(name) if name is not None else None

    def _selected(self) -> None:
        entry = self.current()
        for button in (self.save_button, self.duplicate_button, self.remove_button):
            button.setEnabled(entry is not None)
        m = entry.measurement if entry is not None else None
        self.again_button.setEnabled(m is not None and bool(m.points))
        self.again_button.setToolTip(
            "Open its map picture with its points and markings"
            if m is not None and m.points
            else "Only pitches measured on a map (and saved with their points) can be"
            " measured again"
        )
        if entry is None:
            return
        self.name.setText(entry.name)
        self.note.setText(entry.note or "")
        for field, spin in self.spins.items():
            spin.setValue(getattr(entry.dims, field))
        self.message.setText("")

    # -- editing --------------------------------------------------------------------------

    def _dims(self) -> PitchDims | None:
        try:
            return PitchDims(**{f: round(s.value(), 2) for f, s in self.spins.items()})
        except ValueError as e:
            errors = getattr(e, "errors", None)
            reason = errors()[0]["msg"] if callable(errors) else str(e)
            self.message.setText(reason.removeprefix("Value error, "))
            return None

    def save_changes(self) -> bool:
        """Save the edited size, markings, note and name of the selected pitch."""
        entry = self.current()
        dims = self._dims()
        if entry is None or dims is None:
            return False
        new = edited(entry, dims, name=self.name.text(), note=self.note.text().strip())
        try:
            update_pitch(entry.name, new)
        except LibraryError as e:
            self.message.setText(str(e))
            return False
        self.changed = True
        self.refresh(select=new.name)
        self.message.setText(f"Saved {new.name!r}.")
        return True

    def duplicate(self) -> str | None:
        entry = self.current()
        if entry is None:
            return None
        taken = {n.casefold() for n in self.entries}
        name, k = f"{entry.name} (copy)", 2
        while name.casefold() in taken:
            name, k = f"{entry.name} (copy {k})", k + 1
        save_pitch(entry.model_copy(update={"name": name}))
        self.changed = True
        self.refresh(select=name)
        return name

    def remove(self, confirm: bool = True) -> None:
        entry = self.current()
        if entry is None:
            return
        if confirm:
            answer = QMessageBox.question(
                self, "Pitch library", f"Remove {entry.name!r} from the library?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            remove_pitch(entry.name)
        except LibraryError as e:
            self.message.setText(str(e))
            return
        self.changed = True
        self.refresh()

    # -- maps -----------------------------------------------------------------------------

    def map_dialog(self, entry: PitchEntry | None = None) -> MapMeasureDialog:
        """The map dialog for ``entry`` (measure again) or a new pitch."""
        return MapMeasureDialog(self, entry=entry)

    def measure_again(self) -> None:
        entry = self.current()
        if entry is None:
            return
        self._run_map(self.map_dialog(entry))

    def measure_new(self) -> None:
        self._run_map(self.map_dialog())

    def _run_map(self, dialog: MapMeasureDialog) -> None:
        dialog.exec()
        if dialog.saved is not None:
            self.changed = True
            self.refresh(select=dialog.saved.name)

    def selected_entry(self) -> PitchEntry | None:
        """The selected pitch as saved (re-read, in case it changed)."""
        name = self.current_name()
        if name is None:
            return None
        try:
            return find_pitch(name)
        except LibraryError:
            return None
