# EN: List of the detected text tracks. It shares row indices with the timeline, so selecting
# in one place selects in both.
# VI: Danh sách các dòng chữ tìm được. Dùng chung chỉ số với thanh thời gian nên chọn ở một
# nơi thì cả hai cùng chọn.
"""Review OCR tracks by stable source index, shared with the timeline."""
from PySide6.QtCore import QAbstractListModel, QModelIndex, Signal, Qt
from PySide6.QtWidgets import QSizePolicy

from src.desktop.ui.component.quick import QuickSurface


class TrackRows(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []
        self.order = []
        self.positions = {}
        self.selected = set()

    def roleNames(self):
        return {257: b"stamp", 258: b"caption", 259: b"decision", 260: b"detail", 261: b"chosen"}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def data(self, index, role):
        if not index.isValid() or index.row() >= len(self.order):
            return None
        row = self.order[index.row()]
        if role == 261:
            return row in self.selected
        if 257 <= role <= 260:
            return self.rows[row][role - 257]

    def reset_rows(self, rows):
        self.beginResetModel()
        self.selected.clear()
        self.rows = rows
        self.order = list(range(len(rows)))
        self.positions = {i: i for i in self.order}
        self.endResetModel()

    def show_rows(self, order):
        if order == self.order:
            return
        self.beginResetModel()
        self.order = order
        self.positions = {source: i for i, source in enumerate(order)}
        self.endResetModel()

    def update_row(self, row, values):
        if row == len(self.rows):
            pos = len(self.order)
            self.beginInsertRows(QModelIndex(), pos, pos)
            self.order.append(row)
            self.positions[row] = pos
            self.rows.append(values)
            self.endInsertRows()
        else:
            self.rows[row] = values
            if row in self.positions:
                index = self.index(self.positions[row])
                self.dataChanged.emit(index, index, [257, 258, 259, 260])


class TrackList(QuickSurface):
    itemSelectionChanged = Signal()
    seek = Signal(int)
    decide = Signal(str)

    def __init__(self, parent, actions):
        super().__init__("editor/Tracks.qml", parent)
        self.setMinimumHeight(176)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.model = TrackRows(self)
        self.anchor = -1
        self.actions = list(actions)
        self.scene.setProperty("actions", list(actions.values()))
        self.scene.setProperty("tracks", self.model)
        self.scene.pick.connect(self._pick)
        self.scene.change.connect(self._change)
        self.scene.chooseAll.connect(self.selectAll)
        self.scene.quickAction.connect(self._quick_action)

    def _quick_action(self, index):
        if self.isEnabled() and self.model.selected and index in (0, 1, 3):
            self.decide.emit(self.actions[index])

    def load(self, rows):
        self.anchor = -1
        self.model.reset_rows(rows)
        self.scene.setProperty("cursorRow", -1)

    def selectAll(self):
        self.select_rows(self.model.order)

    def select_rows(self, indices, cursor=None):
        rows = {i for i in indices if i in self.model.positions}
        changed = self.model.selected ^ rows
        self.model.selected = rows
        if cursor is None:
            cursor = self.anchor = min(rows, default=-1)
        self.scene.setProperty("cursorRow", self.model.positions.get(cursor, -1))
        if changed:
            affected = [self.model.positions[r] for r in changed if r in self.model.positions]
            if affected:
                self.model.dataChanged.emit(self.model.index(min(affected)), self.model.index(max(affected)), [261])
            self.itemSelectionChanged.emit()

    def _pick(self, position, toggle, extend, jump):
        if not self.isEnabled() or not 0 <= position < len(self.model.order):
            return
        row = self.model.order[position]
        if extend and self.anchor in self.model.positions:
            start, end = sorted((position, self.model.positions[self.anchor]))
            rows = self.model.order[start:end+1]
        else:
            self.anchor = row
            rows = self.model.selected ^ {row} if toggle else {row}
        self.select_rows(rows, row)
        if jump and not (toggle or extend):
            self.seek.emit(row)

    def _change(self, row, index):
        if self.isEnabled() and 0 <= row < len(self.model.order) and 0 <= index < len(self.actions):
            self.select_rows([self.model.order[row]])
            self.decide.emit(self.actions[index])
