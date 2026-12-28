# EN: Subtitle table that only draws the visible rows, so files with thousands of lines stay
# fast. Filtering hides rows but keeps their original order.
# VI: Bảng phụ đề chỉ vẽ các dòng đang thấy, nên tệp hàng nghìn câu vẫn nhanh. Bộ lọc chỉ ẩn
# dòng, không đổi thứ tự gốc.
"""Virtualized caption rows. Filters map visible rows to stable source indices."""
from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt, Signal, Slot
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QSizePolicy
from src.desktop.ui.component.quick import QuickSurface


class VisibleCaptions(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []
        self.positions = {}
        self.cells = QStandardItemModel(0, 4, self)
        self.cells.itemChanged.connect(self.changed)

    def roleNames(self):
        return {257: b"sourceRow", 258: b"number", 259: b"timing", 260: b"original",
                261: b"translation", 262: b"warning"}

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        source = self.rows[index.row()]
        if role == 257:
            return source
        if not 258 <= role <= 262:
            return None
        cell = self.cells.item(source, min(3, role - 258))
        if cell is None:
            return ""
        return cell.toolTip() if role == 262 else cell.text()

    def changed(self, cell):
        row = cell.row()
        if row in self.positions:
            idx = self.index(self.positions[row])
            self.dataChanged.emit(idx, idx, [258 + cell.column(), 262])
        self.parent().cellChanged.emit(row, cell.column())

    def show_rows(self, rows):
        if rows == self.rows:
            return
        self.beginResetModel()
        self.rows = rows
        self.positions = {row: i for i, row in enumerate(rows)}
        self.endResetModel()


class CaptionEditor(QuickSurface):
    cellChanged = Signal(int, int)

    def __init__(self, parent):
        super().__init__("workflow/Captions.qml", parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.model = VisibleCaptions(self)
        self.hidden = set()
        self.editing = False
        self._current = -1
        self.scene.setProperty("captions", self.model)
        self.scene.choose.connect(self.select)
        self.scene.edit.connect(self.edit)

    def setRowCount(self, count):
        self.model.show_rows([])
        self.hidden.clear()
        self._current = -1
        self.model.cells.setRowCount(count)

    def rowCount(self):
        return self.model.cells.rowCount()

    def item(self, row, column):
        return self.model.cells.item(row, column)

    def setItem(self, row, column, item):
        self.model.cells.setItem(row, column, item)

    def isRowHidden(self, row):
        return row in self.hidden

    def setRowHidden(self, row, hidden):
        if hidden:
            self.hidden.add(row)
        else:
            self.hidden.discard(row)

    def apply_filter(self):
        self.model.show_rows([r for r in range(self.rowCount()) if r not in self.hidden])
        self.scene.setProperty("selected", self.model.positions.get(self._current, -1))

    def currentRow(self):
        return self._current

    @Slot(int)
    def select(self, row):
        self._current = row
        self.scene.setProperty("selected", self.model.positions.get(row, -1))

    @Slot(int, str)
    def edit(self, row, text):
        if self.scene.property("writable") and 0 <= row < self.rowCount():
            item = self.item(row, 3)
            if item and item.text() != text:
                self.editing = True
                try:
                    item.setText(text)
                finally:
                    self.editing = False
