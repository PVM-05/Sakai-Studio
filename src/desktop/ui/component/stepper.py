# EN: Shows which step of a multi-step job is running.
# VI: Cho biết công việc nhiều bước đang ở bước nào.
"""QML progress for the automatic pipeline and interactive voice workflow."""
from PySide6.QtCore import Qt
from src.desktop.ui.component.quick import QuickSurface


class StepperWidget(QuickSurface):
    def __init__(self, steps, parent=None, *, interactive=False):
        super().__init__("workflow/Steps.qml", parent)
        self.steps = steps
        self.current_step = 0
        self.scene.setProperty("vertical", not interactive)
        self.scene.setProperty("labels", steps)
        self.setFixedHeight(round(self.scene.implicitHeight()))
        self.setFocusPolicy(Qt.StrongFocus if interactive else Qt.NoFocus)
        if interactive:
            self.buttons = [item for item in self.scene.childItems() if item.objectName().startswith("step")]
        else:
            self.setAttribute(Qt.WA_TransparentForMouseEvents)
            self.set_current_step(1)

    def set_current_step(self, step_index, status="running"):
        self.current_step = step_index
        current = "error" if status == "error" else "current"
        self.scene.setProperty("phases", [
            "done" if i < step_index else current if i == step_index else "waiting"
            for i in range(1, len(self.steps)+1)
        ])

    def set_error_step(self, step_index):
        self.set_current_step(step_index, "error")
