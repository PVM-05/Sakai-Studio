pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: flow
    property var labels: []
    property var phases: []
    property bool vertical: false
    signal go(int step)
    implicitHeight: vertical ? labels.length * 31 : 34
    Repeater {
        model: flow.labels
        delegate: Button {
            id: step
            required property string modelData
            required property int index
            readonly property string phase: flow.phases[index] || "waiting"
            objectName: "step" + index
            x: flow.vertical ? 0 : index * flow.width / flow.labels.length
            y: flow.vertical ? index * 31 : 0
            width: flow.vertical ? flow.width : flow.width / flow.labels.length - 4
            height: flow.vertical ? 29 : 34
            focusPolicy: flow.vertical ? Qt.NoFocus : Qt.StrongFocus
            Accessible.name: modelData
            Accessible.description: phase === "current" ? "Đang thực hiện" : phase === "done" ? "Hoàn thành" : ""
            onClicked: if (!flow.vertical) flow.go(index)
            ToolTip.visible: hovered && label.truncated
            ToolTip.text: modelData
            background: Rectangle {
                radius: 6
                border.color: step.visualFocus ? flow.accent : "transparent"
                color: step.phase === "current" ? Qt.alpha(flow.accent, 0.18)
                     : step.hovered && !flow.vertical ? Qt.alpha(flow.ink, 0.08) : "transparent"
            }
            contentItem: Text {
                id: label
                text: (step.phase === "done" ? "✓" : step.phase === "error" ? "!" : step.index + 1) + "  " + step.modelData
                color: !step.enabled ? flow.muted : step.phase === "current" ? flow.accent :
                       step.phase === "done" ? (flow.dark ? "#79d8a2" : "#157349") :
                       step.phase === "error" ? (flow.dark ? "#ff9895" : "#a92c2c") : flow.ink
                font.pixelSize: 13
                font.weight: step.phase === "current" ? Font.DemiBold : Font.Normal
                horizontalAlignment: flow.vertical ? Text.AlignLeft : Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
            }
        }
    }
}
