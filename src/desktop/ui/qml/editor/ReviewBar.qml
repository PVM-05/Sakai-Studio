pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: bar
    property int tab: 0
    property int total: 0
    property int pending: 0
    property int active: 0
    property bool canUndo: false
    signal filterRequested(int tab)
    signal undoRequested()
    signal settingsRequested()
    property bool settingsOpen: false
    Row {
        spacing: 3
        anchors.fill: parent
        Repeater {
            model: ["Tất cả " + bar.total, "Cần xem " + bar.pending, "Xử lý " + bar.active]
            Button {
                id: option
                required property string modelData
                required property int index
                readonly property bool current: bar.tab === index
                width: (bar.width - 76) * [0.30, 0.41, 0.29][index]
                height: bar.height
                text: modelData
                enabled: index === 0 || (index === 1 ? bar.pending > 0 : bar.active > 0)
                onClicked: bar.filterRequested(index)
                background: Rectangle {
                    radius: 5
                    color: Qt.alpha(bar.accent, option.current ? 0.19 : option.hovered ? 0.1 : 0)
                    border.color: option.visualFocus ? bar.accent : "transparent"
                }
                contentItem: Text {
                    text: option.text
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    font.pixelSize: 12
                    minimumPixelSize: 10
                    fontSizeMode: Text.HorizontalFit
                    elide: Text.ElideRight
                    font.weight: option.current ? Font.DemiBold : Font.Normal
                    color: option.current ? bar.accent : option.index === 1 && bar.pending ?
                           (bar.dark ? "#ffd093" : "#804400") : bar.muted
                }
            }
        }
        Button {
            id: settings
            width: 32
            height: bar.height
            Accessible.name: "Cài đặt quét"
            ToolTip.visible: hovered
            ToolTip.text: bar.settingsOpen ? "Thu gọn cài đặt" : "Cài đặt quét và phục hồi nền"
            onClicked: bar.settingsRequested()
            background: Rectangle {
                radius: 5
                color: Qt.alpha(bar.accent, bar.settingsOpen ? 0.22 : settings.hovered ? 0.14 : 0.06)
                border.color: settings.visualFocus ? bar.accent : "transparent"
            }
            contentItem: Text {
                text: "⚙"
                font.pixelSize: 17
                color: bar.settingsOpen ? bar.accent : bar.ink
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }
        Button {
            id: undo
            width: 32
            height: bar.height
            enabled: bar.canUndo
            Accessible.name: "Hoàn tác xử lý chữ"
            ToolTip.visible: hovered
            ToolTip.text: "Hoàn tác xử lý chữ"
            onClicked: bar.undoRequested()
            background: Rectangle {
                radius: 5
                color: Qt.alpha(bar.ink, undo.hovered ? 0.13 : 0.05)
                border.color: undo.visualFocus ? bar.accent : "transparent"
            }
            contentItem: Text {
                text: "↶"
                font.pixelSize: 21
                color: undo.enabled ? bar.ink : bar.muted
                opacity: undo.enabled ? 1 : 0.45
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }
    }
}
