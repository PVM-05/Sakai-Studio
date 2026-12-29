pragma ComponentBehavior: Bound
import QtQuick
StudioItem {
    id: shelf
    property int active: 0
    property bool ready: false
    property bool video: false
    Rectangle { anchors.fill: parent; color: shelf.surface }
    signal choose(int index)
    Row {
        anchors.fill: parent
        Repeater {
            model: ["Theo vùng", "Tách giọng", "Văn bản", "Quét chữ", "Việt hóa"]
            delegate: Rectangle {
                id: tool
                required property int index
                required property string modelData
                width: shelf.width / 5
                height: 52
                radius: 6
                color: Qt.alpha(shelf.accent, area.containsMouse ? .16 : shelf.ready && shelf.active === index ? .09 : 0)
                enabled: shelf.ready && (index === 0 || shelf.video)
                opacity: enabled ? 1 : .58
                activeFocusOnTab: enabled
                Accessible.role: Accessible.Button
                Accessible.name: modelData
                Accessible.onPressAction: shelf.choose(index)
                Keys.onReturnPressed: shelf.choose(index)
                border.color: activeFocus ? shelf.accent : "transparent"
                Column {
                    anchors.centerIn: parent
                    spacing: 3
                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: ["\uE7A8","\uE720","\uE8D2","\uE721","\uE8C1"][tool.index]
                        font.family: "Segoe MDL2 Assets"
                        font.pixelSize: 17
                        color: tool.enabled && tool.index === shelf.active ? shelf.accent : shelf.ink
                    }
                    Text {
                        text: tool.modelData
                        color: tool.enabled && tool.index === shelf.active ? shelf.accent : shelf.ink
                        font.pixelSize: shelf.width < 340 ? 11 : 12
                    }
                }
                MouseArea { id: area; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: shelf.choose(tool.index) }
            }
        }
    }
}
