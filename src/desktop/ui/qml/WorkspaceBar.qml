pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: bar
    property color ink
    property color muted
    property color accent
    property color surface
    property bool dark
    property string activeRoute: ""
    readonly property bool editing: activeRoute === "HomeSubInterface"
    signal activate(string route)
    implicitHeight: 32
    implicitWidth: 128

    Rectangle {
        anchors.fill: parent
        color: area.pressed ? Qt.alpha(bar.accent, .25)
             : area.containsMouse || bar.editing ? Qt.alpha(bar.accent, .15) : "transparent"
        radius: 7
        border.color: bar.accent
        border.width: activeFocus ? 1 : 0
        activeFocusOnTab: true
        Accessible.role: Accessible.Button
        Accessible.name: label.text + " (Ctrl+1)"
        Accessible.onPressAction: bar.activate("HomeSubInterface")
        Keys.onSpacePressed: bar.activate("HomeSubInterface")
        Keys.onReturnPressed: bar.activate("HomeSubInterface")
        Text {
            id: label
            anchors.centerIn: parent
            color: bar.editing ? bar.accent : bar.ink
            text: bar.editing ? "Dựng video" : "←  Về bàn dựng"
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }
        MouseArea {
            id: area
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: bar.activate("HomeSubInterface")
        }
    }
}
