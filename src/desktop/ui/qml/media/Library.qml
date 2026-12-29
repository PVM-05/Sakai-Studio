pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: library
    property var entries
    property int selected: -1
    property bool dragging: false
    property int destination: -1
    signal browse()
    signal dropClip(int row, int x, int y)
    signal choose(int row)
    signal options(int row, int x, int y)
    signal move(int source, int target)

    Rectangle { anchors.fill: parent; color: library.surface }
    Rectangle {
        anchors.fill: parent
        radius: 7
        color: library.dragging ? Qt.alpha(library.accent, 0.13) : "transparent"
        border.color: library.dragging ? library.accent : "transparent"
    }
    Rectangle {
        visible: clips.count === 0
        activeFocusOnTab: visible
        Accessible.role: Accessible.Button
        Accessible.name: "Nhập tư liệu"
        Accessible.onPressAction: library.browse()
        Keys.onReturnPressed: library.browse()
        Keys.onSpacePressed: library.browse()
        anchors.fill: parent
        anchors.margins: 5
        radius: 8
        color: Qt.alpha(library.accent, pick.containsMouse ? .14 : .055)
        border.color: activeFocus ? library.accent : Qt.alpha(library.accent, .26)
        Column {
            anchors.centerIn: parent
            spacing: 9
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 38; height: 38; radius: 12
                color: library.accent
                Text { anchors.centerIn: parent; text: "+"; color: library.surface; font.pixelSize: 26 }
            }
            Text { anchors.horizontalCenter: parent.horizontalCenter; text: "Nhập tư liệu"; font.bold: true; font.pixelSize: 15; color: library.ink }
            Text { text: "Kéo video hoặc ảnh vào đây"; font.pixelSize: 12; color: library.muted }
        }
        MouseArea { id: pick; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: library.browse() }
    }
    ListView {
        id: clips
        visible: count > 0
        anchors.fill: parent
        clip: true
        spacing: 4
        model: library.entries
        currentIndex: library.selected
        activeFocusOnTab: true
        keyNavigationEnabled: false
        Keys.onUpPressed: if (currentIndex > 0) library.choose(currentIndex - 1)
        Keys.onDownPressed: if (currentIndex + 1 < count) library.choose(currentIndex + 1)
        ScrollBar.vertical: ScrollBar {}
        delegate: Rectangle {
            id: tile
            required property int index
            required property string display
            required property string path
            required property string stateText
            required property string percent
            required property string thumbnail
            readonly property real start: width >= 202 ? 74 : 10
            required property color stateColor
            readonly property bool chosen: library.selected === index
            width: clips.width - 6
            height: 54
            radius: 7
            color: chosen ? Qt.alpha(library.accent, 0.14)
                          : hit.containsMouse ? Qt.alpha(library.ink, 0.07) : "transparent"
            border.color: library.destination === index ? library.accent : chosen ? Qt.alpha(library.accent, 0.55) : "transparent"
            Accessible.role: Accessible.ListItem
            Accessible.name: display + " " + stateText
            Accessible.selected: chosen
            Accessible.onPressAction: library.choose(index)
            Rectangle {
                x: 9
                y: 10
                width: 56
                height: 34
                radius: 4
                visible: tile.width >= 202
                color: "#111218"
                Image {
                    anchors.fill: parent
                    source: tile.thumbnail
                    fillMode: Image.PreserveAspectFit
                    cache: false
                }
                Text {
                    visible: !tile.thumbnail
                    anchors.centerIn: parent
                    color: "#d5d2eb"
                    font.pixelSize: 11
                    text: tile.display.split(".").pop().toUpperCase().slice(0, 6)
                    textFormat: Text.PlainText
                }
            }
            Text {
                x: tile.start
                y: 8
                width: parent.width - x - 34
                text: tile.display
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
                color: library.ink
                font.pixelSize: 13
            }
            Text {
                x: tile.start
                y: 29
                width: parent.width - x - 34
                text: tile.stateText
                elide: Text.ElideRight
                color: tile.stateColor.a ? tile.stateColor : library.muted
                font.pixelSize: 12
            }
            Rectangle {
                x: 10
                y: 49
                width: (parent.width - 20) * Math.max(0, Math.min(100, parseFloat(tile.percent) || 0)) / 100
                height: 2
                color: library.accent
            }
            MouseArea {
                id: hit
                anchors.fill: parent
                acceptedButtons: Qt.LeftButton | Qt.RightButton
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                ToolTip.visible: containsMouse && !pressed
                ToolTip.delay: 600
                ToolTip.text: tile.path
                property int targetRow: -1
                onPressed: targetRow = -1
                preventStealing: true
                onCanceled: library.destination = -1
                onReleased: mouse => {
                    library.destination = -1
                    const end = mapToItem(library, mouse.x, mouse.y)
                    if (mouse.button === Qt.LeftButton && end.y > library.height) {
                        targetRow = -2
                        library.dropClip(tile.index, end.x, end.y)
                        return
                    }
                    if (targetRow >= 0 && targetRow !== tile.index) library.move(tile.index, targetRow)
                }
                onClicked: mouse => {
                    if (targetRow === -2 || (targetRow >= 0 && targetRow !== tile.index)) return
                    clips.forceActiveFocus()
                    if (mouse.button === Qt.RightButton) {
                        const p = mapToItem(library, mouse.x, mouse.y)
                        library.options(tile.index, p.x, p.y)
                    } else library.choose(tile.index)
                }
                onPositionChanged: mouse => {
                    if (!pressed || !(pressedButtons & Qt.LeftButton)) return
                    const pos = mapToItem(clips.contentItem, mouse.x, mouse.y)
                    const target = clips.indexAt(pos.x, pos.y)
                    targetRow = target
                    library.destination = target
                }
            }
            ToolButton {
                id: more
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: 32
                height: 32
                Accessible.name: "Tùy chọn " + tile.display
                contentItem: Text { text: "⋯"; color: library.ink; horizontalAlignment: Text.AlignHCenter }
                background: Rectangle { radius: 6; color: more.hovered ? Qt.alpha(library.ink, 0.1) : "transparent" }
                onClicked: {
                    const p = mapToItem(library, 0, height)
                    library.options(tile.index, p.x, p.y)
                }
            }
        }
    }
}
