pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: review
    property var tracks
    property var actions: []
    property int cursorRow: -1
    signal pick(int row, bool toggle, bool extend, bool jump)
    signal change(int row, int choice)
    property int matches: 0
    signal inspect(int position)
    signal protectMatches(int position)
    signal chooseAll()
    signal quickAction(int index)
    focus: true
    Keys.onPressed: event => {
        if (event.matches(StandardKey.SelectAll)) {
            chooseAll()
        } else if (event.modifiers === Qt.NoModifier && [Qt.Key_G, Qt.Key_X, Qt.Key_B].includes(event.key)) {
            quickAction(event.key === Qt.Key_G ? 0 : event.key === Qt.Key_X ? 1 : 3)
        } else if (event.key === Qt.Key_Up || event.key === Qt.Key_Down) {
            let target = Math.min(list.count - 1, Math.max(0, cursorRow + (event.key === Qt.Key_Up ? -1 : 1)))
            pick(target, false, !!(event.modifiers & Qt.ShiftModifier), false)
        } else if (event.key === Qt.Key_Return || event.key === Qt.Key_Space) {
            pick(cursorRow, false, false, true)
        } else return
        event.accepted = true
    }
    ListView {
        id: list
        anchors.fill: parent
        clip: true
        spacing: 3
        model: review.tracks
        currentIndex: review.cursorRow
        function revealSelection() {
            if (height > 0 && review.cursorRow >= 0 && review.cursorRow < count)
                positionViewAtIndex(review.cursorRow, ListView.Contain)
        }
        onHeightChanged: Qt.callLater(revealSelection)
        onCurrentIndexChanged: Qt.callLater(revealSelection)
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar {}
        delegate: Rectangle {
            id: line
            required property int index
            required property string stamp
            required property string caption
            required property string decision
            required property string detail
            required property bool chosen
            width: list.width - 8
            height: 41
            radius: 5
            color: Qt.alpha(review.accent, chosen ? 0.15 : hit.containsMouse ? 0.08 : 0)
            Rectangle {
                width: 3
                height: 24
                anchors.verticalCenter: parent.verticalCenter
                radius: 2
                visible: line.chosen
                color: review.accent
            }
            Text {
                x: 9
                y: 3
                width: line.width - 98
                color: review.ink
                text: line.caption || "Vùng thủ công"
                textFormat: Text.PlainText
                font.pixelSize: 13
                elide: Text.ElideRight
            }
            Text {
                x: 9
                y: 21
                text: line.stamp
                font.pixelSize: 11
                color: line.stamp.includes("Cần xem") ? (review.dark ? "#ffd093" : "#804400") : review.muted
            }
            MouseArea {
                id: hit
                width: line.width - 84
                height: parent.height
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: mouse => {
                    review.forceActiveFocus()
                    review.pick(line.index, !!(mouse.modifiers & Qt.ControlModifier),
                                !!(mouse.modifiers & Qt.ShiftModifier), true)
                }
                ToolTip.visible: containsMouse && line.detail.length > 0
                ToolTip.delay: 600
                ToolTip.text: line.detail
            }
            Button {
                id: action
                width: 82
                height: 30
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                Accessible.name: "Xử lý " + line.caption + " · " + line.decision
                onClicked: {
                    review.inspect(line.index)
                    menu.open()
                }
                background: Rectangle {
                    radius: 5
                    color: Qt.alpha(label.color, action.hovered ? 0.22 : 0.10)
                }
                contentItem: Text {
                    id: label
                    text: line.decision + "  ⌄"
                    font.pixelSize: 12
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    color: line.decision === "Giữ" ? review.muted :
                           line.decision === "Bảo vệ" ? (review.dark ? "#84dec5" : "#126751") : review.accent
                }
                Menu {
                    id: menu
                    popupType: Popup.Window
                    width: review.matches > 1 ? 196 : 138
                    x: action.width - width
                    y: action.height
                    padding: 4
                    background: Rectangle {
                        color: review.surface
                        radius: 6
                        border.color: Qt.alpha(review.ink, 0.22)
                    }
                    Repeater {
                        model: review.matches > 1 ? review.actions.concat(["Bảo vệ cả " + review.matches + " lần xuất hiện"]) : review.actions
                        MenuItem {
                            id: option
                            required property int index
                            required property string modelData
                            text: modelData + ["       G", "       X", "", "    B", ""][index]
                            height: 32
                            contentItem: Text {
                                text: option.text
                                color: review.ink
                                verticalAlignment: Text.AlignVCenter
                            }
                            background: Rectangle {
                                radius: 4
                                color: Qt.alpha(review.accent, option.highlighted ? 0.2 : 0)
                            }
                            onTriggered: {
                                if (index === 4) review.protectMatches(line.index)
                                else review.change(line.index, index)
                            }
                        }
                    }
                }
            }
        }
    }
}
