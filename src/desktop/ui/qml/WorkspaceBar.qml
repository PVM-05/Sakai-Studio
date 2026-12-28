pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: bar
    property color ink
    property color muted
    property color accent
    property color surface
    property bool dark
    property bool compact: false
    property var tools: []
    property string activeRoute: ""
    signal activate(string route)
    implicitHeight: 36
    implicitWidth: row.implicitWidth

    function layoutTabs(): void { row.forceLayout() }

    Row {
        id: row
        objectName: "toolRow"
        spacing: 3
        Repeater {
            model: bar.tools
            delegate: Rectangle {
                id: tab
                required property var modelData
                required property int index
                readonly property bool selected: bar.activeRoute === modelData.route
                objectName: modelData.route
                width: Math.ceil(label.implicitWidth) + (bar.compact ? 39 : 47)
                height: bar.height
                radius: 7
                color: area.pressed ? Qt.alpha(bar.accent, 0.28)
                     : selected ? Qt.alpha(bar.accent, 0.16)
                     : area.containsMouse ? Qt.alpha(bar.ink, 0.08) : "transparent"
                border.width: activeFocus ? 1 : 0
                border.color: bar.accent
                Behavior on color { ColorAnimation { duration: 120 } }
                activeFocusOnTab: true
                Accessible.role: Accessible.PageTab
                Accessible.name: modelData.name + " (Ctrl+" + (index + 1) + ")"
                Accessible.selected: selected
                Accessible.onPressAction: bar.activate(modelData.route)
                Keys.onSpacePressed: bar.activate(modelData.route)
                Keys.onReturnPressed: bar.activate(modelData.route)
                Keys.onRightPressed: nextItemInFocusChain(true).forceActiveFocus()
                Keys.onLeftPressed: nextItemInFocusChain(false).forceActiveFocus()
                Image {
                    x: bar.compact ? 9 : 12
                    anchors.verticalCenter: parent.verticalCenter
                    width: 15
                    height: 15
                    sourceSize: Qt.size(18, 18)
                    source: bar.dark ? tab.modelData.lightIcon : tab.modelData.darkIcon
                    opacity: tab.selected || area.containsMouse ? 1 : 0.78
                }
                Text {
                    id: label
                    x: bar.compact ? 30 : 34
                    anchors.verticalCenter: parent.verticalCenter
                    color: tab.selected ? bar.accent : bar.ink
                    text: bar.compact ? tab.modelData.shortName : tab.modelData.label
                    textFormat: Text.PlainText
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    width: tab.selected ? parent.width * 0.48 : 0
                    height: 2
                    radius: 1
                    color: bar.accent
                    Behavior on width { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }
                }
                MouseArea {
                    id: area
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: bar.activate(tab.modelData.route)
                }
            }
        }
    }
}
