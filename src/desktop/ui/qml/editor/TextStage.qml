pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Shapes
import ".."

StudioItem {
    id: stage
    property var regions: []
    property real frameWidth: 1
    property real frameHeight: 1
    readonly property real ratio: Math.min(width / frameWidth, height / frameHeight)
    Rectangle { anchors.fill: parent; color: "black"; radius: 7 }
    Item {
        objectName: "picture"
        anchors.centerIn: parent
        anchors.alignWhenCentered: false
        width: stage.frameWidth * stage.ratio
        height: stage.frameHeight * stage.ratio
        Repeater {
            model: stage.regions
            delegate: Item {
                id: box
                z: 2
                required property var modelData
                readonly property var corners: modelData.points
                readonly property color stroke: modelData.color
                readonly property bool focused: modelData.focused
                readonly property real scaleFactor: stage.ratio
                anchors.fill: parent
                Shape {
                    anchors.fill: parent
                    ShapePath {
                        strokeColor: box.stroke
                        strokeWidth: box.focused ? 2 : 1
                        strokeStyle: box.focused ? ShapePath.SolidLine : ShapePath.DashLine
                        fillColor: box.focused ? Qt.alpha(box.stroke, 0.06) : "transparent"
                        startX: box.corners[0][0] * box.scaleFactor
                        startY: box.corners[0][1] * box.scaleFactor
                        PathLine { x: box.corners[1][0] * box.scaleFactor; y: box.corners[1][1] * box.scaleFactor }
                        PathLine { x: box.corners[2][0] * box.scaleFactor; y: box.corners[2][1] * box.scaleFactor }
                        PathLine { x: box.corners[3][0] * box.scaleFactor; y: box.corners[3][1] * box.scaleFactor }
                        PathLine { x: box.corners[0][0] * box.scaleFactor; y: box.corners[0][1] * box.scaleFactor }
                    }
                }
                Repeater {
                    model: box.focused ? 4 : 0
                    delegate: Rectangle {
                        required property int index
                        width: 9
                        height: 9
                        radius: 5
                        x: box.corners[index][0] * box.scaleFactor - 4.5
                        y: box.corners[index][1] * box.scaleFactor - 4.5
                        color: box.stroke
                        border.color: "#282839"
                    }
                }
            }
        }
    }
}
