import QtQuick
import ".."

StudioItem {
    id: stage
    property string prompt
    Rectangle { anchors.fill: parent; color: stage.prompt.length ? (stage.dark ? "#191a21" : "#32343e") : "#090a0e" }
    Column {
        visible: stage.prompt.length > 0
        anchors.centerIn: parent
        width: Math.max(1, parent.width - 24)
        spacing: 10
        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            visible: stage.height > 110
            width: 44
            height: 44
            radius: 12
            color: Qt.alpha(stage.accent, 0.18)
            Text { anchors.centerIn: parent; text: "+"; font.pixelSize: 28; color: "#d5caff" }
        }
        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: stage.prompt
            textFormat: Text.PlainText
            font.pixelSize: 16
            color: "#eaeaf1"
            wrapMode: Text.Wrap
        }
    }
}
