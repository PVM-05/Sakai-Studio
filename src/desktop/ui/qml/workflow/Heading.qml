import QtQuick
import ".."

StudioItem {
    id: heading
    property string title
    property string hint
    implicitHeight: hint ? 49 : 32
    Text {
        width: parent.width
        anchors.verticalCenter: parent.verticalCenter
        anchors.verticalCenterOffset: heading.hint ? -10 : 0
        text: heading.title
        textFormat: Text.PlainText
        elide: Text.ElideRight
        font.pixelSize: 21
        font.weight: Font.DemiBold
        color: heading.ink
    }
    Text {
        anchors.bottom: parent.bottom
        width: parent.width
        text: heading.hint
        textFormat: Text.PlainText
        elide: Text.ElideMiddle
        color: heading.muted
        font.pixelSize: 12
    }
}
