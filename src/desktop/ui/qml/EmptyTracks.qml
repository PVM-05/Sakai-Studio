pragma ComponentBehavior: Bound
import QtQuick
StudioItem {
    id: tracks
    signal browse()
    Rectangle {
        anchors.fill: parent
        color: tracks.dark ? "#191b22" : "#f2f3f9"
        radius: 6
    }
    Repeater {
        model: Math.ceil(tracks.width/24)
        delegate: Rectangle {
            required property int index
            x: 84 + index*24; y: 21
            visible: x < tracks.width-46
            width: 1; height: index%5 ? 3 : 7
            color: Qt.alpha(tracks.muted,.55)
            Text {
                visible: parent.index%5 === 0
                y: -17; x: 5
                font.family: "Consolas"; font.pixelSize: 11
                color: tracks.muted
                text: "00:" + String(parent.index/5*3).padStart(2,"0")
            }
        }
    }
    clip: true
    Repeater {
        model: ["Văn bản","Video","Âm thanh"]
        delegate: Item {
            required property int index
            required property string modelData
            x: 0; height: (tracks.height-30)/3; width: tracks.width
            y: 30 + index*height
            Text { x: 10; anchors.verticalCenter: parent.verticalCenter; text: parent.modelData; color: tracks.muted; font.pixelSize: 11 }
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                x: 82; width: parent.width-90; height: parent.height-3
                color: Qt.alpha(tracks.accent, parent.index === 1 ? (hit.containsMouse ? .16 : .08) : .025)
                radius: 4
                Text { visible: parent.parent.index === 1; x: 18; anchors.verticalCenter: parent.verticalCenter; color: tracks.ink; text: "＋   Thêm video hoặc kéo tệp vào timeline"; font.pixelSize: 12 }
            }
        }
    }
    Rectangle { x: 83; y: 20; width: 1; height: parent.height-20; color: tracks.accent
        Rectangle { x: -4; y: -5; width: 9; height: 9; radius: 2; color: tracks.accent }
    }
    MouseArea { id: hit; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: tracks.browse() }
}
