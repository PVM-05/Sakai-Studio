pragma ComponentBehavior: Bound
import QtQuick
StudioItem {
    id: lane
    property var clips: []
    property real duration: 1
    property real playhead: 0
    property int selected: -1
    property int moving: -1
    property real marker: -1
    property string hint: ""
    readonly property real scaleX: (width-12) / Math.max(.001,duration)
    function stamp(t) {
        return Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0")
    }
    clip: true
    Rectangle { anchors.fill: parent; color: lane.dark ? "#191b22" : "#edf0f6"; radius: 5 }
    Repeater {
        model: lane.clips
        delegate: Rectangle {
            id: segment
            required property int index
            required property var modelData
            x: 6 + modelData.at*lane.scaleX
            width: Math.max(1,modelData.duration*lane.scaleX-1)
            y: 19; height: lane.height-23
            color: lane.dark ? (index%2 ? "#224858" : "#175351") : "#b0e5e2"
            radius: 4
            opacity: lane.moving === index ? .45 : 1
            border.width: lane.selected === index ? 2 : 1
            border.color: lane.selected === index ? lane.ink : "#41bdb2"
            Text {
                visible: parent.width > 52
                x: 5; y: -18
                text: lane.stamp(segment.modelData.at)
                font.family: "Consolas"; font.pixelSize: 11; color: lane.muted
            }
            Item {
                anchors.fill: parent; anchors.margins: 6; clip: true
                Image {
                    id: preview
                    source: segment.modelData.cover || ""
                    width: visible ? 66 : 0
                    height: parent.height
                    visible: parent.width > 124 && source.toString().length > 0
                    fillMode: Image.PreserveAspectCrop
                    clip: true
                }
                Text {
                    x: preview.width
                    anchors.verticalCenter: parent.verticalCenter; width: parent.width-x
                    text: "  " + (segment.index+1) + "   " + segment.modelData.name + "    ·    " + segment.modelData.duration.toFixed(2) + " s"
                    textFormat: Text.PlainText; elide: Text.ElideMiddle; font.pixelSize: 12; color: lane.ink
                }
            }
            Rectangle { width: Math.min(5,parent.width/4); height: parent.height; color: parent.border.color }
            Rectangle { anchors.right: parent.right; width: Math.min(5,parent.width/4); height: parent.height; color: parent.border.color }
        }
    }
    Rectangle {
        x: 6 + lane.playhead*lane.scaleX; width: 2; height: parent.height; color: lane.accent
        Rectangle { x: -4; width: 10; height: 8; radius: 2; color: lane.accent }
    }
    Rectangle { visible: lane.marker >= 0; x: lane.marker-1; width: 3; height: parent.height; color: "#ffbe54" }
    Text {
        anchors.right: parent.right; anchors.rightMargin: 8
        text: lane.hint || ("Tổng  " + lane.duration.toFixed(2) + " s")
        color: lane.ink; font.pixelSize: 11
        Rectangle { z: -1; anchors.fill: parent; color: lane.surface }
    }
}