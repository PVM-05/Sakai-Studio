pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: bar
    property string sequenceClock: ""
    property string clock: "00:00 / 00:00"
    property string frames: "-- / --"
    property bool canSeek
    property bool playing
    property int volume: 100
    signal play()
    signal stop()
    signal back()
    signal forward()
    signal seek()
    signal mute()
    signal adjust(int level)

    component KeyButton: Button {
        id: key
        required property string hint
        width: 32
        height: 32
        padding: 0
        Accessible.name: hint
        ToolTip.text: hint
        ToolTip.delay: 500
        ToolTip.visible: hovered
        opacity: enabled ? 1 : 0.38
        background: Rectangle {
            radius: 6
            border.color: key.visualFocus ? "#c7baff" : "transparent"
            color: key.down ? "#514376" : key.hovered ? "#343442" : "transparent"
        }
        contentItem: Text {
            text: key.text
            font.family: key.objectName === "mute" ? "Segoe MDL2 Assets" : "Segoe UI"
            font.pixelSize: 15
            color: "#f1f1f6"
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }
    Row {
        anchors.verticalCenter: parent.verticalCenter
        spacing: 6
        KeyButton {
            id: jump
            objectName: "jump"
            width: Math.min(controls.x - 3, label.implicitWidth + 12)
            enabled: bar.canSeek
            hint: "Đi đến khung hình (Ctrl+G)  ·  " + bar.frames
            onClicked: bar.seek()
            contentItem: Text {
                id: label
                text: bar.sequenceClock || bar.clock
                elide: Text.ElideMiddle
                font.family: "Consolas"
                font.pixelSize: 12
                color: "#d5caff"
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }
    }
    Item {
        anchors.centerIn: parent
        width: 108; height: 32
        HoverHandler { id: hover; blocking: false }
    }
    Row {
        id: controls
        property bool hovered: hover.hovered && bar.canSeek && bar.width > 380
        anchors.centerIn: parent
        spacing: 2
        KeyButton { visible: controls.hovered; text: "−5"; hint: "Lùi 5 giây"; onClicked: bar.back() }
        KeyButton {
            objectName: "play"
            enabled: bar.canSeek
            text: bar.playing ? "Ⅱ" : "▶"
            hint: bar.playing ? "Tạm dừng (Space)" : "Phát (Space)"
            onClicked: bar.play()
        }
        KeyButton { visible: controls.hovered; text: "+5"; hint: "Tiến 5 giây"; onClicked: bar.forward() }

    }
    Row {
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        KeyButton { visible: bar.playing && bar.width > 390; text: "■"; hint: "Dừng và về đầu"; onClicked: bar.stop() }
        KeyButton {
            objectName: "mute"
            text: bar.volume ? "\uE767" : "\uE74F"
            hint: bar.volume ? "Tắt tiếng" : "Bật tiếng"
            onClicked: bar.mute()
        }
        Slider {
            id: volumeControl
            Accessible.name: "Âm lượng"
            visible: bar.width > 290
            width: Math.min(70, Math.max(40, bar.width / 2 - 102))
            height: 32
            from: 0
            to: 100
            stepSize: 1
            value: bar.volume
            onMoved: bar.adjust(Math.round(value))
            ToolTip.visible: hovered || pressed
            ToolTip.text: bar.volume + "%"
            background: Rectangle {
                x: volumeControl.leftPadding
                y: 14
                width: volumeControl.availableWidth
                height: 4
                radius: 2
                color: "#484854"
                Rectangle { width: parent.width * volumeControl.visualPosition; height: 4; color: "#c7baff" }
            }
            handle: Rectangle {
                width: 10
                height: 10
                radius: 5
                color: "white"
                x: volumeControl.leftPadding + volumeControl.visualPosition * (volumeControl.availableWidth - width)
                y: 11
            }
        }
    }
}
