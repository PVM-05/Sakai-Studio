pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: ruler
    property color ink
    property color muted
    property color accent
    property color surface
    property bool dark
    property int frames: 0
    property real fps: 30
    property int current: 0
    property int pending: -1
    property int dragStart: -1
    property int hoverY: 0
    property int hoverFrame: -1
    property int offset: 0
    property int trackWidth: 1
    property int sourceHeight: 48
    property string clipName: ""
    property string thumbnailUrl: ""
    property var regions: []
    property var cues: []
    property int selection: -1
    property bool hasCues: false
    property bool hasAudio: false
    property int cueHeight: 24
    property var speech: []
    property var peaks: []
    readonly property color teal: dark ? "#57d9c7" : "#007767"
    readonly property string currentSpeech: {
        for (let i = 0; i < speech.length; ++i) {
            let s = speech[i]
            if (current >= s.start && current < s.stop) return s.label
        }
        return ""
    }
    readonly property string currentLabel: {
        for (let i = cues.length - 1; i >= 0; --i) {
            let c = cues[i]
            if (current >= c.start && current < c.stop) return c.label
        }
        return ""
    }
    readonly property real span: Math.max(1, trackWidth - 12)
    readonly property real scaleX: span / Math.max(1, frames)
    readonly property real duration: frames / fps
    readonly property real tickSeconds: {
        let desired = Math.max(0.001, duration * 88 / span)
        let base = Math.pow(10, Math.floor(Math.log10(desired)))
        return base * (desired <= base ? 1 : desired <= 2 * base ? 2 : desired <= 5 * base ? 5 : 10)
    }
    readonly property real tickPixels: Math.max(1, tickSeconds * fps * scaleX)
    readonly property int firstTick: Math.floor(offset / tickPixels)
    function at(frame) { return 6 + frame * scaleX - offset }
    function clock(seconds, digits) {
        let factor = Math.pow(10, digits)
        let rounded = Math.round(seconds * factor)
        let m = Math.floor(rounded / (60 * factor))
        let s = (rounded % (60 * factor)) / factor
        return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s.toFixed(digits)
    }
    clip: true
    visible: frames > 0

    Repeater {
        model: ruler.frames ? Math.ceil(ruler.width / ruler.tickPixels) + 2 : 0
        delegate: Item {
            required property int index
            readonly property int tick: ruler.firstTick + index
            x: 6 + tick * ruler.tickPixels - ruler.offset
            visible: tick * ruler.tickSeconds <= ruler.duration
            Text {
                text: ruler.clock(parent.tick * ruler.tickSeconds, Math.min(3, Math.max(0, -Math.floor(Math.log10(ruler.tickSeconds)))))
                color: ruler.muted
                font.pixelSize: 11
                font.family: "Consolas"
            }
            Repeater {
                model: 5
                delegate: Rectangle {
                    required property int index
                    x: Math.round(index * ruler.tickPixels / 5)
                    width: 1
                    height: index === 0 ? 6 : 3
                    y: 20 - height
                    color: ruler.muted
                    opacity: index === 0 ? 0.85 : 0.45
                }
            }
        }
    }

    Rectangle {
        id: clipStrip
        x: Math.max(0, 6 - ruler.offset)
        y: 22 + (ruler.hasCues ? ruler.cueHeight : 0)
        width: Math.min(ruler.width, ruler.at(ruler.frames)) - x
        height: ruler.sourceHeight - 23
        radius: 4
        color: Qt.alpha(ruler.accent, 0.13)
        border.color: Qt.alpha(ruler.accent, 0.32)
        Image {
            id: cover
            objectName: "clipCover"
            readonly property bool loaded: status === Image.Ready
            x: 3
            anchors.verticalCenter: parent.verticalCenter
            width: loaded ? 36 : 0
            height: 20
            fillMode: Image.PreserveAspectFit
            cache: false
            source: ruler.thumbnailUrl
        }
        Text {
            x: cover.width + 9
            width: Math.max(0, parent.width - x - 8)
            anchors.verticalCenter: parent.verticalCenter
            text: ruler.clipName
            textFormat: Text.PlainText
            font.pixelSize: 12
            color: ruler.ink
            elide: Text.ElideMiddle
        }
    }

    Repeater {
        model: ruler.regions
        delegate: Rectangle {
            required property var modelData
            x: ruler.at(modelData.start)
            y: clipStrip.y
            width: Math.max(2, (modelData.stop - modelData.start) * ruler.scaleX)
            height: clipStrip.height
            color: Qt.alpha(ruler.accent, 0.18)
            radius: 3
            border.color: ruler.accent
            Rectangle { width: 3; height: parent.height; color: ruler.accent }
            Rectangle { anchors.right: parent.right; width: 3; height: parent.height; color: ruler.accent }
        }
    }
    Rectangle {
        visible: ruler.dragStart >= 0
        x: ruler.at(Math.min(ruler.dragStart, ruler.current))
        width: Math.max(2, Math.abs(ruler.current - ruler.dragStart) * ruler.scaleX)
        height: clipStrip.height
        y: clipStrip.y
        color: Qt.alpha(ruler.accent, 0.4)
    }
    Rectangle {
        visible: ruler.pending >= 0
        x: ruler.at(ruler.pending) - 1
        y: clipStrip.y
        width: 2
        height: clipStrip.height
        color: ruler.accent
    }

    Repeater {
        model: ruler.cues
        delegate: Rectangle {
            id: cue
            required property var modelData
            readonly property bool selected: modelData.row === ruler.selection || (ruler.current >= modelData.start && ruler.current < modelData.stop && ruler.selection === -1)
            x: Math.max(0, ruler.at(modelData.start))
            y: 24
            width: Math.max(3, Math.min(ruler.width, ruler.at(modelData.stop)) - x)
            height: ruler.cueHeight - 4
            radius: 4
            color: selected ? ruler.accent : Qt.alpha(ruler.accent, 0.22)
            border.width: selected ? 1 : 0
            border.color: ruler.ink
            Text {
                visible: parent.width > 28
                anchors.fill: parent
                anchors.leftMargin: 5
                anchors.rightMargin: 5
                text: cue.modelData.label
                textFormat: Text.PlainText
                verticalAlignment: Text.AlignVCenter
                font.pixelSize: 11
                color: cue.selected ? ruler.surface : ruler.ink
                elide: Text.ElideRight
            }
        }
    }
    Rectangle {
        id: sound
        objectName: "voiceLane"
        visible: ruler.hasAudio
        x: clipStrip.x
        width: clipStrip.width
        y: clipStrip.y + clipStrip.height + 3
        height: 23
        radius: 4
        color: Qt.alpha(ruler.teal, 0.11)
        clip: true
        Repeater {
            model: ruler.speech
            delegate: Rectangle {
                required property var modelData
                x: ruler.at(modelData.start) - sound.x
                width: Math.max(2, (modelData.stop - modelData.start) * ruler.scaleX)
                height: sound.height
                radius: 3
                color: Qt.alpha(ruler.teal, ruler.current >= modelData.start && ruler.current < modelData.stop ? 0.36 : 0.13)
                border.color: Qt.alpha(ruler.teal, 0.5)
            }
        }
        Canvas {
            id: wave
            anchors.fill: parent
            property var samples: ruler.peaks
            property int scroll: ruler.offset
            property int spanWidth: ruler.trackWidth
            onSamplesChanged: requestPaint()
            onScrollChanged: requestPaint()
            onSpanWidthChanged: requestPaint()
            onVisibleChanged: requestPaint()
            onPaint: {
                let ctx = getContext("2d")
                ctx.clearRect(0,0,width,height)
                ctx.fillStyle = ruler.teal
                let density = samples.length / ruler.span
                for (let x = 0; x < width; x += 3) {
                    let start = (x + sound.x + scroll - 6) * density
                    let peak = 0
                    for (let i = Math.max(0, Math.floor(start)); i < Math.min(samples.length, Math.ceil(start + 3*density)); ++i)
                        peak = Math.max(peak, samples[i])
                    let h = Math.max(1, peak * 19)
                    ctx.fillRect(x, (height-h)/2, 2, h)
                }
            }
        }
    }
    Rectangle {
        visible: ruler.hoverFrame >= 0
        x: Math.round(ruler.at(ruler.hoverFrame))
        width: 1
        y: 16
        height: ruler.height - y
        color: ruler.muted
    }
    Rectangle {
        visible: ruler.hoverFrame >= 0
        x: Math.max(0, Math.min(ruler.width - width, ruler.at(ruler.hoverFrame) - width / 2))
        width: stamp.implicitWidth + 10
        height: 17
        radius: 4
        color: ruler.ink
        Text {
            id: stamp
            anchors.centerIn: parent
            textFormat: Text.PlainText
            text: {
                let label = ruler.clock(Math.max(0, ruler.hoverFrame) / ruler.fps, 2)
                let rows = ruler.hoverY >= sound.y ? ruler.speech : ruler.cues
                for (let i = rows.length - 1; i >= 0; --i)
                    if (rows[i].start <= ruler.hoverFrame && ruler.hoverFrame < rows[i].stop)
                        return label + "  ·  " + rows[i].label.slice(0, 48)
                return label + "  ·  " + (ruler.hoverFrame + 1)
            }
            color: ruler.surface
            font.pixelSize: 11
        }
    }
    Rectangle {
        x: Math.round(ruler.at(ruler.current)) - 1
        y: 19
        height: ruler.height - y
        width: 2
        color: ruler.ink
        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            y: -3
            width: 9
            height: 6
            radius: 2
            color: ruler.ink
        }
    }
}
