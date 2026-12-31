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
    property string stripUrl: ""
    property int stripCount: 0
    property var regions: []
    property var shots: []
    property int activeShot: -1
    property var cues: []
    property int selection: -1
    property bool editable: false
    property bool hasTranslation: false
    property var ghost: null
    property int audioSelection: -1
    readonly property int extra: hasTranslation ? cueHeight : 0
    property bool hasCues: false
    property bool hasAudio: false
    property int cueHeight: 24
    property var speech: []
    property var peaks: []
    property var backgroundPeaks: []
    property bool muteVoice: false
    property bool muteBed: false
    readonly property bool separated: backgroundPeaks.length > 0
    readonly property color bedColor: dark ? "#83adff" : "#315cad"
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
        clip: true
        readonly property bool film: ruler.stripUrl.length > 0
        x: Math.max(0, 6 - ruler.offset)
        y: 22 + ruler.extra + (ruler.hasCues ? ruler.cueHeight : 0)
        width: Math.min(ruler.width, ruler.at(ruler.frames)) - x
        height: ruler.sourceHeight - 23
        radius: 4
        color: ruler.dark ? "#16494e" : "#ceeae8"
        border.color: Qt.alpha(ruler.accent, 0.32)
        Image {
            id: cover
            visible: !clipStrip.film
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
        Repeater {
            id: pictures
            readonly property int tileWidth: Math.max(40,Math.round((clipStrip.height-21)*16/9))
            readonly property int first: Math.max(0,Math.floor((ruler.offset-6)/tileWidth))
            model: clipStrip.film ? Math.ceil(clipStrip.width/tileWidth)+1 : 0
            delegate: Image {
                required property int index
                readonly property int tile: pictures.first + index
                readonly property int sample: Math.min(ruler.stripCount-1,
                    Math.floor((tile+.5)*pictures.tileWidth*ruler.stripCount/ruler.span))
                source: ruler.stripUrl && sample >= 0 ? ruler.stripUrl + sample : ""
                x: ruler.at(0)-clipStrip.x + tile*pictures.tileWidth
                y: clipStrip.height > 40 ? 20 : 1
                width: pictures.tileWidth
                height: Math.max(1,clipStrip.height-y-1)
                fillMode: Image.PreserveAspectCrop
                cache: false
            }
        }
        Text {
            x: clipStrip.film ? 8 : cover.width + 9
            width: Math.max(0, parent.width - x - 8)
            y: clipStrip.film ? 2 : (parent.height-height)/2
            visible: !clipStrip.film || clipStrip.height > 40
            text: ruler.clipName
            textFormat: Text.PlainText
            font.pixelSize: 12
            color: ruler.ink
            elide: Text.ElideMiddle
        }
    }

    Item {
        x: clipStrip.x; y: clipStrip.y
        width: clipStrip.width; height: clipStrip.height
        clip: true
        Repeater {
            model: ruler.shots
            delegate: Rectangle {
                required property int index
                required property var modelData
                readonly property bool selected: ruler.activeShot === index
                x: ruler.at(modelData.start) - clipStrip.x
                width: Math.max(1, ruler.at(Math.min(ruler.frames, modelData.stop)) - clipStrip.x - x)
                height: clipStrip.height
                color: "transparent"
                border.width: selected ? 2 : 1
                border.color: selected ? "white" : ruler.teal
                radius: 3
                Rectangle {
                    x: -width
                    width: Math.max(0, (parent.modelData.start - parent.modelData.previous) * ruler.scaleX)
                    height: parent.height
                    color: ruler.surface
                }
                Rectangle {
                    visible: parent.index === ruler.shots.length - 1
                    x: parent.width
                    width: Math.max(0, (ruler.frames - parent.modelData.stop) * ruler.scaleX)
                    height: parent.height
                    color: ruler.surface
                }
                Rectangle {
                    width: Math.min(6,parent.width/3); height: parent.height
                    color: parent.selected ? "white" : ruler.teal; opacity: parent.selected ? 1 : .45
                }
                Rectangle {
                    anchors.right: parent.right
                    width: Math.min(6,parent.width/3); height: parent.height
                    color: parent.selected ? "white" : ruler.teal; opacity: parent.selected ? 1 : .45
                }
            }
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
            y: 24 + ruler.extra
            width: Math.max(3, Math.min(ruler.width, ruler.at(modelData.stop)) - x)
            height: ruler.cueHeight - 4
            radius: 4
            Rectangle {
                anchors.bottom: parent.top
                anchors.bottomMargin: 4
                visible: ruler.hasTranslation
                width: parent.width
                height: parent.height
                radius: 4
                color: Qt.alpha(ruler.dark ? "#f1b868" : "#c77716", cue.selected ? .42 : .15)
                border.color: Qt.alpha(ruler.dark ? "#ffd591" : "#89460c", cue.selected ? .95 : .35)
                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    anchors.rightMargin: 5
                    visible: parent.width > 28
                    text: cue.modelData.translated || "＋ Dịch"
                    textFormat: Text.PlainText
                    font.pixelSize: 11
                    color: ruler.dark ? "#ffe2ab" : "#683604"
                    elide: Text.ElideRight
                    verticalAlignment: Text.AlignVCenter
                }
            }
            color: selected ? ruler.accent : Qt.alpha(ruler.accent, 0.22)
            border.width: selected ? 1 : 0
            border.color: ruler.ink
            Repeater {
                model: ruler.editable && cue.selected && cue.width > 26 ? 2 : 0
                delegate: Rectangle {
                    required property int index
                    x: index ? cue.width - 4 : 2
                    y: 5
                    height: 10
                    width: 2
                    radius: 1
                    color: ruler.surface
                }
            }
            Text {
                visible: parent.width > 28
                anchors.fill: parent
                anchors.leftMargin: 7
                anchors.rightMargin: 6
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
        opacity: ruler.separated && ruler.muteVoice ? .35 : 1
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
                border.color: modelData.row === ruler.audioSelection ? ruler.ink : Qt.alpha(ruler.teal, 0.5)
                border.width: modelData.row === ruler.audioSelection ? 2 : 1
            }
        }
        Envelope { samples: ruler.peaks; tint: ruler.teal }
        LaneName { visible: ruler.separated; text: "Thoại"; color: ruler.teal }
    }
    Rectangle {
        id: music
        objectName: "backgroundLane"
        visible: ruler.separated
        opacity: ruler.muteBed ? .35 : 1
        x: clipStrip.x
        width: clipStrip.width
        y: sound.y + 26
        height: 23
        radius: 4
        clip: true
        color: Qt.alpha(ruler.bedColor,.16)
        border.color: Qt.alpha(ruler.bedColor,.55)
        Envelope { samples: ruler.backgroundPeaks; tint: ruler.bedColor }
        LaneName { text: "Nền cố định"; color: ruler.bedColor }
    }
    component LaneName: Text {
        anchors.verticalCenter: parent.verticalCenter
        x: 7
        font.pixelSize: 11
        font.weight: Font.DemiBold
        Rectangle {
            z: -1
            anchors.fill: parent
            anchors.margins: -3
            radius: 3
            color: "#ed121721"
        }
    }
    component Envelope: Canvas {
            required property color tint
            anchors.fill: parent
            required property var samples
            property int scroll: ruler.offset
            property int spanWidth: ruler.trackWidth
            onSamplesChanged: requestPaint()
            onScrollChanged: requestPaint()
            onSpanWidthChanged: requestPaint()
            onVisibleChanged: requestPaint()
            onPaint: {
                let ctx = getContext("2d")
                ctx.clearRect(0,0,width,height)
                ctx.fillStyle = tint
                let density = samples.length / ruler.span
                for (let x = 0; x < width; x += 3) {
                    let start = (x + clipStrip.x + scroll - 6) * density
                    let peak = 0
                    for (let i = Math.max(0, Math.floor(start)); i < Math.min(samples.length, Math.ceil(start + 3*density)); ++i)
                        peak = Math.max(peak, samples[i])
                    let h = Math.max(1, peak * 19)
                    ctx.fillRect(x, (height-h)/2, 2, h)
                }
            }
        }
    Rectangle {
        visible: !!ruler.ghost
        x: visible ? ruler.at(ruler.ghost.start) : 0
        y: visible ? ruler.ghost.y + 1 : 0
        width: visible ? Math.max(3,(ruler.ghost.stop-ruler.ghost.start)*ruler.scaleX) : 0
        height: 22
        color: Qt.alpha(ruler.ink,.23)
        border.color: ruler.ink
        radius: 4
    }
    Rectangle {
        visible: !!ruler.ghost && ruler.ghost.snap >= 0
        x: visible ? Math.round(ruler.at(ruler.ghost.snap)) : 0
        y: 18
        width: 2
        height: ruler.height - y
        color: ruler.accent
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
                if (ruler.separated && ruler.hoverY >= music.y) return label + "  ·  Nền cố định"
                if (ruler.separated && ruler.hoverY >= sound.y) label += "  ·  Thoại"
                let rows = ruler.hoverY >= sound.y ? ruler.speech : ruler.cues
                for (let i = rows.length - 1; i >= 0; --i)
                    if (rows[i].start <= ruler.hoverFrame && ruler.hoverFrame < rows[i].stop)
                        return label + "  ·  " + ((ruler.hasTranslation && ruler.hoverY < 22+ruler.extra && rows[i].translated) || rows[i].label).slice(0,48)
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
