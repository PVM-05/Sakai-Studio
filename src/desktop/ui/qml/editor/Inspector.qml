pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: inspector
    property int goal: 0
    property int engine: 0
    property int language: 0
    property int filtering: 0
    property var engines: []
    property var languages: []
    property var filters: []
    property bool available: true
    property string help
    property bool reviewing: false
    property bool expanded: false
    readonly property bool folded: reviewing && !expanded
    onReviewingChanged: expanded = false
    signal pick(string field, int choice)
    implicitHeight: folded ? 67 : (available ? 145 : 73) + (reviewing ? 30 : helpLine.implicitHeight)

    component Option: ComboBox {
        id: picker
        required property string title
        required property string field
        width: inspector.width
        height: 31
        leftPadding: 81
        rightPadding: 22
        Accessible.name: title
        onActivated: index => inspector.pick(field, index)
        background: Rectangle {
            color: Qt.alpha(inspector.ink, picker.hovered ? 0.11 : 0.055)
            radius: 6
            border.color: picker.visualFocus ? inspector.accent : Qt.alpha(inspector.ink, 0.08)
            Text {
                x: 9
                anchors.verticalCenter: parent.verticalCenter
                text: picker.title
                color: inspector.muted
                font.pixelSize: 12
            }
        }
        contentItem: Text {
            text: picker.displayText
            elide: Text.ElideRight
            color: inspector.ink
            font.pixelSize: 13
            verticalAlignment: Text.AlignVCenter
        }
        indicator: Text {
            text: "⌄"
            color: inspector.ink
            x: picker.width - 18
            y: 4
        }
        popup: Popup {
            y: picker.height
            width: picker.width
            padding: 4
            popupType: Popup.Window
            implicitHeight: Math.min(300, options.contentHeight + 8)
            background: Rectangle {
                radius: 7
                color: inspector.surface
                border.color: Qt.alpha(inspector.ink, 0.22)
            }
            contentItem: ListView {
                id: options
                clip: true
                model: picker.delegateModel
                currentIndex: picker.highlightedIndex
                ScrollBar.vertical: ScrollBar {}
            }
        }
        delegate: ItemDelegate {
            id: entry
            required property int index
            required property string modelData
            width: picker.width - 8
            height: 32
            highlighted: picker.highlightedIndex === index
            contentItem: Text {
                text: entry.modelData
                color: entry.index === picker.currentIndex ? inspector.accent : inspector.ink
                verticalAlignment: Text.AlignVCenter
                font.pixelSize: 13
            }
            background: Rectangle {
                radius: 4
                color: entry.highlighted ? Qt.alpha(inspector.accent, 0.16) : "transparent"
            }
        }
    }

    Column {
        id: content
        width: parent.width
        spacing: 5
        Row {
            width: parent.width
            spacing: 4
            Repeater {
                model: ["Theo vùng", "Xóa chữ", "Việt hóa"]
                delegate: Button {
                    id: mode
                    required property int index
                    required property string modelData
                    objectName: "mode" + index
                    width: (inspector.width - 8) / 3
                    height: 32
                    Accessible.name: modelData
                    Accessible.checked: index === inspector.goal
                    onClicked: inspector.pick("goal", index)
                    background: Rectangle {
                        radius: 6
                        color: mode.index === inspector.goal ? Qt.alpha(inspector.accent, 0.22) :
                               Qt.alpha(inspector.ink, mode.hovered ? 0.1 : 0.04)
                        border.color: mode.visualFocus || mode.index === inspector.goal ? inspector.accent : "transparent"
                    }
                    contentItem: Text {
                        text: mode.modelData
                        color: mode.index === inspector.goal ? inspector.accent : inspector.ink
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                        verticalAlignment: Text.AlignVCenter
                        horizontalAlignment: Text.AlignHCenter
                    }
                }
            }
        }
        Option { visible: !inspector.folded; title: "Bộ OCR"; field: "engine"; objectName: "engineChoice"; model: inspector.engines; currentIndex: inspector.engine }
        Option { title: "Ngôn ngữ"; field: "language"; visible: inspector.available && !inspector.folded; model: inspector.languages; currentIndex: inspector.language }
        Option { title: "Bộ lọc"; field: "filter"; visible: inspector.available && !inspector.folded; model: inspector.filters; currentIndex: inspector.filtering }
        Text {
            id: helpLine
            visible: !inspector.reviewing
            text: inspector.help
            width: parent.width
            font.pixelSize: 12
            wrapMode: Text.Wrap
            color: inspector.available ? inspector.muted : inspector.accent
        }
        Button {
            id: summary
            objectName: "ocrSummary"
            visible: inspector.reviewing
            width: parent.width
            height: 30
            text: inspector.folded ? (inspector.engines[inspector.engine] || "OCR") +
                  (inspector.available ? " · " + inspector.languages[inspector.language] +
                    " · " + inspector.filters[inspector.filtering] : "") : "Thu gọn cài đặt OCR"
            Accessible.name: inspector.folded ? "Cài đặt OCR " + text : text
            onClicked: inspector.expanded = !inspector.expanded
            ToolTip.visible: hovered
            ToolTip.text: text
            background: Rectangle {
                radius: 5
                color: Qt.alpha(inspector.ink, summary.hovered ? 0.10 : 0.05)
                border.color: summary.visualFocus ? inspector.accent : "transparent"
            }
            contentItem: Text {
                text: (inspector.folded ? "⌄   " : "⌃   ") + summary.text
                font.pixelSize: 12
                color: inspector.ink
                elide: Text.ElideRight
                verticalAlignment: Text.AlignVCenter
            }
        }
    }
}
