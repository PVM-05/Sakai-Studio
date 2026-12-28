pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import ".."

StudioItem {
    id: editor
    property var captions
    property int selected: -1
    property bool writable: true
    signal committed()
    signal choose(int row)
    signal edit(int row, string text)
    readonly property int timeWidth: width > 870 ? 175 : 126
    readonly property real columnWidth: Math.max(80, (width - timeWidth - 22) / 2)
    Row {
        id: head
        objectName: "captionHeader"
        height: 28
        x: 8
        Repeater {
            model: ["CÂU  /  THỜI GIAN", "GỐC", "BẢN DỊCH"]
            delegate: Text {
                required property int index
                required property string modelData
                width: index === 0 ? editor.timeWidth : editor.columnWidth
                verticalAlignment: Text.AlignVCenter
                height: 28
                text: modelData
                font.pixelSize: 11
                font.weight: Font.DemiBold
                color: editor.muted
            }
        }
    }
    ListView {
        id: rows
        anchors { top: head.bottom; bottom: parent.bottom; left: parent.left; right: parent.right }
        clip: true
        spacing: 3
        model: editor.captions
        currentIndex: editor.selected
        keyNavigationEnabled: false
        ScrollBar.vertical: ScrollBar {}
        delegate: Rectangle {
            id: line
            required property int index
            required property int sourceRow
            required property string number
            required property string timing
            required property string original
            required property string translation
            required property string warning
            width: rows.width - 6
            height: Math.max(61, source.implicitHeight + 18, target.contentHeight + 18 + reason.height)
            radius: 5
            color: index === editor.selected ? Qt.alpha(editor.accent, 0.13) : Qt.alpha(editor.ink, 0.035)
            TapHandler {
                onTapped: {
                    editor.choose(line.sourceRow)
                    if (editor.writable) target.forceActiveFocus()
                }
            }
            Text {
                x: 8
                y: 7
                text: "#" + line.number
                font.pixelSize: 12
                color: editor.accent
            }
            Text {
                x: 8
                y: 24
                text: line.timing.replace(" --> ", "\n")
                font.family: "Consolas"
                font.pixelSize: 12
                color: editor.muted
            }
            Text {
                id: source
                x: 8 + editor.timeWidth
                y: 8
                width: editor.columnWidth - 14
                text: line.original
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                font.pixelSize: 14
                color: editor.ink
            }
            TextArea {
                id: target
                objectName: "caption" + line.sourceRow
                x: editor.timeWidth + editor.columnWidth
                y: 3
                width: editor.columnWidth
                height: line.height - reason.height - 6
                text: line.translation
                textFormat: TextEdit.PlainText
                readOnly: !editor.writable
                placeholderText: "Nhập bản dịch…"
                placeholderTextColor: editor.muted
                Accessible.name: "Bản dịch câu " + line.number
                font.pixelSize: 14
                color: editor.ink
                selectionColor: editor.accent
                selectedTextColor: editor.surface
                wrapMode: TextEdit.Wrap
                selectByMouse: true
                activeFocusOnTab: true
                property bool modified: false
                onActiveFocusChanged: {
                    if (activeFocus && editor.selected !== line.index) {
                        editor.choose(line.sourceRow)
                        forceActiveFocus()
                    } else if (!activeFocus && modified) {
                        modified = false
                        editor.committed()
                    }
                }
                onTextChanged: if (activeFocus && !readOnly && text !== line.translation) {
                    modified = true
                    editor.edit(line.sourceRow, text)
                }
                background: Rectangle {
                    radius: 5
                    color: Qt.alpha(editor.surface, 0.65)
                    border.color: target.activeFocus ? editor.accent : "transparent"
                }
            }
            Text {
                id: reason
                x: target.x + 5
                width: target.width - 10
                y: target.y + target.height
                height: text ? 18 : 0
                text: line.warning
                elide: Text.ElideRight
                textFormat: Text.PlainText
                font.pixelSize: 11
                color: editor.dark ? "#ffc378" : "#944600"
            }
        }
    }
}
