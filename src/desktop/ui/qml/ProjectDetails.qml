pragma ComponentBehavior: Bound
import QtQuick
StudioItem {
    id: details
    signal browse()
    signal openProject()
    signal configure()
    Rectangle { anchors.fill: parent; color: details.surface; radius: 7 }
    Column {
        x: 17; y: 14; spacing: 10
        width: parent.width - 34
        Text { text: "Dự án"; color: details.accent; font.pixelSize: 15; font.bold: true }
        Rectangle { width: parent.width; height: 1; color: Qt.alpha(details.muted,.2) }
        Repeater {
            model: ["Tên", "Độ phân giải", "Tốc độ khung hình", "Tệp nguồn"]
            delegate: Item {
                required property int index
                required property string modelData
                width: parent.width; height: 20
                Text { text: parent.modelData; color: details.muted; font.pixelSize: 12 }
                Text { x: parent.width*.51; text: ["Dự án mới","Theo video gốc","Theo video gốc","0"][parent.index]; color: details.ink; font.pixelSize: 12 }
            }
        }
        Rectangle { width: parent.width; height: 1; color: Qt.alpha(details.muted,.2) }
        Repeater {
            model: ["Mở dự án Sakai", "Thiết lập nhận diện"]
            delegate: Rectangle {
                required property string modelData
                required property int index
                width: parent.width; height: 34; radius: 6
                color: Qt.alpha(details.accent, hover.containsMouse ? .22 : .09)
                Text { anchors.centerIn: parent; text: parent.modelData; color: details.ink; font.pixelSize: 12 }
                MouseArea { id: hover; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: parent.index ? details.configure() : details.openProject() }
            }
        }
    }
}
