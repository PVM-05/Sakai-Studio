# EN: Icons added by the project, used in the same way as the built-in Fluent icons.
# VI: Biểu tượng riêng của dự án, dùng giống biểu tượng Fluent có sẵn.
import os
from enum import Enum

from qfluentwidgets import getIconColor, Theme, FluentIconBase


class MyFluentIcon(FluentIconBase, Enum):
    Stop = "stop"

    def path(self, theme=Theme.AUTO):
        relative_path = f'ui/icon/{self.value}_{getIconColor(theme)}.svg'
        # Fallback to project root directory
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(base_dir, relative_path).replace('\\', '/')
