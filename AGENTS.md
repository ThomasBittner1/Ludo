# Python imports

- Use simple module imports, such as `import pathlib` and `import iphone_camera`.
- Access classes, functions, and constants through their module, such as `pathlib.Path` and `iphone_camera.IPhoneCamera`.
- Do not import individual names, use wildcard imports, or alias modules.
- The only exception is PyQt5: import its modules using `from PyQt5 import QtCore`, `from PyQt5 import QtGui`, and `from PyQt5 import QtWidgets`.
- Qualify PyQt5 members too: use `QtCore.Qt`, `QtGui.QPainter`, and `QtWidgets.QWidget` instead of importing those names directly.
- Don't change commands.txt
- Don't create unittests unless specifically told to

# Board design scripts

- Do not modify `game/setup/old_colors_design_board.py` unless explicitly instructed by the user.
