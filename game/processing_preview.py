"""Qt preview windows and sliders for OpenCV image-processing results."""

from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets


class PreviewImage(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.source = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_image(self, image):
        height, width = image.shape[:2]
        image_format = QtGui.QImage.Format_Grayscale8 if image.ndim == 2 else QtGui.QImage.Format_BGR888
        qimage = QtGui.QImage(image.data, width, height, image.strides[0], image_format)
        self.source = QtGui.QPixmap.fromImage(qimage.copy())
        self.update_pixmap()

    def update_pixmap(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                             QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()


class ProcessingPreview(QtWidgets.QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = PreviewImage()
        layout.addWidget(self.image, 1)
        self.show()

    def add_slider(self, label, value, maximum, callback):
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, maximum)
        slider.setValue(value)
        number = QtWidgets.QSpinBox()
        number.setRange(0, maximum)
        number.setValue(value)
        slider.valueChanged.connect(number.setValue)
        number.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(callback)
        row.addWidget(slider, 1)
        row.addWidget(number)
        self.controls.addRow(label, row)

    def show_image(self, image):
        self.image.show_image(image)
