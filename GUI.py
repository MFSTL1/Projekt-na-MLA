
import multiprocessing as mp
from queue import Empty

import cv2

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QTimer

import handler as hd
import sys



def convert_frame_to_pixmap(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    height, width, channels = rgb.shape

    image = QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888,
    ).copy()

    return QPixmap.fromImage(image)


class MainWindow(QMainWindow):

    def __init__(self,classifier_path=None):
        super().__init__()

        self.classifier_path = (
            classifier_path or hd.DEFAULT_CLASSIFIER_PATH
        )

        self.setWindowTitle("Hand Gesture Recognition")
        self.resize(900, 700)

        # Multiprocessing objects
        self.worker = None
        self.output_queue = None
        self.stop_event = None

        # Store the most recently received frame
        self.current_pixmap = None

        # Source selection
        self.source_box = QComboBox()
        self.source_box.addItems(["Webcam", "Video file"])
        self.source_box.currentTextChanged.connect(
            self.source_changed
        )

        self.browse_button = QPushButton("Browse video")
        self.browse_button.clicked.connect(self.browse_video)
        self.browse_button.setEnabled(False)

        self.video_path = None

        # Video display
        self.video_label = QLabel("Select a source and press Start")
        self.video_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.video_label.setMinimumSize(640, 360)
        self.video_label.setStyleSheet(
            "background-color: #202020; color: white;"
        )

        # Classification output
        self.prediction_label = QLabel("No prediction")
        self.prediction_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.prediction_label.setStyleSheet(
            "font-size: 24px; font-weight: bold;"
        )

        # FPS display
        self.fps_label = QLabel("FPS: --")

        # Buttons
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start_worker)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_worker)
        self.stop_button.setEnabled(False)

        # Layout
        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Input source:"))
        source_layout.addWidget(self.source_box)
        source_layout.addWidget(self.browse_button)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)

        layout = QVBoxLayout()
        layout.addLayout(source_layout)
        layout.addWidget(self.video_label, stretch=1)
        layout.addWidget(self.prediction_label)
        layout.addWidget(self.fps_label)
        layout.addLayout(button_layout)

        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

        # GUI queue polling
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_preview)
        self.timer.start(15)

    def source_changed(self, selection):
        self.browse_button.setEnabled(
            selection == "Video file"
        )

    def browse_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select video",
            "",
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )

        if path:
            self.video_path = path

    def start_worker(self):
        if self.worker is not None and self.worker.is_alive():
            return

        # Select processing source
        if self.source_box.currentText() == "Webcam":
            source = {
                "type": "camera",
                "camera_index": 0,
            }
        else:
            if not self.video_path:
                self.prediction_label.setText(
                    "Please select a video first."
                )
                return

            source = {
                "type": "video",
                "path": self.video_path,
            }

        ctx = mp.get_context("spawn")

        self.output_queue = ctx.Queue(maxsize=2)
        self.stop_event = ctx.Event()

        self.worker = ctx.Process(
            target=hd.vision_worker,
            args=(
                source,
                self.output_queue,
                self.stop_event,
                None,
                self.classifier_path,
            ),
            daemon=True
        )

        self.worker.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

        self.prediction_label.setText("Waiting for detection...")
        self.timer.start(15)

    def update_preview(self):
        if self.output_queue is None:
            return

        latest_message = None

        # Consume pending messages, keeping the newest frame.
        while True:
            try:
                latest_message = self.output_queue.get_nowait()
            except Empty:
                break

        if latest_message is None:
            # Check whether the worker exited unexpectedly.
            if self.worker is not None and not self.worker.is_alive():
                self.stop_worker()
                self.prediction_label.setText(
                    "Processing stopped."
                )
            return

        if latest_message["type"] == "frame":

            frame = latest_message["image"]

            self.current_pixmap = convert_frame_to_pixmap(frame)

            self.display_frame()

            self.prediction_label.setText(
                latest_message["prediction"]
            )

            self.fps_label.setText(
                f"FPS: {latest_message['fps']:.1f} "
                f"| Hands: {latest_message['hands']}"
            )
        if latest_message["type"] == "error":
            self.prediction_label.setText(
                f"Error: {latest_message['message']}"
            )
            self.stop_worker()
            return

    def display_frame(self):
        if self.current_pixmap is None:
            return

        self.video_label.setPixmap(
            self.current_pixmap.scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.display_frame()

    def stop_worker(self):
        self.timer.stop()

        if self.worker is not None:
            if self.worker.is_alive():
                if self.stop_event is not None:
                    self.stop_event.set()
                self.worker.join(timeout=3)

                if self.worker.is_alive():
                    self.worker.terminate()
                    self.worker.join()

            self.worker.close()
            self.worker = None

        if self.output_queue is not None:
            while True:
                try:
                    self.output_queue.get_nowait()
                except Empty:
                    break
            self.output_queue.cancel_join_thread()
            self.output_queue.close()
            self.output_queue = None

        self.stop_event = None

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def closeEvent(self, event):
        self.stop_worker()
        event.accept()


def run_gui(classifier_path = None):
    app = QApplication(sys.argv)
    window = MainWindow(classifier_path=classifier_path)
    window.show()

    return app.exec()
