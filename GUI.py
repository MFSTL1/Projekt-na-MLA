
import multiprocessing as mp
from queue import Empty

import cv2
import re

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
    QSpinBox,
    QCheckBox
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

        self.worker = None
        self.output_queue = None
        self.stop_event = None

        self.detectionDelay = 1
        self.latest_prediction = None
        self.last_appended_prediction = None

        self.current_pixmap = None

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
        self.transcriptTextBox = QLabel("Text:")
        self.transcriptTextBox.setWordWrap(True)
        self.transcriptTextBox.setStyleSheet("font-size: 16px;")
        self.delay_label = QLabel("Detection delay (seconds):")

        self.delay_box = QSpinBox()
        self.delay_box.setRange(1, 60)
        self.delay_box.setValue(self.detectionDelay)
        self.delay_box.setSuffix(" sec")
        self.delay_box.valueChanged.connect(
            self.set_detection_delay
        )

        # Buttons
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start_worker)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_worker)
        self.stop_button.setEnabled(False)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clearTextBox)

        self.show_cleaned_checkbox = QCheckBox(
            "Show cleaned prediction"
        )
        self.show_cleaned_checkbox.setChecked(False)
        self.show_cleaned_checkbox.toggled.connect(
            self.update_prediction_display
        )

        self.current_original_prediction = "No prediction"
        self.current_cleaned_prediction = "No prediction"

        # Layout
        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Input source:"))
        source_layout.addWidget(self.source_box)
        source_layout.addWidget(self.browse_button)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.clear_button)

        delay_layout = QHBoxLayout()
        delay_layout.addWidget(self.delay_label)
        delay_layout.addWidget(self.delay_box)
        delay_layout.addStretch()

        layout = QVBoxLayout()
        layout.addLayout(source_layout)
        layout.addWidget(self.video_label, stretch=1)
        layout.addWidget(self.prediction_label)
        layout.addWidget(self.show_cleaned_checkbox)
        layout.addWidget(self.fps_label)
        layout.addLayout(delay_layout)
        layout.addWidget(self.transcriptTextBox)
        layout.addLayout(button_layout)
        
        
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

        # GUI queue polling
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_preview)
        self.timer.start(15)

        self.transcript_timer = QTimer(self)
        self.transcript_timer.timeout.connect(self.update_transcript)
        self.transcript_timer.setInterval(
            int(self.detectionDelay * 1000)
        )

    def source_changed(self, selection):
        self.browse_button.setEnabled(
            selection == "Video file"
        )

    def set_detection_delay(self, value):
        self.detectionDelay = value

        self.transcript_timer.setInterval(
            self.detectionDelay * 1000
        )
    def clearTextBox(self):
        self.transcriptTextBox.setText("Text:")
        self.latest_prediction = None
        self.last_appended_prediction = None

    def update_prediction_display(self):
        if self.show_cleaned_checkbox.isChecked():
            self.prediction_label.setText(
                self.current_cleaned_prediction
            )
        else:
            self.prediction_label.setText(
                self.current_original_prediction
        )


    def update_transcript(self):
        if self.latest_prediction is None:
            return

        if self.latest_prediction == self.last_appended_prediction:
            return

        current_text = self.transcriptTextBox.text()

        self.transcriptTextBox.setText(
            current_text + " " + self.latest_prediction
        )

        self.last_appended_prediction = self.latest_prediction

    def clean_prediction(self, prediction):
        # Remove confidence percentages, e.g. (98.5%)
        prediction = re.sub(
            r"\s*[\(\[]?\d+(?:\.\d+)?\s*%\s*[\)\]]?",
            "",
            prediction
        )

        prediction = prediction.rstrip(" :,-")

        return prediction.strip()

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
        self.latest_prediction = None
        self.last_appended_prediction = None

        self.transcript_timer.setInterval(
            self.detectionDelay * 1000
        )

        self.transcript_timer.start()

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
            prediction = latest_message["prediction"]
            self.current_original_prediction = prediction
            self.current_cleaned_prediction = self.clean_prediction(prediction)

            # Display whichever version is selected.
            self.update_prediction_display()

            self.fps_label.setText(
                f"FPS: {latest_message['fps']:.1f} "
                f"| Hands: {latest_message['hands']}"
            )

            # Always use the cleaned prediction for the transcript.
            if prediction != "No sign detected":
                if self.current_cleaned_prediction:
                    self.latest_prediction = self.current_cleaned_prediction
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
        self.transcript_timer.stop()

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
