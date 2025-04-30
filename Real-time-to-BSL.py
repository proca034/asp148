import sys
import time
import cv2
import os
import mediapipe as mp
import numpy as np

from PyQt5.QtWidgets import QApplication, QMessageBox, QLabel, QWidget, QVBoxLayout, QHBoxLayout, QSpinBox, QPushButton, QFileDialog, QTextEdit
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer

from BSLTranslator import BSLTransformer
from preprocessing.subtitleTokenizer import Tokenizer

class LiveImageViewer(QWidget):
    def __init__(self):
        super().__init__()

        self.vocab = self.load_vocab()
        self.tokenizer = Tokenizer(self.vocab)
        self.holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.translator = BSLTransformer(embed_dim=512,
                                         vocab_size=len(self.vocab),
                                         tokenizer=self.tokenizer,
                                         holistic=self.holistic)

        self.cap = cv2.VideoCapture(0)
        
        self.max_frame_rate = self.cap.get(cv2.CAP_PROP_FPS)
        if self.max_frame_rate == 0:
            self.max_frame_rate = 30

        self.frame_rate = self.max_frame_rate
        self.frame_interval = 1 / self.frame_rate
        self.last_frame_time = time.time()

        if not self.cap.isOpened():
            print("Error: Camera not found!")
        else:
            print("Camera found!")
        self.live_captioning = False
        self.current_frames = []
        self.landmarked_frames = []
        self.image_label = QLabel(self)
        self.video_width = 640
        self.video_height = 480
        self.image_label.setFixedSize(self.video_width, self.video_height)

        self.text_field = QTextEdit(self)
        self.text_field.setText("")
        self.text_field.setReadOnly(True)
        self.text_field.setMinimumHeight(80)

        self.caption_toggle = QPushButton("Start captioning", self)
        self.caption_toggle.clicked.connect(lambda: self.toggle_captioning(not self.live_captioning))

        self.mode_toggle = QPushButton("Load file", self)
        self.mode_toggle.clicked.connect(self.translate_from_file)

        self.save_button = QPushButton("Save captions to file", self)
        self.save_button.clicked.connect(self.save_captions)
        self.save_button.setFixedHeight(64)

        self.clear_button = QPushButton("Clear captions", self)
        self.clear_button.clicked.connect(self.clear_captions)
        self.clear_button.setFixedHeight(30)

        self.frame_skip_label = QLabel("Frame rate:", self)
        self.frame_skip_input = QSpinBox(self)
        self.frame_skip_input.setMinimum(10)
        self.frame_skip_input.setMaximum(int(self.max_frame_rate))
        self.frame_skip_input.setValue(int(self.frame_rate))
        self.frame_skip_input.setFixedHeight(30)
        self.frame_skip_input.setFixedWidth(100)
        self.frame_skip_input.valueChanged.connect(self.update_frame_rate)
        self.frames_skipped = 0


        button_layout = QHBoxLayout()
        button_layout.addWidget(self.caption_toggle)
        button_layout.addWidget(self.mode_toggle)

        frame_skip_layout = QHBoxLayout()
        frame_skip_layout.addWidget(self.frame_skip_label)
        frame_skip_layout.addWidget(self.frame_skip_input)

        side_button_layout = QVBoxLayout()
        side_button_layout.addWidget(self.clear_button)
        side_button_layout.addLayout(frame_skip_layout)

        bottom_buttons_layout = QHBoxLayout()
        bottom_buttons_layout.addWidget(self.save_button, 1)
        bottom_buttons_layout.addLayout(side_button_layout)

        main_layout = QVBoxLayout()
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.image_label)
        main_layout.addWidget(self.text_field)
        main_layout.addLayout(bottom_buttons_layout)

        self.setLayout(main_layout)

        self.setWindowTitle("BSL to text converter")

        self.timer = QTimer()
        self.timer.timeout.connect(self.process_incoming_image)
        self.timer.start(30)

        self.setFixedSize(684, 674)

        self.generated_captions = ""

    def update_frame_rate(self):
        self.frame_rate = self.frame_skip_input.value()
        self.frame_interval = 1 / self.frame_rate
        print(f"Updated frame rate: {self.frame_rate}, Frame interval: {self.frame_interval}")

    def clear_captions(self):
        self.text_field.setText("")
        self.generated_captions = ""

    def get_frame_skip(self):
        return self.frame_skip_input.value()

    def toggle_captioning(self, mode=None):
        if mode is not None:
            self.live_captioning = mode
        else:
            self.live_captioning = not self.live_captioning
            
        if self.live_captioning:
            self.current_frames = []
            self.caption_toggle.setText("Stop Captioning")
            self.text_field.setText("")
            self.generated_captions = ""
        else:
            self.caption_toggle.setText("Start Captioning")
            self.text_field.setText("")
            self.generated_captions = ""

    def save_captions(self):
        if self.generated_captions:
            options = QFileDialog.Options()
            file_name, _ = QFileDialog.getSaveFileName(self, "Save captions", "", "Text Files (*.txt);;All Files (*)", options=options)

            if file_name:
                with open(file_name, "w") as f:
                    f.write(self.generated_captions)
        else:
            error_msg = QMessageBox()
            error_msg.setIcon(QMessageBox.Warning)
            error_msg.setText("No captions to save.")
            error_msg.setWindowTitle("Warning")
            error_msg.exec_()

    def process_incoming_image(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if self.live_captioning:
                    current_time = time.time()
                    elapsed_time = current_time - self.last_frame_time

                    if elapsed_time < self.frame_interval:
                        return
                    self.last_frame_time = current_time

                    self.current_frames.append(frame.copy())
                    if len(self.current_frames) >= self.frame_rate:
                        self.generated_captions, self.landmarked_frames = self.translator.live_translation(self.landmarked_frames, self.current_frames, self.generated_captions)
                        
                        self.text_field.setText(self.generated_captions)
                        self.text_field.moveCursor(self.text_field.textCursor().End)
                        self.current_frames = []


                frame = self.add_black_borders(frame)
                height, width, channel = frame.shape
                bytes_per_line = 3 * width
                q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(q_image)
                self.image_label.setPixmap(pixmap)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def add_black_borders(self, frame):
        h, w, _ = frame.shape
        target_w, target_h = self.video_width, self.video_height
        
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_frame = cv2.resize(frame, (new_w, new_h))
        
        bordered_frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        bordered_frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_frame
        
        return bordered_frame

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

    def translate_from_live(self):
        self.mode_toggle.setText("Load file")
        self.mode_toggle.clicked.connect(self.translate_from_file)
        self.caption_toggle.setEnabled(True)

        if not self.cap.isOpened():
            print("Error: Could not open video capture.")
            return

        self.cap = cv2.VideoCapture(0)

        self.max_frame_rate = self.cap.get(cv2.CAP_PROP_FPS)
        if self.max_frame_rate == 0:
            self.max_frame_rate = 30

        self.frame_rate = self.max_frame_rate
        self.frame_interval = 1 / self.frame_rate
        self.last_frame_time = time.time()

        self.frame_skip_input.setMaximum(int(self.max_frame_rate))
        self.frame_skip_input.setValue(int(self.frame_rate))

    def translate_from_file(self):
        self.live_captioning = False
        self.mode_toggle.setText("Caption live")
        self.mode_toggle.clicked.disconnect()
        self.mode_toggle.clicked.connect(self.translate_from_live)
        self.toggle_captioning(False)
        self.caption_toggle.setEnabled(False)
        self.frame_skip_input.setEnabled(False)

        options = QFileDialog.Options()
        file, _ = QFileDialog.getOpenFileName(self, "Select File to Translate", "", "MP4 Files (*.mp4);;All Files (*)", options=options)
        
        if file:
            self.generated_captions = self.translator.translate_from_file(file)
            self.text_field.setText(self.generated_captions)
            self.cap.release()
            self.cap = cv2.VideoCapture(file)
            self.timer.start(30)

    def load_vocab(self):
        with open(os.path.join(os.getcwd(), "D:\Backup data\subtitle_count.csv"), "r") as vocab_file:
            return {line.strip().split(",")[0] for line in vocab_file}

app = QApplication(sys.argv)
window = LiveImageViewer()
window.show()
sys.exit(app.exec_())
