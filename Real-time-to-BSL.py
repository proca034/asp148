import sys
import cv2
import os
import mediapipe as mp
import numpy as np

from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QLineEdit, QPushButton, QFileDialog, QTextEdit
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
        self.image_label = QLabel(self)
        self.video_width = 640
        self.video_height = 480
        self.image_label.setFixedSize(self.video_width, self.video_height)

        self.text_field = QTextEdit(self)
        self.text_field.setText("")
        self.text_field.setReadOnly(True)
        self.text_field.setMinimumHeight(80)

        self.translate_button = QPushButton("Load file", self)
        self.translate_button.clicked.connect(self.translate_from_file)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.text_field)
        layout.addWidget(self.translate_button)
        self.setLayout(layout)

        self.setWindowTitle("BSL to text converter")

        self.timer = QTimer()
        self.timer.timeout.connect(self.process_incoming_image)
        self.timer.start(30)

        self.setFixedSize(684, 674)

    def process_incoming_image(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
        
        # Scale while maintaining aspect ratio
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_frame = cv2.resize(frame, (new_w, new_h))
        
        # Create black background using numpy zeros array (black image)
        bordered_frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Compute centering
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        bordered_frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_frame
        
        return bordered_frame

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

    def translate_from_file(self):
        options = QFileDialog.Options()
        file, _ = QFileDialog.getOpenFileName(self, "Select File to Translate", "", "MP4 Files (*.mp4);;All Files (*)", options=options)
        
        if file:
            self.text_field.setText(self.translator.translate_from_file(file)[:10])
            self.cap.release()
            self.cap = cv2.VideoCapture(file)
            self.timer.start(30)

    def load_vocab(self):
        with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
            return {line.strip().split(",")[0] for line in vocab_file}

app = QApplication(sys.argv)
window = LiveImageViewer()
window.show()
sys.exit(app.exec_())
