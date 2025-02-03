import sys
import cv2
import mediapipe as mp
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QLineEdit
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer

from BSLTranslator import BSLEncoder, BSLDecoder

from preprocessing.language_normaliser import TextNormaliser
from preprocessing.process_landmarks import handle_landmarks
from preprocessing.subtitleTokenizer import Tokenizer

class LiveImageViewer(QWidget):
    def __init__(self):
        super().__init__()

        self.cap = cv2.VideoCapture(0)  
        self.image_label = QLabel(self)

        self.text_field = QLineEdit(self)
        self.text_field.setText("")
        self.text_field.setReadOnly(True)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.text_field)
        self.setLayout(layout)

        self.setWindowTitle("Real time BSL to text converter")

        self.timer = QTimer()
        self.timer.timeout.connect(self.process_incoming_image)
        self.timer.start(30) # Gets a frame every 30ms (33fps), can be adjusted

    def process_incoming_image(self):
        '''
            Translates the BSL from the webcam to text
        '''
        #TODO: add BSL translation
        ret, frame = self.cap.read()
        if ret:
            # Convert BGR (OpenCV) to RGB (Qt format)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, channel = frame.shape
            bytes_per_line = 3 * width  # 3 channels (RGB)
            q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            self.image_label.setPixmap(pixmap)

    def closeEvent(self, event):
        '''
            Closes the webcam feed
        '''
        self.cap.release()
        event.accept()

app = QApplication(sys.argv)
window = LiveImageViewer()
window.show()
sys.exit(app.exec_())