import mediapipe as mp
import cv2, os
import webvtt
import torch

from preprocessing.language_normaliser import TextNormaliser
from preprocessing.process_landmarks import handle_landmarks
from preprocessing.subtitleTokenizer import Tokenizer
from BSLTranslator import BSLEncoder, BSLDecoder
import subtitle_frequency_extractor

def process_video(file_path, timestamps, subtitles, encoder, decoder, holistic, tokenizer, step=1):
    '''
        Landmarks and trains the model using a video between timestamps

        file_path: path of the file to be processed
        timestamps: list of two elements, start and end time of the video to be processed
        subtitles: the translation of the video in string format
        encoder: encoder model for BSL to machine representation
        decoder: decoder model for machine representation to English
        holistic: pre-loaded landmark plotting tool
        tokenizer: tokeniser object for converting subtitles to vector format
        step: n number of frames to skip between each processed frame
    '''

    # Creates the objective tensor
    target_tensor = torch.tensor(tokenizer.tokenize_subtitles(subtitles), dtype=torch.long).unsqueeze(0)

    # Loads in the video
    cap = cv2.VideoCapture(file_path)
    [start_time, end_time] = timestamps # Should be in ms
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    while cap.isOpened():
        # Only processes every nth frame (default step is 1 i.e. every frame)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step == 0: 
            ret, frame = cap.read()
            if not ret:
                print("Not ret")
                break

            if cap.get(cv2.CAP_PROP_POS_MSEC) > end_time:  # Stop when reaching the end time
                break

            # Landmarking process
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)

            # Learning process
            input_tensor = handle_landmarks(results)

            encoder.optimiser.zero_grad()
            decoder.optimiser.zero_grad()

            encoder_outputs, (hidden, cell) = encoder(input_tensor)
            decoder_input = torch.zeros(1, 1, dtype=torch.long).to(input_tensor.device) # TODO: check this
            loss = 0

            for i in range(target_tensor.size(1)):
                output, hidden, cell = decoder(decoder_input, hidden, cell, encoder_outputs)
                loss += encoder.criterion(output, target_tensor[:, i])

                if torch.rand(1).item() < 0.5: #teacher_forcing_ratio:
                    decoder_input = target_tensor[:, i].unsqueeze(1)
                else:
                    decoder_input = output.argmax(1).unsqueeze(1)
                # TODO: check this code block
        
            loss.backward()
            encoder.optimizer.step()
            decoder.optimizer.step()

    # Saves the learnt weights to file after each run
    encoder.save_weights()
    decoder.save_weights()

    cap.release()
    cv2.destroyAllWindows()


def process_limited_vocab_videos(n=1000):
    '''
        Processes videos with subtitles containing only the n most frequent words
    '''
    normaliser = TextNormaliser()

    if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")):
        subtitle_frequency_extractor.get_limited_vocab(n=n)

    with open(os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv"), "r") as vocab_file:
        vocabulary = [line.replace("\n", "").split(",")[0] for line in vocab_file.readlines()]
        tokenizer = Tokenizer(vocabulary)

    encoder = BSLEncoder()
    decoder = BSLDecoder()

    # Loads the landmarking model
    with mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
        subtitle_files = os.listdir(subtitle_path)
        # If previous learning is detected, skip to the first unprocessed video
        if os.path.exists(os.path.join(os.getcwd(), "data\\most_recent_video.txt")) and encoder.loaded_weights and decoder.loaded_weights:
            with open(os.path.join(os.getcwd(), "data\\most_recent_video.txt"), "r") as file:
                last_video = file.read()
                last_video_index = subtitle_files.index(last_video)
                subtitle_files = subtitle_files[last_video_index:]

        # Processes the sections of each video which have subtitles containing only the reduced vocab
        for subtitle_file in subtitle_files:
            for sub in webvtt.read(os.path.join(subtitle_path, subtitle_file)):
                subtitle = normaliser.normalize_text(sub.text)
                if all([word in vocabulary for word in subtitle.split(" ")]):
                    process_video(os.path.join("", subtitle_file.split(".")[0] + ".mp4"),
                                    [sub.start, sub.end],
                                    subtitle,
                                    encoder,
                                    decoder,
                                    holistic,
                                    tokenizer)
                    # Save the most recent video processed to a text file
                    with open(os.path.join(os.getcwd(), "data\\most_recent_video.txt"), "w") as file:
                        file.write(subtitle_file.split(".")[0] + ".mp4")