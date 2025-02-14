from preprocessing.process_landmarks import handle_landmarks
import cv2
import torch

def process_video(file_path, timestamps, subtitles, encoder, decoder, holistic, tokenizer, step=1):
    '''
        Processes video, extracts landmarks, and trains the model.

        file_path: path to the video
        timestamps: [start_time, end_time] in milliseconds
        subtitles: translation of the video as a string
        encoder: Transformer encoder model
        decoder: Transformer decoder model
        holistic: Mediapipe Holistic model for landmark extraction
        tokenizer: Tokenizer for converting subtitles to token vectors
        step: Process every nth frame (default 1 = every frame)
    '''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_tensor = torch.tensor(tokenizer.tokenize_subtitles(subtitles), dtype=torch.long).unsqueeze(0).to(device)

    cap = cv2.VideoCapture(file_path)
    start_time, end_time = timestamps  # time in ms
    cap.set(cv2.CAP_PROP_POS_MSEC, start_time)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    input_sequence = []

    while cap.isOpened():
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step == 0:
            ret, frame = cap.read()
            if not ret or cap.get(cv2.CAP_PROP_POS_MSEC) > end_time:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            landmark_vector = handle_landmarks(results)

            input_sequence.append(landmark_vector)

    cap.release()
    cv2.destroyAllWindows()

    if len(input_sequence) == 0:
        print("Error: No landmarks extracted from video.")
        return

    input_tensor = torch.cat(input_sequence, dim=1).T.to(device)  # Shape: (seq_len, 225)

    input_tensor = input_tensor.unsqueeze(1)
    encoder_outputs = encoder(input_tensor)
    
    batch_size, target_length = target_tensor.shape
    loss = 0
    decoder_input = torch.tensor([[tokenizer.start_token_id]], dtype=torch.long).to(device)  # Start token

    encoder.optimizer.zero_grad()
    decoder.optimizer.zero_grad()

    for i in range(target_length - 1):
        decoder_output = decoder(decoder_input, encoder_outputs)

        loss += decoder.criterion(decoder_output.squeeze(1), target_tensor[:, i + 1])

        if torch.rand(1).item() < 0.5:
            decoder_input = target_tensor[:, i + 1].unsqueeze(1)
        else:
            decoder_input = decoder_output.argmax(dim=-1).unsqueeze(1)
            
    loss.backward()
    encoder.optimizer.step()
    decoder.optimizer.step()

    encoder.save_weights()
    decoder.save_weights()