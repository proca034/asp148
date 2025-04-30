import torch, keyboard, os
import pandas as pd
import torch.nn as nn

from salsa.SaLSA import SaLSA


def train(subtitle, landmarks, encoder, decoder, tokenizer):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        subtitle = tokenizer.pad(subtitle)  # Adds start and end tokens
        subtitle = tokenizer.tokenize_subtitles(subtitle)  # Tokenizes the padded subtitle

        if len(subtitle) < 5:
            return 0

        target_tensor = torch.tensor(subtitle[1:], dtype=torch.long).to(device)
        input_tensor = torch.stack(landmarks, dim=0).squeeze(1).to(device)  # Ensure landmarks are on the same device
        decoder_input = torch.tensor(subtitle[:-1], dtype=torch.long).to(device)
        decoder_input = decoder_input.unsqueeze(0).to(device)  # Ensure decoder input is on the same device

        input(f'decoder_input.shape: {decoder_input.shape}')

        input_tensor = input_tensor.unsqueeze(0)

        encoder.optimiser.zero_grad()
        decoder.optimiser.zero_grad()

        encoder_outputs = encoder(input_tensor)
        encoder_outputs = encoder_outputs.to(device)  # Ensure encoder outputs are on the same device
        decoder_output = decoder(decoder_input, encoder_outputs).squeeze(0)

        loss = decoder.criterion(decoder_output, target_tensor)

        if torch.isnan(loss) or loss > 1000:
            print(f'Skipping unstable loss: {loss.item()}')
            return torch.tensor(0.0, device=device)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
        encoder.optimiser.step()
        decoder.optimiser.step()

        return loss.detach()
    except Exception as e:
        print(f"Error during train(): {e}")
        return 0

def batch_train(subtitles, landmarks_batch, encoder, decoder, tokenizer, device):
    try:
        tokenized = []
        decoder_inputs = []
        targets = []
        filtered_landmarks_batch = []

        for subtitle, landmark in zip(subtitles, landmarks_batch):
            padded = tokenizer.pad(subtitle)
            tokens = tokenizer.tokenize_subtitles(padded)
            if len(tokens) < 5:
                continue  # skip BOTH subtitle and landmark if invalid
            tokenized.append(tokens)
            filtered_landmarks_batch.append(landmark)

        if len(tokenized) == 0:
            return torch.tensor(0.0, device=device), True  # handle empty batch

        max_len = max(len(t) for t in tokenized)
        for tokens in tokenized:
            padded_tokens = tokens + [tokenizer.pad_token_index] * (max_len - len(tokens))
            decoder_inputs.append(padded_tokens[:-1])
            targets.append(padded_tokens[1:])

        input_tensors = [torch.stack(lms, dim=0).squeeze(1) for lms in filtered_landmarks_batch]
        input_tensor = torch.nn.utils.rnn.pad_sequence(input_tensors, batch_first=True).to(device)
        # print(f'input_tensor.shape: {input_tensor.shape}')
        decoder_input = torch.tensor(decoder_inputs, dtype=torch.long).to(device)
        # print(f'decoder_input.shape: {decoder_input.shape}')
        target_tensor = torch.tensor(targets, dtype=torch.long).to(device)
        # print(f'target_tensor.shape: {target_tensor.shape}')

        encoder.optimiser.zero_grad()
        decoder.optimiser.zero_grad()

        encoder_outputs = encoder(input_tensor)
        # print(f'encoder_outputs.shape: {encoder_outputs.shape}')
        decoder_output = decoder(decoder_input, encoder_outputs)
        # print(f'decoder_output.shape: {decoder_output.shape}')

        # input()

        loss = decoder.criterion(decoder_output.view(-1, decoder_output.size(-1)), target_tensor.view(-1))

        if torch.isnan(loss) or loss > 1000:
            print(f'Skipping unstable loss: {loss.item()}')
            return torch.tensor(0.0, device=device), True

        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
        encoder.optimiser.step()
        decoder.optimiser.step()

        return loss.detach(), False
    except Exception as e:
        print(f"Error in batch_train: {e}")
        return torch.tensor(0.0, device=device), True

def SaLSA_train(subtitle, landmarks, encoder, decoder, tokenizer):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        subtitle = tokenizer.pad(subtitle)
        subtitle = tokenizer.tokenize_subtitles(subtitle)

        if len(subtitle) < 5:
            return 0

        target_tensor = torch.tensor(subtitle[1:], dtype=torch.long).to(device)
        input_tensor = torch.stack(landmarks, dim=0).squeeze(1).to(device)
        decoder_input = torch.tensor(subtitle[:-1], dtype=torch.long).to(device)
        decoder_input = decoder_input.unsqueeze(0)
        input_tensor = input_tensor.unsqueeze(0)

        encoder_outputs = None
        decoder_output = None

        def closure(backwards=False):
            nonlocal encoder_outputs, decoder_output
            encoder_outputs = encoder(input_tensor)
            encoder_outputs = encoder_outputs.to(device)
            decoder_output = decoder(decoder_input, encoder_outputs).squeeze(0)
            loss = decoder.criterion(decoder_output, target_tensor)

            if torch.isnan(loss) or loss > 1000:
                print(f'Skipping unstable loss: {loss.item()}')
                return torch.tensor(0.0, device=device)

            if backwards:
                loss.backward()

            return loss

        encoder.SaLSA_optimiser.zero_grad()
        decoder.SaLSA_optimiser.zero_grad()

        loss = closure(backwards=True)

        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)

        encoder.SaLSA_optimiser.step(closure=lambda: closure(backwards=False))
        decoder.SaLSA_optimiser.step(closure=lambda: closure(backwards=False))

        return loss.detach()
    except Exception as e:
        print(f"Error during train(): {e}")
        return 0


def SaLSA_batch_train(batch, encoder, decoder, tokenizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sort by subtitle length
    batch.sort(key=lambda x: len(x[0]), reverse=True)

    all_input_tensors = []
    all_decoder_inputs = []
    all_target_tensors = []

    max_seq_len = 0
    max_frame_len = 0

    for subtitle, landmarks in batch:
        landmarks = torch.tensor(landmarks, dtype=torch.float)
        if len(subtitle) < 5:
            continue
        
        subtitle = tokenizer.pad(subtitle)
        subtitle = tokenizer.tokenize_subtitles(subtitle)

        target = subtitle[1:]
        decoder_input = subtitle[:-1]

        all_decoder_inputs.append(torch.tensor(decoder_input, dtype=torch.long))
        all_target_tensors.append(torch.tensor(target, dtype=torch.long))
        all_input_tensors.append(landmarks)  # shape: (frames, 300)

        max_seq_len = max(max_seq_len, len(decoder_input))
        max_frame_len = max(max_frame_len, landmarks.shape[0])

    batch_size = len(all_decoder_inputs)
    PAD_TOKEN = tokenizer.pad_token_index

    padded_decoder_inputs = torch.full((batch_size, max_seq_len), PAD_TOKEN, dtype=torch.long)
    padded_targets = torch.full((batch_size, max_seq_len), PAD_TOKEN, dtype=torch.long)
    padded_landmarks = torch.zeros((batch_size, max_frame_len, 300), dtype=torch.float)

    for i in range(batch_size):
        dl = len(all_decoder_inputs[i])
        fl = all_input_tensors[i].shape[0]

        padded_decoder_inputs[i, :dl] = all_decoder_inputs[i]
        padded_targets[i, :dl] = all_target_tensors[i]
        padded_landmarks[i, :fl] = all_input_tensors[i]
    
    padded_decoder_inputs = padded_decoder_inputs.to(device)
    padded_targets = padded_targets.to(device)
    padded_landmarks = padded_landmarks.to(device)

    params = list(encoder.parameters()) + list(decoder.parameters()) 
    optimiser = SaLSA(params)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=tokenizer.pad_token_index)

    # Ensure padded_landmarks requires gradients
    padded_landmarks = padded_landmarks.requires_grad_()  # Ensure input requires gradients
    encoder_outputs = encoder(padded_landmarks)

    # Check if encoder outputs have gradients
    print(f"Encoder outputs requires_grad: {encoder_outputs.requires_grad}")

    def closure(backwards=True):
        optimiser.zero_grad()

        # Forward pass through the decoder
        decoder_outputs = decoder(padded_decoder_inputs, encoder_outputs)  # (B, S, V)
        B, S, V = decoder_outputs.shape

        # Ensure logits require gradients explicitly (no detach)
        logits = decoder_outputs.view(B * S, V)
        print(f"Logits requires_grad: {logits.requires_grad}")

        targets = padded_targets.view(B * S)

        print(f"Logits shape: {logits.shape}, Targets shape: {targets.shape}")

        # Use CrossEntropyLoss without reduction to ensure no issues with gradient flow
        loss = criterion(logits, targets)

        # Mean the loss explicitly to avoid any issues
        loss = loss.mean()  # make it scalar

        print(f"Loss requires_grad: {loss.requires_grad}")
        print(f"Loss grad_fn: {loss.grad_fn}")  # Should not be None if part of the graph

        if not torch.isfinite(loss):
            print("Loss is not finite:", loss)
            return loss

        # Make sure the loss is part of the computation graph
        loss = loss.mean()  # if you have a sum, average it

        # Backpropagate
        loss.backward(retain_graph=True)

        # Clip gradients
        # torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

        return loss

    # Run the optimizer step
    loss = optimiser.step(closure)
    return loss