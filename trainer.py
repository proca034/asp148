import torch

def train(subtitle, landmarks, encoder, decoder, tokenizer):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        subtitle = tokenizer.pad(subtitle) # Adds start and end tokens

        target_tensor = torch.tensor(tokenizer.tokenize_subtitles(subtitle), dtype=torch.long).unsqueeze(0).to(device)

        input_tensor = torch.stack(landmarks, dim=0).squeeze(1).to(device)  # Shape: (seq_len, 300)

        encoder_outputs = encoder(input_tensor).squeeze(0)

        batch_size, target_length = target_tensor.shape
        loss = 0
        decoder_input = torch.tensor([[tokenizer.token_to_id[tokenizer.start_token]]], dtype=torch.long).to(device)

        encoder.optimizer.zero_grad()
        decoder.optimizer.zero_grad()

        for i in range(target_length - 1):
            decoder_output = decoder(decoder_input, encoder_outputs)

            end_penalty_factor = 1.5
            current_loss = decoder.criterion(decoder_output.squeeze(1), target_tensor[:, i + 1])
            wrong_end_prediction = (target_tensor[:, i + 1] != tokenizer.end_token_index) & (decoder_output.argmax(dim=-1) == tokenizer.end_token_index)
            current_loss[wrong_end_prediction] *= end_penalty_factor
            loss += current_loss

            if torch.rand(1).item() < 0.75:
                decoder_input = target_tensor[:, i + 1].unsqueeze(1)
            else:
                decoder_input = decoder_output.argmax(dim=-1)

        loss.backward()
        encoder.optimizer.step()
        decoder.optimizer.step()

    except Exception as e:
        ()
        # print(e)
        # input(f'subtitle: {subtitle}')
        #input(f'landmarks: {landmarks}')
    
    return loss