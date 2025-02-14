import webvtt
import os, csv, string
from preprocessing.language_normaliser import TextNormaliser

def base_extract():
    try:
        base_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
        subtitle_count = {}
        file_count = len(os.listdir(base_path))

        normaliser = TextNormaliser()

        for i, subtitle_file in enumerate(os.listdir(base_path)):
            if i % 100 == 0:
                print(f'{i}/{file_count} files processed')
            for sub in webvtt.read(os.path.join(base_path, subtitle_file)):
                for word in normaliser.normalize_text(sub.text, lower=True, stop_words=True, lemmetize=True).split(" "):
                    subtitle_count[word] = subtitle_count.get(word, 0) + 1

        with open(os.path.join(os.getcwd(), "data", "subtitle_count.csv"), mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))
    except KeyboardInterrupt:
        with open(os.path.join(os.getcwd(), "data", "subtitle_count.csv"), mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))

def get_limited_vocab(n=1000):
    normaliser = TextNormaliser()

    if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count.csv")):
        base_extract()

    # Fetches the top n most common words
    with open(os.path.join(os.getcwd(), "data\\subtitle_count.csv"), "r") as file:
        words = [line.replace("\n", "").split(",") for line in file.readlines()]
        words = [term[0] for term in words[:n]]

    # Fetches all sentences containing only the top n most common words
    valid_sentences = []
    subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    for (i, file) in enumerate(os.listdir(subtitle_path)):
        if i % 100 == 0:
            print(f'{i}/{len(os.listdir(subtitle_path))} files processed')

        for sub in webvtt.read(os.path.join(subtitle_path, file)):
            subtitle = normaliser.normalize_text(sub.text, lower=True, stop_words=True, lemmetize=True)
            if all([word in words for word in subtitle.split(" ")]):
                valid_sentences.append([file, subtitle])

    # Counts the frequency of each word in the valid sentences
    subtitle_count = {}
    for (file, sentence) in valid_sentences:
        for word in sentence.split(" "):
            subtitle_count[word] = subtitle_count.get(word, 0) + 1

    # Writes the valid sentences and the word frequency to file
    with open(os.path.join(os.getcwd(), "data", "subtitle_count_restricted.csv"), mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))
    with open(os.path.join(os.getcwd(), "data", "limited_vocab_subtitles.txt"), mode="w", newline="") as subtitle_file:
        writer = csv.writer(subtitle_file)
        writer.writerows(valid_sentences)