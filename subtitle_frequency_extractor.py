import webvtt
import os, csv, string
from preprocessing.language_normaliser import TextNormaliser
from preprocessing.subtitleTokenizer import Tokenizer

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
                for word in normaliser.normalise_text(sub.text, lower=True, stop_words=True, lemmetise=True).split(" "):
                    subtitle_count[word] = subtitle_count.get(word, 0) + 1

        with open(os.path.join(os.getcwd(), "data", "subtitle_count.csv"), mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))
    except KeyboardInterrupt:
        with open(os.path.join(os.getcwd(), "data", "subtitle_count.csv"), mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))

def get_limited_vocab(n=100):
    normaliser = TextNormaliser()

    if not os.path.exists(os.path.join(os.getcwd(), "data\\subtitle_count.csv")):
        base_extract()

    # Fetches the top n most common words
    with open(os.path.join(os.getcwd(), "data\\subtitle_count.csv"), "r") as file:
        words = [line.replace("\n", "").split(",") for line in file.readlines()]
        words = [term[0] for term in words if int(term[-1]) >= n]

    # Fetches all sentences containing only the top n most common words
    valid_sentences = []
    subtitle_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    for (i, file) in enumerate(os.listdir(subtitle_path)):
        if i % 100 == 0:
            print(f'{i}/{len(os.listdir(subtitle_path))} files processed')

        try:
            for sub in webvtt.read(os.path.join(subtitle_path, file)):
                subtitle = normaliser.normalise_text(sub.text, lower=True, stop_words=True, lemmetise=True)
                if all([word in words for word in subtitle.split(" ")]):
                    valid_sentences.append([file, subtitle])
        except Exception: ()

    # Counts the frequency of each word in the valid sentences
    subtitle_count = {}
    for (file, sentence) in valid_sentences:
        for word in sentence.split(" "):
            subtitle_count[word] = subtitle_count.get(word, 0) + 1

    # Writes the valid sentences and the word frequency to file
    with open(os.path.join(os.getcwd(), "data", "subtitle_count_restricted.csv"), mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows([[word] for word in words])
        #writer.writerows(sorted([[subtitle, count] for subtitle, count in subtitle_count.items()], key=lambda x: x[1], reverse=True))
    with open(os.path.join(os.getcwd(), "data", "limited_vocab_subtitles.txt"), mode="w", newline="") as subtitle_file:
        writer = csv.writer(subtitle_file)
        writer.writerows(valid_sentences)

def extract_subtitle_counts():
    restricted_vocab_file = os.path.join(os.getcwd(), "data\\subtitle_count_restricted.csv")
    if not os.path.exists(restricted_vocab_file):
        get_limited_vocab()
    with open(restricted_vocab_file, "r") as vocab_file:
        vocabulary = [line.replace("\n", "").split(",")[0] for line in vocab_file.readlines()]
        tokenizer = Tokenizer(vocabulary)

    subtitle_file_path = "D:\\bobsl_v1_4_subtitles\\bobsl\\v1.4\\original_data\\subtitles\\audio-aligned"
    normaliser = TextNormaliser()

    results = []
    i = 0
    subtitle_file_list = os.listdir(subtitle_file_path)
    for subtitle_file in subtitle_file_list:
        count = 0
        try:
            for sub in webvtt.read(os.path.join(subtitle_file_path, subtitle_file)):
                subtitle = normaliser.normalise_text(sub.text, lower=True, stop_words=True, lemmetise=True)
                if all([word in vocabulary for word in subtitle.split(" ")]):
                    count += 1
        except Exception:
            ()
        results.append([subtitle_file, count])
        i += 1
        if (i%100) == 0:
            print(f'{i}/{len(subtitle_file_list)} files processed')

    with open(os.path.join(os.getcwd(), "data", "subtitle_file_count.csv"), mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(results)

def extract_data_split():
    # TODO: consider whether semantics of videos will make a difference as to frequency
    # i.e. if all instances of a word appear in test over training
    subtitle_count_file = os.path.join(os.getcwd(), "data", "subtitle_file_count.csv")
    if not os.path.exists(subtitle_count_file):
        extract_subtitle_counts()
    
    with open(subtitle_count_file, newline='') as csvfile:
        reader = csv.reader(csvfile)
        results = [[row[0], int(row[1])] for row in reader]

    total = sum([int(r[1]) for r in results])

    training_set, test_set = [], []
    current_sum = 0
    
    for file_name, count in sorted(results, key=lambda x: x[1], reverse=True):
        if current_sum + count <= (total*0.8) or not training_set:
            training_set.append((file_name, count))
            current_sum += count
        else:
            test_set.append((file_name, count))
    
    with open(os.path.join(os.getcwd(), "data", 'data_split.csv'), 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Training set", "Count", "Test set", "Count"])
        for i in range(max(len(training_set), len(test_set))):
            row = [training_set[i][0], training_set[i][1]] if i < len(training_set) else ["", ""]
            row += [test_set[i][0], test_set[i][1]] if i < len(test_set) else ["", ""]
            writer.writerow(row)



import json
from tqdm import tqdm
def main():
    aligned_landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\aligned_landmarks"
    old_aligned_landmark_dir = "C:\\Users\\adam_\\OneDrive\\Documents\\Uni\\3rd year\\Project\\asp148\\data\\old_aligned_landmarks"
    aligned_landmark_dir_b = "D:\\Backup data\\aligned_landmarks"

    t1 = [os.path.join(aligned_landmark_dir, file) for file in os.listdir(aligned_landmark_dir)]
    t2 = [os.path.join(old_aligned_landmark_dir, file) for file in os.listdir(old_aligned_landmark_dir)]
    t3 = [os.path.join(aligned_landmark_dir_b, file) for file in os.listdir(aligned_landmark_dir_b)]
    all_files = t1+t2+t3

    normaliser = TextNormaliser()

    vocab = {}

    for json_file in tqdm(all_files):
        data = json.load(open(json_file, "r"))["data"]
        if type(data) == dict:
            data = [{"subtitle": subtitle} for (subtitle, landmarks) in data.items()]
        for sub in data:
            subtitle = normaliser.normalise_text(sub["subtitle"].lower(), lower=False, stop_words=False, lemmetise=False)
            #input(f'subtitle.split(" "): {subtitle.lower().split(" ")}')
            for term in subtitle.split(" "):
                vocab[term] = vocab.get(term, 0) + 1
    with open(os.path.join(os.getcwd(), "data", "subtitle_count.csv"), mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows([[subtitle, count] for subtitle, count in vocab.items()])