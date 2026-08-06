from etl import prepare_data
from collections import Counter
X_train, X_test, y_train, y_test = prepare_data("../data/IMDB Dataset.csv")

max_len = X_train.str.split().str.len().quantile([0.9,0.95,0.99])
splited = X_train.str.split()

word_list = []
for review in splited:
    for word in review:
        word_list.append(word)

word_counts = Counter(word_list)
min_freq = 2
most_common = word_counts.most_common()
filtered = []
for word, count in word_counts.most_common():
    if count >= min_freq:
        filtered.append((word, count))

vocab = {"<PAD>": 0, "<UNK>": 1}
for i, (word, count) in enumerate(filtered, start=2):
    vocab[word] = i
review = X_train.iloc[0].split()
indices = [vocab.get(word, vocab["<UNK>"]) for word in review]
print(indices)
print(len(review), len(indices))
print(vocab.get("asdfqwerty", vocab["<UNK>"]))





