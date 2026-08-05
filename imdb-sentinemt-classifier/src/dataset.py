from etl import prepare_data
from collections import Counter
X_train, X_test, y_train, y_test = prepare_data("../data/IMDB Dataset.csv")
X_train.str.split().str.len().quantile([0.9,0.95,0.99])

tokenizer = X_train.str.split()

word_list = []
for review in tokenizer:
    for word in review:
        word_list.append(word)

Counter(word_list)

