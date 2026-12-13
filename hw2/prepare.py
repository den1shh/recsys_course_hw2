import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

data = Path('data')
items = set()
total = 0
users, articles, ratings = [], [], []
test = []

# Словари testRatings сохраняем как есть до финальной оценки.
with gzip.open(data / 'zen_dataset/user_ratings.gz', 'rt') as file:
    rows = csv.reader(file)
    next(rows)
    for n, (_, user, train, held_out) in enumerate(rows, 1):
        history = json.loads(train.replace("'", '"'))
        total += len(history)
        items.update(history)
        if int(user) % 5 == 0:
            users.append(np.full(len(history), int(user), dtype='int64'))
            articles.append(np.fromiter(history, dtype='int64'))
            ratings.append(np.fromiter(history.values(), dtype='int8'))
            test.append((int(user), held_out))

train = pd.DataFrame({
    'user': np.concatenate(users),
    'item': np.concatenate(articles),
    'rating': np.concatenate(ratings)
})
train.to_parquet(data / 'train.parquet', index=False)
pd.DataFrame(test, columns=['user', 'ratings']).to_parquet(data / 'test.parquet', index=False)

sizes = pd.DataFrame(
    [[n, len(items), total], [train.user.nunique(), train.item.nunique(), len(train)]],
    columns=['Пользователи', 'Объекты', 'Оценки'],
    index=['Весь train', 'Подвыборка']
)
sizes.to_csv(data / 'sizes.csv')
print(sizes)
