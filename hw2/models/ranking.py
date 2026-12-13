from itertools import islice

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker
from scipy.sparse import csr_matrix


def relevance(pairs, labels, train_idx, params):
    features = ['als', 'title', 'cosine', 'common']
    model = CatBoostClassifier(**params)
    model.fit(pairs.loc[train_idx, features], labels[train_idx])
    return model.predict_proba(pairs[features])[:, 1].astype('float32')


def anchors(history, seed, limit=10):
    likes = history.loc[history.rating == 1, ['user', 'item']]
    sample = likes.sample(frac=1, random_state=seed).groupby('user').head(limit)
    return sample.rename(columns={'item': 'anchor'})


def rated_pairs(seeds, lists, ratings):
    rows = seeds.merge(ratings, on='user')
    rows = rows.merge(lists, on=['anchor', 'item'])
    rows['group'] = rows.groupby(['user', 'anchor']).ngroup()
    return rows.sort_values('group')


def attractiveness(rows, lists, features, params):
    # В одной группе сравниваем оценки 1 и 0 для одной опоры и пользователя.
    model = CatBoostRanker(loss_function='PairLogit', **params)
    model.fit(rows[features], rows.rating, group_id=rows.group)
    return model.predict(lists[features]).astype('float32')


def user_pool(seeds, lists, history, n_items):
    # Одну статью могут рекомендовать несколько опор. Складываем вклады по RRF.
    edges = lists[['anchor', 'item']].copy()
    edges['votes'] = 1
    for score in ['rel', 'attr']:
        if score in lists:
            rank = lists.groupby('anchor')[score].rank(ascending=False, method='first')
            edges['rrf_' + score] = (1 / (10 + rank)).astype('float32')
    seen = csr_matrix((np.ones(len(history), dtype=bool), (history.user, history.item)),
                      shape=(history.user.max() + 1, n_items))

    # По частям, чтобы не держать в памяти все пары всех пользователей.
    pools = []
    for _, batch in seeds.groupby(seeds.user // 1000):
        rows = batch.merge(edges, on='anchor')
        known = seen[rows.user.to_numpy(), rows.item.to_numpy()].A1
        unseen = rows[~known].drop(columns='anchor')
        pool = unseen.groupby(['user', 'item'], sort=False, as_index=False).sum()
        pools.append(pool)
    return pd.concat(pools, ignore_index=True)


def popular(history, counts, k=10):
    order = counts.sort_values(ascending=False).index.tolist()
    result = []
    for user, items in history.groupby('user').item:
        seen = set(items)
        unseen = (item for item in order if item not in seen)
        result.extend((user, item) for item in islice(unseen, k))
    return pd.DataFrame(result, columns=['user', 'item'])


def top_k(pool, score, k):
    ordered = pool[['user', 'item', score]].sort_values([score, 'item'], ascending=[False, True])
    return ordered.groupby('user').head(k)[['user', 'item']]
