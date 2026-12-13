import numpy as np
import pandas as pd


def metrics(top, targets, k=10):
    # targets содержит и те статьи, которых нет в списках.
    total = targets.groupby('user').size()
    first = top.groupby('user').head(k).copy()
    first['rank'] = first.groupby('user').cumcount() + 1
    hits = first.merge(targets[['user', 'item']], on=['user', 'item'])
    hits['gain'] = 1 / np.log2(1 + hits['rank'])
    dcg = hits.groupby('user').gain.sum().reindex(total.index, fill_value=0)
    found = hits.groupby('user').size().reindex(total.index, fill_value=0)
    ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
    return {f'NDCG@{k}': (dcg / ideal[total.clip(upper=k) - 1]).mean(),
            f'Recall@{k}': (found / total).mean()}


def group_ndcg(rows, score):
    data = rows[['group', 'item', 'rating', score]].rename(columns={'group': 'user'})
    ranked = data.sort_values([score, 'item'], ascending=[False, True])
    return metrics(ranked, data[data.rating == 1])['NDCG@10']


def eligible(positives, known, seeds, n_users):
    # Пользователь без попаданий остаётся в оценке, если у него есть цель и опора.
    in_catalog = positives[positives.item >= 0]
    new = in_catalog.merge(known[['user', 'item']], on=['user', 'item'], how='left_anti')
    valid = new[new.user.isin(seeds.user)]
    counts = pd.DataFrame([
        [n_users, len(positives)],
        [positives.user.nunique(), len(positives)],
        [in_catalog.user.nunique(), len(in_catalog)],
        [new.user.nunique(), len(new)],
        [valid.user.nunique(), len(valid)]
    ], columns=['Пользователи', 'Цели'], index=[
        'Подвыборка', 'Есть единицы', 'В каталоге', 'Вне истории', 'Есть опора'
    ])
    counts[['Убрано пользователей', 'Убрано целей']] = -counts.diff().fillna(0).astype(int)
    return valid, counts
