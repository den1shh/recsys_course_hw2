import faiss
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def neighbors(vectors, k):
    faiss.omp_set_num_threads(1)
    index = faiss.IndexHNSWFlat(vectors.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 128
    index.add(vectors)
    _, ids = index.search(vectors, k + 1)
    pairs = pd.DataFrame({'anchor': np.arange(len(ids)).repeat(k + 1), 'item': ids.ravel()})
    return pairs[pairs.anchor != pairs.item].groupby('anchor').head(k)


def dot_pairs(x, y, left, right):
    # Берём только нужные пары. У текстов миллионы ненулевых признаков.
    scores = np.empty(len(left), dtype='float32')
    for start in range(0, len(left), 10000):
        part = slice(start, start + 10000)
        a = x[left[part]]
        b = y[right[part]]
        if isinstance(a, np.ndarray):
            scores[part] = (a * b).sum(axis=1)
        else:
            scores[part] = a.multiply(b).sum(axis=1).A1
    return scores


def make_pairs(history, meta, seed, k_als=80, k_text=20):
    n = len(meta)
    shape = (n, history.user.max() + 1)
    likes = history[history.rating == 1]
    x = csr_matrix((np.ones(len(likes), dtype='float32'), (likes.item, likes.user)), shape=shape)
    views = csr_matrix((np.ones(len(history), dtype='float32'), (history.item, history.user)), shape=shape)

    model = AlternatingLeastSquares(factors=64, regularization=0.1, alpha=20,
                                    iterations=15, random_state=seed, num_threads=4)
    model.fit(x.T.tocsr(), show_progress=False)
    als = normalize(model.item_factors)

    tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=3, dtype=np.float32)
    titles = tfidf.fit_transform(meta.title)
    text = normalize(TruncatedSVD(96, random_state=seed).fit_transform(titles))

    pairs = pd.concat([neighbors(als, k_als), neighbors(text, k_text)])
    pairs = pairs.drop_duplicates(ignore_index=True).astype('int32')
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    counts = x.sum(axis=1).A1
    shown = views.sum(axis=1).A1

    pairs['als'] = dot_pairs(als, als, a, b)
    pairs['title'] = dot_pairs(titles, titles, a, b)
    pairs['common'] = dot_pairs(x, x, a, b)
    pairs['cosine'] = pairs.common / np.sqrt(counts[a] * counts[b])
    pairs['likes'] = counts[b]
    pairs['views'] = shown[b]
    pairs['rate'] = counts[b] / shown[b]
    # Сглаживаем долю лайков кандидата среди тех, кому понравилась опора.
    audience = dot_pairs(x, views, a, b)
    pairs['conditional'] = (pairs.common + 5 * pairs.rate) / (audience + 5)
    return pairs, model


def text_labels(meta, pairs, seed, min_word=0.05, min_topic=0.35):
    # Текст статьи нужен только для разметки. В модели идут заголовки и оценки.
    vectorizer = TfidfVectorizer(min_df=4, max_df=0.15, sublinear_tf=True, dtype=np.float32)
    words = vectorizer.fit_transform(meta.content.str[:2000])
    topics = normalize(TruncatedSVD(96, random_state=seed).fit_transform(words))
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    lexical = dot_pairs(words, words, a, b)
    semantic = dot_pairs(topics, topics, a, b)
    return (lexical >= min_word) & (semantic >= min_topic)


def user_features(pool, history, model):
    # Обновляем векторы пользователей, оставляя векторы статей прежними.
    likes = history[history.rating == 1]
    items = model.item_factors
    x = csr_matrix((np.ones(len(likes), dtype='float32'), (likes.user, likes.item)),
                   shape=(history.user.max() + 1, len(items)))
    users = model.recalculate_user(np.arange(x.shape[0]), x)
    directions = normalize(items)
    profile = normalize(x @ directions)

    u, i = pool.user.to_numpy(), pool.item.to_numpy()
    pool['personal'] = dot_pairs(users, items, u, i)
    pool['profile'] = dot_pairs(profile, directions, u, i)
