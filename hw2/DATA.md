# Данные Дзена

Гудков Денис Андреевич

[Скачать архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

## Запуск

Команды выполняются из корня репозитория. Для запуска подойдут Python 3.12 и CPU.

```bash
cd hw2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL 'https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz' -o data/zen_dataset.tar.gz
tar -xzf data/zen_dataset.tar.gz -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
python prepare.py
python -m jupyter lab experiments.ipynb
```

В Jupyter выберите ядро созданного окружения и выполните все ячейки сверху вниз. При повторном запуске достаточно открыть ноутбук. Подготовленные файлы останутся в папке `data`.

## Что делает подготовка

В полном train 75 910 пользователей, 104 503 статьи и 42 185 503 оценки. Из `user_ratings.gz` возьмём пользователей, у которых `userId` делится на пять. Получается 15 218 пользователей, 104 005 статей и 8 373 853 оценки.

Скрипт `prepare.py` сохраняет обучающие оценки в `train.parquet`, исходные словари `testRatings` в `test.parquet`, размеры выборок в `sizes.csv`. Заголовки и тексты ноутбук читает прямо из `item_meta.gz`.
