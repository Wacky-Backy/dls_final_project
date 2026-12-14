# BookMood

Найди следующую книгу по настроению, а не только по названию.

BookMood — семантический поиск по большой английской части графа книг UCSD Goodreads. Читатель описывает настроение, сюжет или троп либо выбирает книгу, которая уже нравится. Система возвращает книги из корпуса.

Курс — Deep Learning for Search, осень 2026. Вопрос: как искать по 520 000 книг, не тратя много памяти и времени и не теряя сильно в качестве относительно точного косинусного поиска.

Ответы на вопросы из задания, схема и сравнение двух проходов — в `docs/zashchita.md`. Журнал прогонов — в `docs/experiment_log.md`.

## Что лежит в репозитории

Код, тесты, метрики и графики. Сырой дамп, sqlite, матрицы эмбеддингов и файлы FAISS на диск кладутся рядом с репозиторием и в git не входят. Дамп Goodreads нам не принадлежит.

## Данные

UCSD Book Graph, книги и авторы:

- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz
- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_authors.json.gz
- Описание: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

Использованный файл книг — 2 083 197 934 байта. Авторы — 17 988 861 байт. Если пользуетесь данными, цитируйте статьи лаборатории McAuley со страницы по ссылке выше.

Из дампа оставлена одна редакция на произведение и стратифицированная выборка 520 000 (seed 42). Почему срез похож на пул, написано в `docs/zashchita.md`.

## Четыре части системы

Модель — `sentence-transformers/all-MiniLM-L6-v2`, 384 измерения. Текст книги — название и описание, без полок (`text_a`).

Хранение — SQLite с карточками и FTS5, векторы в `.npy`, индексы FAISS на диске.

Индексация — точный `IndexFlatIP` и один HNSW (M=32, efConstruction=80). IVF в `src/indexing.py` есть, в записанных прогонах не строился.

Поиск — косинус через скалярное произведение L2-нормированных векторов. Из выдачи убираются сама книга и то же произведение. BM25 по FTS5 — лексическое сравнение, не второй векторный индекс.

## Скрипты

```
scripts/download_data.py      скачать два gzip-файла
scripts/prepare_corpus.py     поток, очистка, одна редакция на work_id
scripts/encode_corpus.py      эмбеддинги MiniLM, с продолжением после обрыва
scripts/build_indexes.py      точный индекс и HNSW
scripts/evaluate.py           метрики трека A, BM25 и задержка
scripts/analyze_embeddings.py нормы, косинусы пар, PCA
scripts/quantize_encoder.py   INT8 только у кодировщика запроса
scripts/make_figures.py       графики из уже записанных json и csv
app/                          интерфейс Streamlit
```

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/prepare_corpus.py
pytest
```

Команды кодирования и оценки — в скриптах выше. Им нужен корпус, который `prepare_corpus.py` пишет в `data/corpus/books.sqlite`.

Seed равен 42.

На pc36 уже стоит CUDA-сборка torch. Не ставьте туда обычное колесо torch из PyPI: оно затрёт версию с видеокартой.

Графики из сохранённых результатов:

```bash
python scripts/make_figures.py
```

## Результаты

Качество, задержка и память лежат в `results/experiments.jsonl`.

Два прохода. Сначала точный поиск, сетка HNSW и BM25. Потом PCA до 128 и 64 и INT8 у кодировщика запроса.

На треке A nDCG@10 точного поиска — 0,013 на dev и 0,014 на test. Метка `similar_books` слабо совпадает с текстом. HNSW M=32, efSearch=128 держит это качество и даёт ANN Recall@10 = 0,965 на dev и 0,969 на test. Поиск по индексу: медиана 0,84 мс против 30,8 мс у точного. efSearch=64 быстрее, но ANN Recall@10 = 0,947 и порог 0,95 не проходит.

PCA 128 и 64 дают 85% и 79% nDCG@10 точного поиска на test. Порог 98% они не берут, приближённый индекс на них не строился. INT8 не ускорил кодирование запроса и увеличил измеренный размер модуля. Рабочая точка осталась прежней: векторы 384 и HNSW с efSearch=128.

## Команда

Состав и кто что делал допишем перед защитой.
