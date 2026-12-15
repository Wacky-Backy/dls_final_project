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
scripts/quantize_onnx.py      INT8 запроса через ONNX; старый quantization.json не трогает
scripts/reproduce.py          smoke: тесты и самопоиск по полному индексу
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

Проверка без пересчёта корпуса:

```bash
python scripts/reproduce.py smoke
```

На pc36 эта команда проходит 11 тестов и проверяет, что в индексе 520 000 векторов и ближайший к первой строке — она сама.

## Результаты

Числа лежат в `results/experiments.jsonl`. Разбор и доверительные интервалы — в `docs/experiment_log.md` и `docs/zashchita.md`.

На треке A nDCG@10 точного MiniLM — 0,0127 на dev и 0,0144 на test. Метка `similar_books` слабо совпадает с текстом. HNSW M=32, efSearch=128 на test отличается от точного на −0,00005, 95% интервал накрывает нуль. ANN Recall@10 = 0,969. Поиск по индексу: медиана 0,84 мс против 30,8 мс. Короткий запрос Track B целиком, с кодированием: медиана 6,0 мс.

BGE-small на test от MiniLM не отличается (интервал накрывает нуль). Гибрид BM25 и dense на test тоже не отделяется от чистого dense, на контрольной выборке прирост есть и интервал нуль не накрывает. Это прирост по метке графа: часть соседей `similar_books` находится только лексически. На коротком запросе гибрид медленнее из-за BM25, медиана 125 мс против 6 мс у HNSW.

PCA 320 и 256 проходят 98% качества на dev и на test остаются около 93%. IVF-PQ занимает 31 МБ и надёжно хуже. Поканальный ONNX INT8 ускоряет CPU-кодирование с 6,5 до 1,6 мс и снижает nDCG. Запись `results/quantization.json` — холостой прогон torch, не этот результат.

Рабочая точка: MiniLM, 384 измерения, HNSW, efSearch=128. Четыре конфигурации (качество, задержка, память, баланс) и почему остальные не выбраны — в `docs/zashchita.md`.

Трек B по-прежнему без оценок. Новые пары для разметки, поверх старых 801, лежат в `evaluation/annotations/track_b_pool_extra.csv`. Ключ рядом не открывать, пока оценки не проставлены.

## Команда

Состав и кто что делал допишем перед защитой.
