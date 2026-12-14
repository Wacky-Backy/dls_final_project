# BookMood

Найди следующую книгу по настроению, а не только по названию.

BookMood — семантический поиск по большой английской части графа книг UCSD Goodreads. Читатель описывает настроение, сюжет или троп либо выбирает книгу, которая уже нравится. Система возвращает настоящие книги из корпуса.

Курс — Deep Learning for Search, осень 2026. Вопрос исследования: как искать по более чем 500 000 книг, не тратя много памяти и времени и не теряя сильно в качестве относительно точного косинусного поиска.

## Что лежит в репозитории

Код, конфигурация, тесты и, когда эксперименты закончатся, компактные метрики и графики. Сырой дамп, матрицы эмбеддингов и поисковые индексы остаются на диске и не попадают в git. Они большие, а дамп Goodreads нам не принадлежит, его нельзя выкладывать.

## Данные

UCSD Book Graph, книги и авторы:

- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz
- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_authors.json.gz
- Описание: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

Использованный файл книг — 2 083 197 934 байта. Авторы — 17 988 861 байт. Если пользуетесь данными, цитируйте статьи лаборатории McAuley со страницы по ссылке выше.

## Состав

```
scripts/download_data.py     скачать два gzip-файла
scripts/prepare_corpus.py    поток, очистка, одна редакция на work_id
scripts/encode_corpus.py     эмбеддинги MiniLM, с продолжением после обрыва
scripts/build_indexes.py     точный плоский индекс, один HNSW, по желанию IVF
scripts/evaluate.py          метрики трека A
app/                         интерфейс Streamlit
```

Точный поиск — скалярное произведение L2-нормированных векторов, то есть косинус. Основной приближённый индекс — HNSW. IVF необязателен и строится после этого сравнения. SQLite FTS5 даёт базовый метод BM25.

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

## Результаты

Качество, задержка и память пишутся скриптом оценки в `results/experiments.jsonl`. В этом README цифр нет, пока файла нет. Что уже реально запущено, см. в `docs/project_status.md`.

## Команда

Кто что сделал, каждый дописывает перед защитой. Раздел специально пустой.
