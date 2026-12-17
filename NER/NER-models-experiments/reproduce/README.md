# Воспроизведение финального прогона NER v2

Финальный прогон пяти NER-моделей на 30 статьях.


## Требования

- Windows и Python 3.12 x64.
- Видеокарта с DirectML для GLiNER multi-v2.1.
- 5,3 ГБ для весов и место для Python-окружения.
- Интернет для первой установки и загрузки весов.


## Запуск

Выполните команду в PowerShell из каталога `reproduce`.

```powershell
python reproduce.py .\ner-v2
```

Разметки и метрики сохраняются в `.\ner-v2\results`.


## Содержимое

- [README.md](README.md) — инструкция по запуску.
- [reproduce.py](reproduce.py) — установка окружения и запуск.
- [requirements.txt](requirements.txt) — версии основных зависимостей.
- [config.json](config.json) — параметры моделей, метки и определения классов.
- [corpus.jsonl](corpus.jsonl) — границы фрагментов и исключений.
- [run.py](run.py) — прогон пяти моделей.
- [backends.py](backends.py) — инференс GLiNER и NuNER Zero.
- [ruscibert.py](ruscibert.py) — инференс ruSciBERT + BIO.
- [ruscibert-heads.npz](ruscibert-heads.npz) — веса голов BIO.
- [source_rules.py](source_rules.py) — фильтры границ выделений.
- [pipeline.py](pipeline.py) — постобработка и расчёт метрик.
