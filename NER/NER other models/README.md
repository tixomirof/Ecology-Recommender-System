# Сравнение разметок Qwen и Яндекса

[Открыть HTML-отчёт](ner_comparison_report.html) в браузере. Доступны точные и частичные совпадения, каппа Коэна, общие метрики, сравнение по категориям и просмотр фраз каждой статьи.

В [data/v1](data/v1/README.md) находятся исходные ответы Qwen и Яндекса и готовый JSONL для каждой модели. Проверочные тексты, рабочая Astra и evaluator находятся в [NER/training](../training/README.md).

Сборка из соседнего Harness, Python 3.10+:

```powershell
python -B -X utf8 tools/2026-11-19-ner-model-comparison.py
```

Скрипт читает JSON ответов моделей из `data/v1`, исходные JSON Astra в `training/reference` и CSV с текстами. Он сверяет ID, подготавливает JSONL, запускает evaluator и пересобирает автономную HTML-страницу.
