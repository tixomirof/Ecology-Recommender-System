# Прогон v1

| Модель | JSONL для evaluator | Исходные ответы |
| --- | --- | --- |
| Qwen 3.6 35B A3B | [annotations.jsonl](qwen/annotations.jsonl) | [qwen](qwen/README.md) |
| Яндекс (09.02.2025) | [annotations.jsonl](yandex/annotations.jsonl) | [yandex](yandex/README.md) |

В JSONL одна запись на статью с полями `article_id` и `annotations`. Каждое выделение содержит `category` и `surface`. Исходные ответы доступны в блоках `tasks_results` и `terms`. [HTML с метриками v1](../../ner_comparison_report.html).
