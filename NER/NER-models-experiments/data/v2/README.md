# Повторный прогон по четырём категориям

Одна строка на исходную запись CSV. Разметки содержат METHOD, OBJECT, DATA и METRIC. Тип, текст и исходные координаты проверены для каждого выделения.

| Модель и выбранные настройки | Разметка | Уникальные записи |
|---|---|---:|
| [GLiNER multi-v2.1](gliner/README.md) | [annotations.jsonl](gliner/annotations.jsonl) | 3305 |
| [GLiNER2 base](gliner2/README.md) | [annotations.jsonl](gliner2/annotations.jsonl) | 3113 |
| [GLiNER2.5 multi](gliner25-multi/README.md) | [annotations.jsonl](gliner25-multi/annotations.jsonl) | 895 |
| [ruSciBERT + BIO](ruscibert/README.md) | [annotations.jsonl](ruscibert/annotations.jsonl) | 930 |
| [NuNER Zero](nuner-zero/README.md) | [annotations.jsonl](nuner-zero/annotations.jsonl) | 839 |

[Итоговый HTML](../../ner_comparison_report.html).
