# Проверочная выборка NER из 30 статей

- [data_text_30.csv](data_text_30.csv) — исходные тексты и ссылки. `article_NNN` соответствует номеру строки данных. Источник копии — `ProjectPracticum/data/data_text_30.csv`. Для первых трёх статей ссылки и SHA-256 текстов сверены с [разметкой Astra](../astra-NER/data/gpt_astra_6_pro.jsonl).
- [astra_reference_30.jsonl](astra_reference_30.jsonl) — рабочая сравнительная разметка Astra после правок. Одна строка на статью, оба блока объединены. Координат в разметке нет.
- [reference](reference/README.md) — исходные JSON из архива правленой Astra.
- [annotation_evaluator.py](annotation_evaluator.py) — копия [evaluator из astra-NER](../astra-NER/annotation_evaluator.py), версия 1.2.0.
- [HTML с результатами](../NER-LLM-experiments/ner_comparison_report.html) и [команда сборки](../NER-LLM-experiments/README.md).
- [Сравнение пяти специализированных моделей с двумя LLM по четырём категориям](../NER-models-experiments/README.md).
