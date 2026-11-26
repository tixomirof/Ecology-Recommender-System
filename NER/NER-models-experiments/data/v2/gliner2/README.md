# GLiNER2 base

[Разметка в JSONL](annotations.jsonl) содержит 30 записей статей и 3113 уникальных сочетаний статьи, категории и фразы. Координаты start и end отсчитываются в символах исходного поля Scientific text. Правая граница открытая.

Имена и полные англоязычные определения в аргументе entity_descriptions. «research method» — Procedure, algorithm or instrument actually used or developed by the authors. «object of study» — Entity actually examined in this work, including material, organism, system, process or site. «research data» — Specific observations, data source, sampling period, sample size or input used for the analysis. «measured indicator» — Named quantity, index or measured environmental property. Include the property being assessed.

Общий порог уверенности 0,70. Модель совместно размечала четыре класса. Окна до 112 слов и 340 субтокенов, перекрытие 12 слов. После порога и общей проверки границ фразы число выделений в статье не ограничивали.

GLiNER2 base, энкодер ONNX FP16 и штатные выходные слои FP32, процессор AMD Ryzen 7 3700U. Инференс 30 статей после инициализации занял 1 ч 29 мин 27 с. Два восстановленных отрезка заняли ещё 18,8 с после инициализации. [Исходные веса](https://huggingface.co/fastino/gliner2-base-v1/tree/f9634218e53580c56edf0de97ca1a7d3f1c2354e). [Использованное представление весов](https://huggingface.co/gravitee-io/gliner4j-gliner2-base-v1/tree/1cc3bec2c4f7c78b24baad655d1ad97d4f8df105).

[Сравнение с другими моделями](../../../ner_comparison_report.html).
