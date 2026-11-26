# GLiNER2.5 multi

[Разметка в JSONL](annotations.jsonl) содержит 30 записей статей и 895 уникальных сочетаний статьи, категории и фразы. Координаты start и end отсчитываются в символах исходного поля Scientific text. Правая граница открытая.

Вход включал девять подтипов с англоязычными определениями. METHOD — analytical method, scientific instrument. Procedure, algorithm or instrument actually used or developed by the authors. OBJECT — studied ecosystem, studied organism or material, study site. Entity actually examined in this work, including material, organism, system, process or site. DATA — dataset or observations, sample size or observation period. Specific observations, data source, sampling period, sample size or input used for the analysis. METRIC — measured property, quantitative index. Named quantity, index or measured environmental property. Include the property being assessed.

Единый порог 0,25. Разрешены вложенные фразы. Окна до 112 слов и 196 субтокенов, перекрытие 12 слов. Для каждой из четырёх категорий оставляли до восьми различных фраз на статью с наибольшей уверенностью модели.

Многоязычный энкодер mDeBERTa-v3-base, извлекатель границ BoundaryExtractor, 287 млн параметров. Исходные веса FP32, PyTorch на AMD Ryzen 7 3700U. Инференс 30 статей после инициализации занял 2 ч 26 мин 23 с. Два восстановленных отрезка заняли ещё 32,7 с после инициализации. [Исходные веса](https://huggingface.co/fastino/gliner2.5-multi-v1/tree/7b005274e82da37dcf1f5fd9d6a2ef413c6a004c).

[Сравнение с другими моделями](../../../ner_comparison_report.html).
