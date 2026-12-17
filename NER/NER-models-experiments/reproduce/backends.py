"""Model inference for the five published v2 configurations."""

import bisect
import re
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import record, unique_positions
from source_rules import eligible_phrase

LEXICAL_TOKEN = re.compile(r"\w+(?:[-_]\w+)*|\S")


def ort_options(ort, threads):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = threads
    settings.inter_op_num_threads = 1
    settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
    settings.add_session_config_entry("session.inter_op.allow_spinning", "0")
    settings.log_severity_level = 3
    settings.enable_mem_pattern = False
    settings.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return settings


def load_gliner(path, threads):
    import onnxruntime as ort
    from gliner import GLiNER
    from gliner.data_processing.tokenizer import WhitespaceTokenSplitter

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("GLiNER multi-v2.1 requires ONNX Runtime DirectML as in the final run")
    inference_session = ort.InferenceSession

    def select_backend(path, options, providers):
        chosen = ["DmlExecutionProvider", "CPUExecutionProvider"]
        session = inference_session(path, options, providers=chosen)
        if session.get_providers() != chosen:
            raise RuntimeError(f"Unexpected GLiNER providers: {session.get_providers()}")
        return session

    with patch.object(ort, "InferenceSession", select_backend):
        model = GLiNER.from_pretrained(
            str(path), load_onnx_model=True, onnx_model_file="onnx/model_fp16.onnx",
            session_options=ort_options(ort, threads),
        )
    return model, WhitespaceTokenSplitter(), model.data_processor.transformer_tokenizer.tokenize


def load_gliner2(path, encoder_file, threads):
    import onnxruntime as ort
    import torch
    from gliner2 import GLiNER2
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    class OrtEncoder(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.session = ort.InferenceSession(
                str(encoder_file), ort_options(ort, threads), providers=["CPUExecutionProvider"]
            )
            if self.session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("GLiNER2 base requires ONNX Runtime CPUExecutionProvider")

        def resize_token_embeddings(self, count):
            if count != 128011:
                raise ValueError(f"Unexpected GLiNER2 encoder vocabulary size: {count}")

        def forward(self, input_ids, attention_mask):
            inputs = {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()}
            [hidden] = self.session.run(["last_hidden_state"], inputs)
            return SimpleNamespace(last_hidden_state=torch.from_numpy(hidden).float())

    config = GLiNER2.config_class.from_pretrained(str(path / "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder_config = AutoConfig.from_pretrained(path / "encoder_config", local_files_only=True)
    with patch.object(GLiNER2, "_load_encoder", staticmethod(lambda name, cfg: OrtEncoder(cfg))):
        model = GLiNER2(config, encoder_config=encoder_config, tokenizer=tokenizer)
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        heads = {key: weights.get_tensor(key) for key in weights.keys() if not key.startswith("encoder.")}
        model.load_state_dict(heads, strict=True)
    model.eval()

    def reject_fallback(*args, **kwargs):
        raise RuntimeError("GLiNER2 could not preprocess a frozen window")

    model.processor._create_fallback_record = reject_fallback
    return model, model.processor.word_splitter, model.processor.tokenizer.tokenize


def load_gliner25(path):
    from gliner2 import AutoExtractor, __version__

    if __version__ != "2.2.0":
        raise RuntimeError(f"GLiNER2.5 requires the pinned 2.2.0 source, got {__version__}")
    model = AutoExtractor.from_pretrained(str(path), map_location="cpu")
    model.eval()
    if model.config.architecture != "boundary":
        raise ValueError("GLiNER2.5 multi requires the BoundaryExtractor")
    return model, model.processor.word_splitter, model.processor.tokenizer.tokenize


def windows(words, costs, max_words, budget, overlap):
    cumulative = [0]
    for cost in costs:
        cumulative.append(cumulative[-1] + cost)
    i = 0
    while i < len(words):
        stop = min(i + max_words, bisect.bisect_right(cumulative, cumulative[i] + budget) - 1)
        if stop <= i:
            raise ValueError(f"Token {words[i][0]!r} exceeds the frozen window budget")
        yield words[i][1], words[stop - 1][2]
        if stop == len(words):
            break
        i = max(i + 1, stop - overlap)


def gliner_predictor(slug, cfg, assets):
    import torch

    if slug == "gliner":
        model, splitter, tokenize = load_gliner(assets["gliner-onnx"], cfg["cpu_threads"])
    elif slug == "gliner2":
        model, splitter, tokenize = load_gliner2(
            assets["gliner2-base"], assets["gliner2-encoder"] / "onnx_fp16/encoder.onnx", cfg["cpu_threads"]
        )
    else:
        model, splitter, tokenize = load_gliner25(assets["gliner25"])

    @lru_cache(maxsize=100_000)
    def token_cost(word):
        return max(1, len(tokenize(word)))

    schema, label_map = cfg["schema"], cfg["label_map"]
    batch_size, floor = cfg["window_batch_size"], cfg["candidate_floor"]

    def infer(chunks):
        with torch.inference_mode():
            if slug == "gliner":
                result = model.inference(
                    chunks, schema, flat_ner=True, multi_label=False, threshold=floor, batch_size=batch_size
                )
                return [[(item["label"], item["start"], item["end"], item["text"], item["score"])
                         for item in entities] for entities in result]
            nested = {"overlap_policy": "allow_nested"} if cfg["decoder_layout"] == "nested" else {}
            result = model.batch_extract_entities(
                chunks, schema, batch_size=batch_size, threshold=floor, include_confidence=True,
                include_spans=True, **nested,
            )
            return [[(name, item["start"], item["end"], item["text"], item["confidence"])
                     for name, items in block["entities"].items() for item in items] for block in result]

    def predict(text, intervals):
        positions = []
        for start, end in intervals:
            words = list(splitter(text[start:end]))
            costs = [token_cost(word) for word, _, _ in words]
            positions.extend((start + a, start + b) for a, b in windows(
                words, costs, cfg["max_words"], cfg["max_subtokens"], cfg["overlap"]
            ))
        candidates = []
        for i in range(0, len(positions), 8):
            subset = positions[i:i + 8]
            chunks = [text[start:end] for start, end in subset]
            for (offset, _), chunk, entities in zip(subset, chunks, infer(chunks), strict=True):
                for label, start, end, quote, score in entities:
                    if slug != "gliner" and end == len(chunk) + 1 and not chunk.endswith((".", "!", "?")):
                        if quote != (chunk + ".")[start:end]:
                            raise ValueError("GLiNER2 span crosses its input window")
                        if start == len(chunk):
                            continue
                        end, quote = len(chunk), chunk[start:]
                    if not 0 <= start < end <= len(chunk) or chunk[start:end] != quote:
                        raise ValueError(f"{slug} span does not match its window: {quote!r}")
                    category = label_map[label]
                    start, end = offset + start, offset + end
                    if score >= cfg["thresholds"][category] and eligible_phrase(text, start, end, category):
                        candidates.append(record(text, category, start, end, score))
        # Round after retaining the highest score at each position, as in the archived export.
        unique = unique_positions(candidates)
        for ann in unique:
            ann["score"] = round(ann["score"], 8)
        return unique

    return predict


def nuner_predictor(cfg, assets):
    from gliner.model import UniEncoderSpanGLiNER
    from safetensors.torch import load_file
    from transformers import AutoConfig

    cls = UniEncoderSpanGLiNER
    tokenizer_path = assets["nuner-tokenizer"]
    config = cls._load_config(tokenizer_path / "gliner_config.json", words_splitter_type="whitespace")
    tokenizer = cls._load_tokenizer(config, tokenizer_path)
    config.encoder_config = AutoConfig.from_pretrained(assets["nuner-backbone"], local_files_only=True)
    config.encoder_config.vocab_size = config.vocab_size
    model = cls(config, tokenizer=tokenizer, backbone_from_pretrained=False)
    weights = load_file(str(assets["nuner-native"] / "model.safetensors"), device="cpu")
    model.model.load_state_dict(weights, strict=True, assign=True)
    model.eval()
    labels = cfg["label_map"]
    threshold = cfg["threshold"]

    def predict(text, intervals):
        positions = []
        for left, right in intervals:
            words = [(m.group(), m.start(), m.end()) for m in LEXICAL_TOKEN.finditer(text, left, right)]
            if not words:
                continue
            tokens = tokenizer([word for word, _, _ in words], add_special_tokens=False)["input_ids"]
            positions.extend(windows(words, map(len, tokens), cfg["max_words"], cfg["max_subtokens"], cfg["overlap"]))
        candidates = []
        for i in range(0, len(positions), 8):
            subset = positions[i:i + 8]
            chunks = [text[start:end] for start, end in subset]
            results = model.inference(
                chunks, list(labels), batch_size=cfg["window_batch_size"], threshold=threshold, flat_ner=True
            )
            for (offset, _), chunk, spans in zip(subset, chunks, results, strict=True):
                merged = []
                for span in spans:
                    if chunk[span["start"]:span["end"]] != span["text"]:
                        raise ValueError(f"NuNER Zero token does not match its window: {span['text']!r}")
                    if (merged and span["label"] == merged[-1]["label"]
                            and span["start"] - merged[-1]["end"] in (0, 1)):
                        merged[-1]["end"] = span["end"]
                        merged[-1]["score"] = min(merged[-1]["score"], span["score"])
                    else:
                        merged.append(dict(span))
                for span in merged:
                    start, end = offset + span["start"], offset + span["end"]
                    while start < end and text[start].isspace():
                        start += 1
                    while end > start and text[end - 1].isspace():
                        end -= 1
                    candidates.append(record(text, labels[span["label"]], start, end, span["score"]))
        return [ann for ann in unique_positions(candidates)
                if ann["score"] >= threshold and eligible_phrase(text, ann["start"], ann["end"], ann["category"])]

    return predict
