"""Frozen ruSciBERT features and the four trained BIO heads."""

from collections import defaultdict

from backends import LEXICAL_TOKEN
from pipeline import record, unique_positions
from source_rules import CATEGORIES, eligible_phrase


def encode(text, intervals, encoder, tokenizer, cfg):
    import numpy as np
    import torch

    hidden = encoder.config.hidden_size
    for start, end in intervals:
        words = [(m.start(), m.end()) for m in LEXICAL_TOKEN.finditer(text, start, end)]
        if not words:
            continue
        parts = [text[a:b] for a, b in words]
        enc = tokenizer(
            parts, is_split_into_words=True, truncation=True, max_length=cfg["max_subtokens"],
            stride=cfg["overlap"], return_overflowing_tokens=True, padding=True, return_tensors="pt",
        )
        enc.pop("overflow_to_sample_mapping")
        features = np.zeros((len(words), 2 * hidden), dtype=np.float32)
        margins = np.full(len(words), -1.0)
        size = cfg["window_batch_size"]
        for i in range(0, len(enc.encodings), size):
            batch = {key: value[i:i + size] for key, value in enc.items()}
            with torch.inference_mode():
                output = encoder(**batch, output_hidden_states=True, return_dict=True)
                vectors = torch.cat(tuple(output.hidden_states[layer] for layer in cfg["hidden_layers"]), dim=-1)
                vectors = vectors.float().numpy()
            for j, vector in enumerate(vectors):
                by_word = defaultdict(list)
                for position, word_id in enumerate(enc.word_ids(i + j)):
                    if word_id is not None:
                        by_word[word_id].append(position)
                valid_count = sum(map(len, by_word.values()))
                for word_id, positions in by_word.items():
                    margin = min(positions[0] - 1, valid_count - positions[-1])
                    if margin > margins[word_id]:
                        features[word_id] = np.mean(vector[positions], axis=0)
                        margins[word_id] = margin
        missing = np.flatnonzero(margins < 0)
        if len(missing):
            encoded = tokenizer([parts[i] for i in missing], add_special_tokens=False)["input_ids"]
            if any(encoded):
                raise ValueError(f"Missing ruSciBERT features for input words {[parts[i] for i in missing]}")
            features = features[margins >= 0]
            words = [span for i, span in enumerate(words) if margins[i] >= 0]
        for offset in (0, hidden):
            layer = features[:, offset:offset + hidden]
            layer /= np.maximum(np.linalg.norm(layer, axis=1, keepdims=True), 1e-12)
        if words:
            # The original run stored feature arrays as FP16 and restored FP32 before inference.
            yield features.astype(np.float16).astype(np.float32), words


def decode(log_probs, penalty, transitions):
    import numpy as np

    score = log_probs.copy()
    score[:, 1:] -= penalty
    count = len(score)
    dp = np.zeros((count, 3))
    back = np.zeros((count, 3), dtype=np.int8)
    dp[0] = score[0]
    dp[0, 2] = transitions[0, 2]
    for i in range(1, count):
        previous = dp[i - 1][:, None] + transitions
        back[i] = previous.argmax(axis=0)
        dp[i] = previous.max(axis=0) + score[i]
    labels = [int(dp[-1].argmax())]
    for i in range(count - 1, 0, -1):
        labels.append(int(back[i, labels[-1]]))
    labels.reverse()
    start = None
    for i, state in enumerate(labels + [0]):
        if start is not None and state != 2:
            yield start, i
            start = None
        if state == 1 or (state == 2 and start is None):
            start = i


def predictor(cfg, path, heads_path):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel, AutoTokenizer

    encoder = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False)
    encoder.eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, add_prefix_space=True)
    models = []
    with np.load(heads_path, allow_pickle=False) as heads:
        for i in range(len(CATEGORIES)):
            model = LogisticRegression()
            model.coef_ = heads[f"coef__{i}"]
            model.intercept_ = heads[f"intercept__{i}"]
            model.classes_ = heads[f"classes__{i}"]
            model.n_features_in_ = model.coef_.shape[1]
            if model.classes_.tolist() != [0, 1, 2]:
                raise ValueError("Invalid ruSciBERT head labels")
            models.append(model)
    transitions = np.array(cfg["bio_transitions"])

    def predict(text, intervals):
        candidates = []
        encoded = list(encode(text, intervals, encoder, tokenizer, cfg))
        if not encoded:
            return candidates
        features = np.concatenate([matrix for matrix, _ in encoded])
        for category, model in zip(CATEGORIES, models, strict=True):
            scores = model.predict_log_proba(features)
            offset = 0
            for _, spans in encoded:
                stop = offset + len(spans)
                log_probs = scores[offset:stop]
                offset = stop
                for start, end in decode(log_probs, cfg["bio_penalty"], transitions):
                    a, b = spans[start][0], spans[end - 1][1]
                    if eligible_phrase(text, a, b, category):
                        score = np.exp(np.mean(np.max(log_probs[start:end, 1:], axis=1)))
                        candidates.append(record(text, category, a, b, score))
        return unique_positions(candidates)

    return predict
