"""Offline research classifier. The optional encoder is licensed CC BY-NC-SA 4.0."""
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from threading import RLock
import logging
import os

import numpy as np

from speech_emotion.audio import load_valid_audio

VERSION = "research-four-emotion-v3"
ENCODER_SHA = "efa5ac1a13b2d2f42182738e44794b1eb4c0cdd221a8b4ae11304c3a5f5fae95"
_LOCK = RLock()
_LOG = logging.getLogger(__name__)


def _signature(path):
    st = path.stat()
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _head(path, signature, parent, parent_signature):
    with np.load(path, allow_pickle=False) as data:
        if str(data["parent"]) != _hash(parent):
            _LOG.warning("Personal model changed. Using its own classifier until v3 is rebuilt.")
            return None
        head = {k: data[k] for k in ("mu", "sd", "alpha", "temperature", "gamma", "labels")}
        head["vectors"] = data["vectors"].astype(np.float32)
    if head["vectors"].shape != (len(head["alpha"]), 8192) or head["alpha"].shape[1] != 4:
        raise ValueError("Invalid research classifier dimensions")
    return head


@lru_cache(maxsize=1)
def _encoder(folder, signature):
    from transformers import Wav2Vec2Model
    if _hash(folder / "model.safetensors") != ENCODER_SHA:
        raise ValueError("Unexpected audEERING encoder revision")
    return Wav2Vec2Model.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True
    ).eval()


def _embedding(net, samples):
    import torch
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    with torch.inference_mode():
        x = torch.as_tensor(samples[None], dtype=torch.float32)
        hidden = net(x, output_hidden_states=True).hidden_states
        pooled = []
        for layer in (4, 8, 10, 12):
            h = hidden[layer][0]
            pooled.extend((h.mean(0), h.std(0, unbiased=False)))
        return torch.cat(pooled).cpu().numpy()


def classify(head, features):
    from scipy.special import softmax
    from threadpoolctl import threadpool_limits
    x = (features - head["mu"]) / head["sd"]
    x /= max(np.linalg.norm(x), 1e-8)
    with threadpool_limits(limits=1, user_api="blas"):
        k = np.exp((head["vectors"] @ x - 1) * np.float32(2 * head["gamma"]))
        scores = softmax((k @ head["alpha"]) * float(head["temperature"]))
    if not np.all(np.isfinite(scores)):
        raise ValueError("Invalid emotion scores")
    return {str(label): float(s) for label, s in zip(head["labels"], scores)}


def try_predict(audio_path: Path, parent: Path):
    """Return None for the existing personal model if the research bundle is absent or stale."""
    folder = parent.parent.parent / "offline-models" / "emotion-v3"
    path = folder / "four_v3.npz"
    weights = folder / "aud" / "model.safetensors"
    if (parent.name != "personal_demo.joblib" or os.getenv("EMOTION_USE_V2") == "1"
            or not path.is_file() or not weights.is_file() or (folder / "disabled").exists()):
        return None
    with _LOCK:
        head = _head(path, _signature(path), parent, _signature(parent))
        if head is None:
            return None
        samples, _ = load_valid_audio(audio_path)
        net = _encoder(weights.parent, _signature(weights))
        return classify(head, _embedding(net, samples))


def _save_npz(path, **fields):
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez(temp, **fields)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def refresh(parent, train_paths, train_labels, test_paths, test_labels):
    """Refit the optional v3 classifier on the current personal split plus training actors only."""
    from scipy.linalg import solve
    from sklearn.metrics import accuracy_score, f1_score
    from threadpoolctl import threadpool_limits

    folder = parent.parent.parent / "offline-models" / "emotion-v3"
    ref = folder / "training_reference.npz"
    if (parent.name != "personal_demo.joblib"
            or (folder / "disabled").exists() or os.getenv("EMOTION_USE_V2") == "1"):
        return {}
    if not ref.is_file():
        return {"research_missing_reference": True} if (folder / "four_v3.npz").is_file() else {}
    cache = folder / "local_cache.npz"
    with _LOCK, threadpool_limits(limits=4, user_api="blas"):
        parent_hash = _hash(parent)
        with np.load(ref, allow_pickle=False) as data:
            classes = data["classes"].tolist()
            if set(classes) != set(train_labels):
                return {}
            features, labels = data["embeddings"], data["labels"]
        by_hash = {}
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                by_hash = dict(zip(data["hashes"], data["embeddings"]))
        hashes = []
        for path in list(train_paths) + list(test_paths):
            key = _hash(path)
            if key not in by_hash:
                net = _encoder(folder / "aud", _signature(folder / "aud" / "model.safetensors"))
                samples, _ = load_valid_audio(path)
                by_hash[key] = _embedding(net, samples)
            hashes.append(key)
        personal = np.stack([by_hash[key] for key in hashes])
        _save_npz(cache, hashes=np.array(hashes), embeddings=personal)
        n = len(train_paths)
        x = np.vstack((features, personal[:n]))
        y = np.concatenate((labels, [classes.index(k) for k in train_labels]))
        del features
        mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
        x -= mu
        x /= sd
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
        gamma, ridge = 0.6, 0.08
        k = x @ x.T
        k -= 1
        k *= 2 * gamma
        np.exp(k, out=k)
        k.flat[::len(k) + 1] += ridge
        alpha = solve(k, np.eye(4, dtype=np.float32)[y] - 0.25, assume_a="pos", overwrite_a=True)
        del k
        vectors = x.astype(np.float16)
        val = (personal[n:] - mu) / sd
        val /= np.linalg.norm(val, axis=1, keepdims=True).clip(1e-8)
        pred = np.exp((val @ vectors.astype(np.float32).T - 1) * (2 * gamma)) @ alpha
        inferred = [classes[i] for i in pred.argmax(1)]
        if _hash(parent) != parent_hash:
            raise RuntimeError("Concurrent training changed the underlying model")
        _save_npz(folder / "four_v3.npz", mu=mu, sd=sd, vectors=vectors,
                  alpha=alpha, gamma=gamma, temperature=6.307164537395882,
                  labels=np.array(classes), parent=parent_hash, train_count=len(x), ridge=ridge)
        _head.cache_clear()
        return dict(same_speaker_accuracy=float(accuracy_score(test_labels, inferred)),
                    same_speaker_macro_f1=float(f1_score(test_labels, inferred, average="macro", zero_division=0)),
                    research_reference_count=len(labels), research_version=VERSION)
