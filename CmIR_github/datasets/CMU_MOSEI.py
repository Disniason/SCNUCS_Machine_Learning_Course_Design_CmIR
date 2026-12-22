"""CMU-MOSEI dataset for CmIR: preprocessing, feature cache and loaders.

The official CMU-MOSEI *computational sequences* (``.csd`` HDF5 archives under
``D:\\datasets\\CMU-MOSEI\\data``) already contain the modalities used by the
CmIR paper: GloVe word vectors (300-d), COVAREP (74-d) and OpenFace 2.0
(713-d), plus the sentiment labels.

Because this mirror ships **no raw wav/mp4/text files**, the default backends
reproduce the paper's original pre-extracted features.  Neural backbones
(BERT / AST / ResNet50) can be enabled per modality; their weight paths are
reserved in the configuration block below.

Protocol (identical to every dataset in ``CmIR/datasets``)::

    sample = {"text": (300,), "audio": (74,), "visual": (713,),
              "label": float scalar, "uid": str}

Usage
-----
The feature cache is built automatically on the first run; set
``CONFIG.data.force_prepare = True`` in ``CmIR/config.py`` to rebuild it, then
launch the single entry point::

    python CmIR/main.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import h5py  # reads the .csd archives
except ImportError:  # pragma: no cover
    h5py = None


# =========================================================================== #
# Configuration -- edit this block (paths / backbones / weight paths)
# =========================================================================== #
DATASET_ROOT = Path(r"D:\datasets\CMU-MOSEI")  # root of the dataset
CSD_DIR = DATASET_ROOT / "data"                # folder holding the .csd files
CACHE_DIR = DATASET_ROOT / "CmIR_cache"        # 预处理缓存目录（可修改）

#: feature backends: "glove"|"bert", "covarep"|"ast", "openface"|"facet"|"resnet50"
TEXT_BACKEND = "glove"
AUDIO_BACKEND = "covarep"
VISUAL_BACKEND = "openface"

#: temporal pooling of frame/word sequences -> one utterance vector
POOLING = "mean"  # "mean" | "mean_std" | "max" | "last"

LABEL_COLUMN = 0                      # 0 = sentiment inside "All Labels"
LABEL_MIN, LABEL_MAX = -3.0, 3.0      # CMU-MOSEI sentiment range
LABEL_RANGE = (LABEL_MIN, LABEL_MAX)  # Acc-N metrics are computed over this range

VAL_RATIO = 0.1                       # this mirror ships no official split
TEST_RATIO = 0.1
SPLIT_SEED = 42

#: robust per-dimension z-score (percentile clipping + mean/std of the train split)
NORMALIZE = True
CLIP_PERCENTILE = 1.0

# --------------------------------------------------------------------------- #
# 预训练权重路径（留空 = 使用下面的默认值 / 自动下载）
# --------------------------------------------------------------------------- #
TEXT_WEIGHTS = r""      # BERT 权重目录，留空 -> "bert-base-uncased"
AUDIO_WEIGHTS = r""     # AST 权重目录，留空 -> "MIT/ast-finetuned-audioset-10-10-0.4593"
VISUAL_WEIGHTS = r""    # ResNet50 权重 .pth，留空 -> torchvision IMAGENET1K_V2
RAW_MEDIA_DIR = r""     # BERT/AST/ResNet50 所需原始 wav/mp4 所在目录

DEFAULT_TEXT_WEIGHTS = "bert-base-uncased"
DEFAULT_AUDIO_WEIGHTS = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_VISUAL_WEIGHTS = "IMAGENET1K_V2"

VISUAL_FRAMES = 16      # frames sampled per video for ResNet50
AUDIO_SR = 16000        # sampling rate expected by AST

# =========================================================================== #
# Dataset metadata (read by CmIR/datasets/__init__.py)
# =========================================================================== #
NAME = "CMU-MOSEI"
TASK_TYPE = "regression"
NUM_CLASSES = 1

CSD_FILES: Dict[str, str] = {
    "labels": "CMU_MOSEI_Labels.csd",
    "words": "CMU_MOSEI_TimestampedWords.csd",
    "glove": "CMU_MOSEI_TimestampedWordVectors.csd",
    "covarep": "CMU_MOSEI_COVAREP.csd",
    "openface": "CMU_MOSEI_OpenFace2.csd",
    "facet": "CMU_MOSEI_VisualFacet42.csd",
}
CSD_SEQUENCES: Dict[str, str] = {
    "labels": "All Labels",
    "words": "words",
    "glove": "glove_vectors",
    "covarep": "COVAREP",
    "openface": "OpenFace_2",
    "facet": "FACET 4.2",
}

#: raw dimensionality of every supported backbone
BACKBONE_DIMS: Dict[str, int] = {
    "glove": 300,
    "bert": 768,
    "covarep": 74,
    "ast": 768,
    "openface": 713,
    "facet": 35,
    "resnet50": 2048,
}


def get_modality_dims(
    text_backend: str = TEXT_BACKEND,
    audio_backend: str = AUDIO_BACKEND,
    visual_backend: str = VISUAL_BACKEND,
    pooling: str = POOLING,
) -> Dict[str, int]:
    """``{modality: feature dim}`` for the selected backends."""
    scale = 2 if pooling == "mean_std" else 1
    return {
        "text": BACKBONE_DIMS[text_backend] * scale,
        "audio": BACKBONE_DIMS[audio_backend] * scale,
        "visual": BACKBONE_DIMS[visual_backend] * scale,
    }


MODALITY_DIMS: Dict[str, int] = get_modality_dims()


# =========================================================================== #
# Low level helpers
# =========================================================================== #
def _require_h5py() -> None:
    if h5py is None:  # pragma: no cover
        raise ImportError("h5py is required to read .csd files: pip install h5py")


def sanitize_sequence(features: np.ndarray) -> np.ndarray:
    """Replace NaN/±inf frames (COVAREP and OpenFace contain some) by a per-dim
    finite mean so that pooling cannot produce ``inf`` values."""
    feats = np.asarray(features, dtype=np.float32)
    bad = ~np.isfinite(feats)
    if not bad.any():
        return feats
    with np.errstate(invalid="ignore", divide="ignore"):
        finite_mean = np.nanmean(np.where(bad, np.nan, feats), axis=0)
    finite_mean = np.where(np.isfinite(finite_mean), finite_mean, 0.0).astype(np.float32)
    return np.where(bad, finite_mean, feats).astype(np.float32)


def pool_features(features: np.ndarray, pooling: str = "mean") -> np.ndarray:
    """Turn a ``(T, D)`` sequence into a fixed ``(D,)`` utterance vector."""
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[:, None]
    if feats.shape[0] == 0:
        scale = 2 if pooling == "mean_std" else 1
        return np.zeros(feats.shape[1] * scale, np.float32)
    if pooling == "mean":
        return feats.mean(axis=0)
    if pooling == "mean_std":
        return np.concatenate([feats.mean(axis=0), feats.std(axis=0)])
    if pooling == "max":
        return feats.max(axis=0)
    if pooling == "last":
        return feats[-1]
    raise ValueError(f"Unsupported pooling: {pooling!r}")


def fit_normalizer(array: np.ndarray, percentile: float = 1.0) -> Dict[str, np.ndarray]:
    """Robust (percentile-clipped) z-score statistics fitted on the train split."""
    data = np.nan_to_num(np.asarray(array, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low = np.percentile(data, percentile, axis=0)
    high = np.percentile(data, 100.0 - percentile, axis=0)
    clipped = np.clip(data, low, high)
    mean = clipped.mean(axis=0)
    std = clipped.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "low": low.astype(np.float32),
        "high": high.astype(np.float32),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


def apply_normalizer(array: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    data = np.nan_to_num(np.asarray(array, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    data = np.clip(data, stats["low"], stats["high"])
    return ((data - stats["mean"]) / stats["std"]).astype(np.float32)


class CSDSequence:
    """Read-only accessor for one computational sequence of a ``.csd`` file."""

    def __init__(self, path: Path, sequence: str) -> None:
        _require_h5py()
        self.path = Path(path)
        self.sequence = sequence
        if not self.path.exists():
            raise FileNotFoundError(f"missing CMU-MOSEI file: {self.path}")

    def segment_ids(self) -> List[str]:
        with h5py.File(self.path, "r") as handle:
            return list(handle[self.sequence]["data"].keys())

    def read(self, segment: str, handle=None) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(features (T, D), intervals (T, 2))`` of one segment."""
        if handle is None:
            with h5py.File(self.path, "r") as f:
                group = f[self.sequence]["data"][segment]
                return (
                    np.asarray(group["features"][:], dtype=np.float32),
                    np.asarray(group["intervals"][:], dtype=np.float64),
                )
        group = handle[self.sequence]["data"][segment]
        return (
            np.asarray(group["features"][:], dtype=np.float32),
            np.asarray(group["intervals"][:], dtype=np.float64),
        )


# =========================================================================== #
# Optional neural backbones (BERT / AST / ResNet50)
# =========================================================================== #
def _resolve_weights(user_path: str, default: str) -> str:
    """Use ``user_path`` when it exists, otherwise fall back to the default."""
    if user_path:
        if not Path(user_path).exists():
            raise FileNotFoundError(f"权重路径不存在: {user_path}")
        return str(Path(user_path))
    return default


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BertTextExtractor:
    """Masked-mean-pooled BERT utterance embedding (768-d)."""

    def __init__(self, weights: str = TEXT_WEIGHTS, device=None) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.name_or_path = _resolve_weights(weights, DEFAULT_TEXT_WEIGHTS)
        self.device = torch.device(device) if device else _default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.name_or_path)
        self.model = AutoModel.from_pretrained(self.name_or_path).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                list(texts[start : start + batch_size]),
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            outputs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, 0) if outputs else np.zeros((0, 768), np.float32)


class ASTAudioExtractor:
    """AST (Audio Spectrogram Transformer) utterance embedding (768-d)."""

    def __init__(self, weights: str = AUDIO_WEIGHTS, device=None) -> None:
        from transformers import ASTFeatureExtractor, ASTModel

        self.name_or_path = _resolve_weights(weights, DEFAULT_AUDIO_WEIGHTS)
        self.device = torch.device(device) if device else _default_device()
        self.feature_extractor = ASTFeatureExtractor.from_pretrained(self.name_or_path)
        self.model = ASTModel.from_pretrained(self.name_or_path).to(self.device).eval()

    def _load_audio(self, path: Path) -> np.ndarray:
        import torchaudio

        waveform, sr = torchaudio.load(str(path))
        waveform = waveform.mean(dim=0, keepdim=True)
        if sr != AUDIO_SR:
            waveform = torchaudio.functional.resample(waveform, sr, AUDIO_SR)
        return waveform.squeeze(0).numpy()

    @torch.no_grad()
    def encode(self, audio_paths: Sequence[Path]) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for path in audio_paths:
            inputs = self.feature_extractor(
                self._load_audio(path), sampling_rate=AUDIO_SR, return_tensors="pt"
            )
            hidden = self.model(**inputs.to(self.device)).last_hidden_state
            outputs.append(hidden.mean(dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, 0) if outputs else np.zeros((0, 768), np.float32)


class ResNet50VisualExtractor:
    """Mean-pooled ResNet50 frame embedding (2048-d)."""

    def __init__(self, weights: str = VISUAL_WEIGHTS, device=None) -> None:
        import torchvision
        from torchvision import transforms

        self.device = torch.device(device) if device else _default_device()
        if weights:
            backbone = torchvision.models.resnet50(weights=None)
            state = torch.load(_resolve_weights(weights, DEFAULT_VISUAL_WEIGHTS), map_location="cpu")
            state = state.get("state_dict", state.get("model", state))
            state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
            backbone.load_state_dict(state, strict=False)
            backbone.fc = torch.nn.Identity()
        else:
            backbone = torchvision.models.resnet50(weights=DEFAULT_VISUAL_WEIGHTS)
            backbone.fc = torch.nn.Identity()
        self.model = backbone.to(self.device).eval()
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(232),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _sample_frames(path: Path) -> List[np.ndarray]:
        import cv2

        capture = cv2.VideoCapture(str(path))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            capture.release()
            return []
        wanted = set(
            int(i) for i in np.linspace(0, total - 1, num=min(VISUAL_FRAMES, total)).astype(int)
        )
        frames: List[np.ndarray] = []
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            index += 1
        capture.release()
        return frames

    @torch.no_grad()
    def encode(self, video_paths: Sequence[Path]) -> np.ndarray:
        outputs: List[np.ndarray] = []
        for path in video_paths:
            frames = self._sample_frames(path)
            if not frames:
                outputs.append(np.zeros((1, 2048), np.float32))
                continue
            batch = torch.stack([self.transform(f) for f in frames]).to(self.device)
            outputs.append(self.model(batch).mean(dim=0, keepdim=True).cpu().numpy())
        return np.concatenate(outputs, 0) if outputs else np.zeros((0, 2048), np.float32)


def _find_media(raw_dir: str, uid: str, suffixes: Iterable[str]) -> Optional[Path]:
    """Locate ``<uid>.<suffix>`` inside ``RAW_MEDIA_DIR`` (recursive)."""
    if not raw_dir:
        return None
    root = Path(raw_dir)
    for suffix in suffixes:
        direct = root / f"{uid}{suffix}"
        if direct.exists():
            return direct
    for suffix in suffixes:
        matches = list(root.rglob(f"{uid}{suffix}"))
        if matches:
            return matches[0]
    return None


# =========================================================================== #
# Preprocessing: .csd archives -> compact .npz cache
# =========================================================================== #
class CMUMoseiPreprocessor:
    """Extract, pool and cache the three modalities plus the sentiment label.

    The cache holds ``text``/``audio``/``visual`` (float32 ``(N, D)``),
    ``label`` (float32 ``(N,)``), ``uid`` (``(N,)`` str) and a JSON side-car
    with the train/val/test indices and the preprocessing metadata.
    """

    def __init__(
        self,
        csd_dir: Path = CSD_DIR,
        cache_dir: Path = CACHE_DIR,
        text_backend: str = TEXT_BACKEND,
        audio_backend: str = AUDIO_BACKEND,
        visual_backend: str = VISUAL_BACKEND,
        pooling: str = POOLING,
        label_column: int = LABEL_COLUMN,
        seed: int = SPLIT_SEED,
        val_ratio: float = VAL_RATIO,
        test_ratio: float = TEST_RATIO,
        limit: Optional[int] = None,
    ) -> None:
        self.csd_dir = Path(csd_dir)
        self.cache_dir = Path(cache_dir)
        self.text_backend = text_backend
        self.audio_backend = audio_backend
        self.visual_backend = visual_backend
        self.pooling = pooling
        self.label_column = int(label_column)
        self.seed = int(seed)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.limit = limit
        self.modality_dims = get_modality_dims(
            text_backend, audio_backend, visual_backend, pooling
        )

    # -- paths ---------------------------------------------------------- #
    @property
    def cache_key(self) -> str:
        return f"{self.text_backend}-{self.audio_backend}-{self.visual_backend}-{self.pooling}"

    @property
    def cache_file(self) -> Path:
        return self.cache_dir / f"cmu_mosei_{self.cache_key}.npz"

    @property
    def meta_file(self) -> Path:
        return self.cache_dir / f"cmu_mosei_{self.cache_key}.json"

    # -- csd reading ---------------------------------------------------- #
    def _read_labels(self) -> Dict[str, float]:
        sequence = CSDSequence(self.csd_dir / CSD_FILES["labels"], CSD_SEQUENCES["labels"])
        labels: Dict[str, float] = {}
        with h5py.File(sequence.path, "r") as handle:
            for uid in sequence.segment_ids():
                feats, _ = sequence.read(uid, handle)
                if feats.size == 0:
                    continue
                value = float(np.mean(feats[:, self.label_column]))
                labels[uid] = float(np.clip(value, LABEL_MIN, LABEL_MAX))
        return labels

    def _read_transcripts(self) -> Dict[str, str]:
        path = self.csd_dir / CSD_FILES["words"]
        if not path.exists():
            return {}
        sequence = CSDSequence(path, CSD_SEQUENCES["words"])
        transcripts: Dict[str, str] = {}
        with h5py.File(sequence.path, "r") as handle:
            for uid in sequence.segment_ids():
                feats, _ = sequence.read(uid, handle)
                tokens = []
                for token in feats.reshape(-1):
                    word = (
                        token.decode("utf-8", "ignore")
                        if isinstance(token, bytes)
                        else str(token)
                    )
                    if word and word not in {"sp", "<unk>"}:
                        tokens.append(word)
                transcripts[uid] = " ".join(tokens)
        return transcripts

    def _pooled_sequence(self, key: str, uids: Sequence[str]) -> Dict[str, np.ndarray]:
        """Read one .csd feature sequence and pool every requested segment."""
        sequence = CSDSequence(self.csd_dir / CSD_FILES[key], CSD_SEQUENCES[key])
        output: Dict[str, np.ndarray] = {}
        with h5py.File(sequence.path, "r") as handle:
            available = set(handle[sequence.sequence]["data"].keys())
            for uid in uids:
                if uid not in available:
                    continue
                feats, _ = sequence.read(uid, handle)
                output[uid] = pool_features(sanitize_sequence(feats), self.pooling)
        return output

    # -- neural backends ------------------------------------------------ #
    def _bert_features(
        self, uids: Sequence[str], transcripts: Dict[str, str]
    ) -> Dict[str, np.ndarray]:
        keep = [u for u in uids if transcripts.get(u)]
        if not keep:
            raise RuntimeError("BERT 后端需要文本：words 序列缺失或为空")
        embeddings = BertTextExtractor().encode([transcripts[u] for u in keep])
        return dict(zip(keep, embeddings))

    def _ast_features(self, uids: Sequence[str]) -> Dict[str, np.ndarray]:
        paths = {u: _find_media(RAW_MEDIA_DIR, u, (".wav", ".mp3", ".flac")) for u in uids}
        keep = [u for u, p in paths.items() if p is not None]
        if not keep:
            raise FileNotFoundError(
                "AST 后端需要原始音频：请在 RAW_MEDIA_DIR 中提供 <uid>.wav"
            )
        embeddings = ASTAudioExtractor().encode([paths[u] for u in keep])
        return dict(zip(keep, embeddings))

    def _resnet_features(self, uids: Sequence[str]) -> Dict[str, np.ndarray]:
        paths = {
            u: _find_media(RAW_MEDIA_DIR, u, (".mp4", ".avi", ".mov", ".mkv"))
            for u in uids
        }
        keep = [u for u, p in paths.items() if p is not None]
        if not keep:
            raise FileNotFoundError(
                "ResNet50 后端需要原始视频：请在 RAW_MEDIA_DIR 中提供 <uid>.mp4"
            )
        embeddings = ResNet50VisualExtractor().encode([paths[u] for u in keep])
        return dict(zip(keep, embeddings))

    # -- main entry ----------------------------------------------------- #
    def prepare(self, force: bool = False, verbose: bool = True) -> Dict[str, object]:
        """Build (or reuse) the cache and return its metadata dict."""
        if self.cache_file.exists() and self.meta_file.exists() and not force:
            if verbose:
                print(f"[CMU-MOSEI] reusing cache: {self.cache_file}")
            with open(self.meta_file, "r", encoding="utf-8") as handle:
                return json.load(handle)

        started = time.time()
        if verbose:
            print(f"[CMU-MOSEI] building cache from {self.csd_dir} ({self.cache_key})")

        labels = self._read_labels()
        uids = sorted(labels)
        if self.limit:
            uids = uids[: self.limit]
        if verbose:
            print(f"[CMU-MOSEI] labelled segments: {len(labels)} (using {len(uids)})")

        transcripts = self._read_transcripts() if self.text_backend == "bert" else {}
        text = (
            self._bert_features(uids, transcripts)
            if self.text_backend == "bert"
            else self._pooled_sequence("glove", uids)
        )
        audio = (
            self._ast_features(uids)
            if self.audio_backend == "ast"
            else self._pooled_sequence(self.audio_backend, uids)
        )
        visual = (
            self._resnet_features(uids)
            if self.visual_backend == "resnet50"
            else self._pooled_sequence(self.visual_backend, uids)
        )

        keep = [uid for uid in uids if uid in text and uid in audio and uid in visual]
        if not keep:
            raise RuntimeError(
                "no segment has all three modalities; check CSD files and backends"
            )

        arrays = {
            "text": np.stack([text[u] for u in keep]).astype(np.float32),
            "audio": np.stack([audio[u] for u in keep]).astype(np.float32),
            "visual": np.stack([visual[u] for u in keep]).astype(np.float32),
            "label": np.asarray([labels[u] for u in keep], dtype=np.float32),
            "uid": np.asarray(keep),
        }
        for name in ("text", "audio", "visual"):
            expected = self.modality_dims[name]
            if arrays[name].shape[1] != expected:
                raise ValueError(
                    f"{name} feature dim {arrays[name].shape[1]} != expected {expected}"
                )

        splits = self._make_splits(len(keep))

        # robust per-dimension z-score fitted on the train split only
        if NORMALIZE:
            for name in ("text", "audio", "visual"):
                stats = fit_normalizer(arrays[name][splits["train"]], CLIP_PERCENTILE)
                arrays[name] = apply_normalizer(arrays[name], stats)
                for stat_name, value in stats.items():
                    arrays[f"{name}_{stat_name}"] = value

        meta: Dict[str, object] = {
            "dataset": NAME,
            "cache_key": self.cache_key,
            "backends": {
                "text": self.text_backend,
                "audio": self.audio_backend,
                "visual": self.visual_backend,
            },
            "modality_dims": self.modality_dims,
            "pooling": self.pooling,
            "normalization": {
                "enabled": NORMALIZE,
                "clip_percentile": CLIP_PERCENTILE,
                "fit_on": "train",
            },
            "task_type": TASK_TYPE,
            "num_samples": len(keep),
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "splits": splits,
            "cache_file": str(self.cache_file),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - started, 1),
        }
        self._save(arrays, meta)
        if verbose:
            print(
                f"[CMU-MOSEI] cached {len(keep)} samples -> {self.cache_file} "
                f"({meta['elapsed_sec']}s), dims={self.modality_dims}"
            )
        return meta

    def _make_splits(self, num_samples: int) -> Dict[str, List[int]]:
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(num_samples)
        n_test = int(round(num_samples * self.test_ratio))
        n_val = int(round(num_samples * self.val_ratio))
        n_test = min(n_test, max(num_samples - 2, 0))
        n_val = min(n_val, max(num_samples - n_test - 1, 0))
        n_train = num_samples - n_val - n_test
        return {
            "train": order[:n_train].tolist(),
            "val": order[n_train : n_train + n_val].tolist(),
            "test": order[n_train + n_val :].tolist(),
        }

    def _save(self, arrays: Dict[str, np.ndarray], meta: Dict[str, object]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(self.cache_file)
        with open(self.meta_file, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)


# =========================================================================== #
# Torch dataset / dataloaders
# =========================================================================== #
class CMUMoseiDataset(Dataset):
    """Yields the unified CmIR sample dict from the cached feature file."""

    def __init__(
        self,
        cache_file: Path,
        indices: Sequence[int],
        modality_dims: Optional[Dict[str, int]] = None,
    ) -> None:
        self.cache_file = Path(cache_file)
        self.indices = list(indices)
        self.modality_dims = dict(modality_dims or MODALITY_DIMS)
        self._arrays: Optional[Dict[str, np.ndarray]] = None

    def _ensure_loaded(self) -> Dict[str, np.ndarray]:
        if self._arrays is None:
            with np.load(self.cache_file) as data:
                self._arrays = {key: data[key] for key in data.files}
        return self._arrays

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> Dict[str, object]:
        arrays = self._ensure_loaded()
        index = self.indices[position]
        sample: Dict[str, object] = {
            name: torch.from_numpy(np.ascontiguousarray(arrays[name][index]))
            for name in self.modality_dims
        }
        sample["label"] = torch.tensor(arrays["label"][index], dtype=torch.float32)
        sample["uid"] = str(arrays["uid"][index])
        return sample


def build_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = SPLIT_SEED,
    force_prepare: bool = False,
    limit: Optional[int] = None,
    text_backend: str = TEXT_BACKEND,
    audio_backend: str = AUDIO_BACKEND,
    visual_backend: str = VISUAL_BACKEND,
    pooling: str = POOLING,
    cache_dir: Path = CACHE_DIR,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader, test_loader)`` for CMU-MOSEI."""
    preprocessor = CMUMoseiPreprocessor(
        cache_dir=cache_dir,
        text_backend=text_backend,
        audio_backend=audio_backend,
        visual_backend=visual_backend,
        pooling=pooling,
        seed=seed,
        limit=limit,
    )
    meta = preprocessor.prepare(force=force_prepare)
    dims = dict(meta["modality_dims"])
    splits = meta["splits"]

    loaders: List[DataLoader] = []
    for split in ("train", "val", "test"):
        dataset = CMUMoseiDataset(preprocessor.cache_file, splits[split], dims)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train",
                num_workers=num_workers,
                drop_last=False,
            )
        )
    return loaders[0], loaders[1], loaders[2]


def prepare(force: bool = False, **kwargs) -> str:
    """Module-level hook used by ``CmIR/datasets.prepare_dataset``.

    The cache is built automatically on the first ``python CmIR/main.py``;
    set ``CONFIG.data.force_prepare = True`` in ``CmIR/config.py`` to rebuild.
    """
    meta = CMUMoseiPreprocessor(**kwargs).prepare(force=force)
    return str(meta["cache_file"])
