"""Local AI models. Each one loads once, on first use, and works in batches."""
import io
import logging
import threading
from pathlib import Path

import numpy as np

from .config import BACKEND_DIR, Settings

log = logging.getLogger(__name__)
CLIP_TEXT, CLIP_IMAGE = "Qdrant/clip-ViT-B-32-text", "Qdrant/clip-ViT-B-32-vision"


class ModelUnavailable(RuntimeError):
    pass


def unit(vectors) -> np.ndarray:
    """Make every vector length 1, so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class LocalModels:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._loaded, self._failed = {}, set()
        self._locks = {name: threading.Lock() for name in ("embed", "rerank", "clip_text", "clip_image", "ocr", "speech", "light")}

    # Loading -----------------------------------------------------------------
    def _load(self, name: str):
        s, cache = self.settings, str(BACKEND_DIR / "data" / "models")
        if name == "ocr":
            from rapidocr_onnxruntime import RapidOCR
            return RapidOCR()
        if name == "light":
            import wordllama
            # The model files are inside the installed package.
            return wordllama.WordLlama.load(cache_dir=Path(wordllama.__file__).parent, disable_download=True)
        if name == "speech":
            from faster_whisper import WhisperModel
            return WhisperModel(s.whisper_model, device="cpu", compute_type="int8", download_root=cache)
        from fastembed import ImageEmbedding, TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        if name == "rerank":
            return TextCrossEncoder(s.rerank_model, cache_dir=cache)
        if name == "clip_image":
            return ImageEmbedding(CLIP_IMAGE, cache_dir=cache)
        return TextEmbedding(CLIP_TEXT if name == "clip_text" else s.embed_model, cache_dir=cache)

    def get(self, name: str):
        with self._locks[name]:
            if name in self._loaded:
                return self._loaded[name]
            if name in self._failed or (self.settings.downloads != "on" and name not in ("ocr", "light")):
                raise ModelUnavailable(name)
            try:
                self._loaded[name] = self._load(name)
            except Exception as error:
                self._failed.add(name)  # do not retry on every question; restart to try again
                log.warning("Model '%s' could not be loaded: %s", name, error)
                raise ModelUnavailable(name) from error
            return self._loaded[name]

    def ready(self, name: str) -> bool:
        return name in self._loaded

    def warm_up(self):
        for name in ("light", "embed", "rerank") if self.settings.search_models == "full" else ("light",):
            try:
                self.get(name)
            except ModelUnavailable:
                pass

    # Using -------------------------------------------------------------------
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        # Similar lengths go into the same batch, so little time is wasted on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = list(self.get("embed").embed([texts[i] for i in order], batch_size=self.settings.embed_batch))
        result = np.empty((len(texts), len(vectors[0])), dtype=np.float32)
        result[order] = np.stack(vectors)
        return unit(result)

    def embed_light(self, texts: list[str]) -> np.ndarray:
        return unit(self.get("light").embed(texts))

    def embed_question(self, question: str) -> np.ndarray:
        return unit(list(self.get("embed").query_embed([question])))[0]

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.get("rerank").rerank(question, texts, batch_size=self.settings.embed_batch)]

    def embed_pictures(self, pictures: list) -> np.ndarray:
        return unit(list(self.get("clip_image").embed(pictures, batch_size=8)))

    def embed_picture_question(self, question: str) -> np.ndarray:
        return unit(list(self.get("clip_text").embed([question])))[0]

    def read_picture(self, picture) -> str:
        lines, _ = self.get("ocr")(np.asarray(picture)[:, :, ::-1])
        return "\n".join(text for _, text, score in lines or [] if float(score) >= 0.5)

    def transcribe(self, data: bytes) -> list[tuple[float, str]]:
        parts, _ = self.get("speech").transcribe(io.BytesIO(data), vad_filter=True)
        # Group short phrases into blocks of about 30 seconds.
        blocks: list[list] = []
        for part in parts:
            if blocks and part.end - blocks[-1][0] <= 30:
                blocks[-1][1] += part.text
            else:
                blocks.append([part.start, part.text])
        return [(start, text) for start, text in blocks]
