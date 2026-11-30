import os
from pathlib import Path
if os.name == "nt" and Path("D:/").exists():
    os.environ.setdefault("HF_HOME", r"D:\huggingface_cache")

import json
import numpy as np
import torch
import soundfile as sf
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoTokenizer, VitsModel

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TTS_MODEL_NAME = "kakao-enterprise/vits-ljs"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[1] / "models" / "multimodal"
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_TTS_CACHE = {}


def _feature_tensor(output):
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError("The CLIP feature output is not a tensor.")


def _normalize(tensor):
    return torch.nn.functional.normalize(_feature_tensor(tensor).float(), p=2, dim=-1)


def load_multimodal_index(index_dir=None, device=None):
    device = device or _DEVICE
    index_dir = Path(index_dir) if index_dir else DEFAULT_INDEX_DIR
    index_path = index_dir / "retailmind_clip_index.npz"
    metadata_path = index_dir / "retailmind_clip_metadata.json"
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"CLIP index not found in {index_dir}. Run Day 17 notebook first.")
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    arrays = np.load(index_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "model": model,
        "processor": processor,
        "device": device,
        "image_embeddings": arrays["image_embeddings"],
        "text_embeddings": arrays["text_embeddings"],
        "metadata": metadata,
    }


def _encode_text(text, index):
    inputs = index["processor"](text=[str(text)], return_tensors="pt", padding=True, truncation=True, max_length=77)
    inputs = {key: value.to(index["device"]) for key, value in inputs.items()}
    with torch.inference_mode():
        features = index["model"].get_text_features(**inputs)
    return _normalize(features).cpu().numpy()[0]


def _encode_image(image_path, index):
    image = Image.open(image_path).convert("RGB")
    inputs = index["processor"](images=image, return_tensors="pt")
    inputs = {key: value.to(index["device"]) for key, value in inputs.items()}
    with torch.inference_mode():
        features = index["model"].get_image_features(**inputs)
    return _normalize(features).cpu().numpy()[0]


def _search(query_vector, index, top_k=5):
    image_vectors = index["image_embeddings"]
    text_vectors = index["text_embeddings"]
    catalog_vectors = (0.8 * image_vectors + 0.2 * text_vectors).astype(np.float32)
    norms = np.linalg.norm(catalog_vectors, axis=1, keepdims=True)
    catalog_vectors = catalog_vectors / np.maximum(norms, 1e-12)
    scores = catalog_vectors @ query_vector.astype(np.float32)
    count = min(int(top_k), len(scores))
    chosen = np.argsort(scores)[::-1][:count]
    results = []
    for rank, position in enumerate(chosen, start=1):
        item = dict(index["metadata"][int(position)])
        item["rank"] = rank
        item["score"] = float(scores[position])
        results.append(item)
    return results


def search_by_text(query, index, top_k=5):
    return _search(_encode_text(query, index), index, top_k=top_k)


def search_by_image(image_path, index, top_k=5):
    return _search(_encode_image(image_path, index), index, top_k=top_k)


def search_multimodal(index, text_query=None, image_path=None, top_k=5):
    vectors = []
    if text_query:
        vectors.append(_encode_text(text_query, index))
    if image_path:
        vectors.append(_encode_image(image_path, index))
    if not vectors:
        raise ValueError("Provide text_query, image_path, or both.")
    combined = np.mean(np.stack(vectors), axis=0)
    combined = combined / max(float(np.linalg.norm(combined)), 1e-12)
    return _search(combined, index, top_k=top_k)


def _load_tts(model_name=TTS_MODEL_NAME, device=None):
    device = device or _DEVICE
    key = (model_name, device)
    if key not in _TTS_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = VitsModel.from_pretrained(model_name).to(device)
        model.eval()
        _TTS_CACHE[key] = (tokenizer, model)
    return _TTS_CACHE[key]


def speak_support_reply(text, output_path=None, model_name=TTS_MODEL_NAME, device=None):
    if not str(text).strip():
        raise ValueError("Reply text cannot be empty.")
    tokenizer, model = _load_tts(model_name=model_name, device=device)
    inputs = tokenizer(str(text), return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        waveform = model(**inputs).waveform[0].detach().cpu().numpy()
    if output_path is None:
        output_path = Path("reports") / "day17_multimodal" / "support_reply.wav"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, waveform, model.config.sampling_rate)
    return str(output_path)
