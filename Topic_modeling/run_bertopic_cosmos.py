"""Run the reproducible full-post BERTopic stages on COSMOS.

The notebook is the user-facing guide. This program performs the expensive,
restartable work on a COSMOS compute node. It never changes the source Parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


ENGINE_VERSION = 13
PREPARE_POLICY = "slogan_eligible_linkify_nfc_nonempty_v3"


# This tokenizer is used only for topic labels, never for LaBSE embeddings.
TOPIC_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
TOPIC_WORD_TOKEN_PATTERN = re.compile(r"(?u)[^\W_]+(?:['\u2019\-][^\W_]+)*")


def make_link_detector():
    from linkify_it import LinkifyIt
    from linkify_it.tlds import TLDS
    return LinkifyIt().tlds(TLDS)


def embedding_text_for_post(text: str, detector) -> str:
    """Apply the slogan notebook's HTML/NFC decoding, then remove detected links."""
    decoded = unicodedata.normalize("NFC", html.unescape(str(text)))
    matches = detector.match(decoded) or []
    for match in reversed(matches):
        decoded = decoded[:match.index] + " " + decoded[match.last_index:]
    return decoded


def slogan_style_word_tokenizer(text: str) -> list[str]:
    """Return the slogan workflow's case-normalised lexical tokens for topic labels."""
    text_without_urls = TOPIC_URL_PATTERN.sub(" ", str(text))
    tokens = TOPIC_WORD_TOKEN_PATTERN.findall(text_without_urls)
    return [token.casefold() for token in tokens if not token.isdecimal()]


class ExcludingCountVectorizer(CountVectorizer):
    """Remove explicitly listed complete terms after n-grams are formed."""

    def __init__(self, *, excluded_terms=(), stop_words=None, tokenizer=None,
                 preprocessor=None, token_pattern=None, lowercase=False,
                 ngram_range=(1, 1), min_df=1):
        self.excluded_terms = excluded_terms
        super().__init__(stop_words=stop_words, tokenizer=tokenizer, preprocessor=preprocessor,
                         token_pattern=token_pattern, lowercase=lowercase,
                         ngram_range=ngram_range, min_df=min_df)

    def _word_ngrams(self, tokens, stop_words=None):
        terms = super()._word_ngrams(tokens, stop_words)
        excluded = set(self.excluded_terms)
        return [term for term in terms if term not in excluded]


def _compute_umap_coordinates(embeddings: np.ndarray, settings: dict) -> np.ndarray:
    """Compute deterministic coordinates; joblib keys the cache by data and settings."""
    from umap import UMAP
    return UMAP(**settings).fit_transform(embeddings)


class CachedTuningUMAP:
    """Reuse full-corpus UMAP coordinates between compatible grid runs."""

    def __init__(self, settings: dict, cache_folder: str):
        self.settings = settings
        self.cache_folder = cache_folder

    def fit_transform(self, embeddings, y=None):
        if y is not None:
            raise ValueError("The cached UMAP path supports unsupervised fitting only.")
        from joblib import Memory
        cached = Memory(self.cache_folder, verbose=0).cache(_compute_umap_coordinates)
        coordinates = cached(embeddings, self.settings)
        if coordinates.shape != (len(embeddings), int(self.settings["n_components"])) or not np.isfinite(coordinates).all():
            raise RuntimeError("Cached UMAP coordinates failed shape or finiteness validation.")
        return coordinates


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_provenance(run_root: Path, evaluation: dict) -> dict:
    """Identify the actual prepared posts, embeddings, sample, and evaluation."""
    embedding_folder = run_root / "02_labse_post_embeddings"
    vector_paths = sorted((embedding_folder / "vectors").glob("part-*.npy"))
    if not vector_paths:
        raise FileNotFoundError("No embedding shards found for provenance validation.")
    result = {
        "prepared_posts_sha256": file_sha256(run_root / "01_original_posts_for_bertopic.parquet"),
        "embedding_index_sha256": file_sha256(embedding_folder / "embedding_index.parquet"),
        "embedding_manifest_sha256": file_sha256(embedding_folder / "embedding_manifest.json"),
        "embedding_shards_sha256": {path.name: file_sha256(path) for path in vector_paths},
        "evaluation": evaluation,
    }
    return result


def write_json(path: Path, payload: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".partial")
    temporary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(path)


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".partial")
    frame.to_parquet(temporary_path, index=False)
    temporary_path.replace(path)


def log(stage: str, **values: object) -> None:
    record = {"stage": stage, **values}
    print(json.dumps(record, ensure_ascii=False), flush=True)


def validate_saved_outputs(folder: Path, manifest: dict) -> None:
    """Reject an apparently completed run if any recorded artifact is missing."""
    if manifest.get("status") != "complete" or not isinstance(manifest.get("outputs"), dict):
        raise RuntimeError(f"Incomplete result manifest: {folder}")
    missing = [name for name, relative in manifest["outputs"].items()
               if relative and not (folder / relative).exists()]
    if missing:
        raise RuntimeError(f"Completed result has missing artifacts {missing}; use a new results folder or restore them.")


def preflight_dependencies() -> None:
    """Check real imports on the compute node before expensive stages start."""
    modules = [
        "pyarrow", "scipy", "gensim", "hdbscan", "umap", "stopwordsiso",
        "linkify_it", "sentence_transformers", "bertopic", "plotly", "torch",
    ]
    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception as error:
            raise RuntimeError(
                f"Compute-node environment cannot import {module_name}: {type(error).__name__}: {error}. "
                "Activate .venv-bertopic, reinstall the project requirements, and inspect this job's error log."
            ) from error
    log("dependency_preflight_complete", checked_modules=modules)


def read_configuration(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. Run the notebook configuration cell first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_sections = {"embedding", "evaluation", "model_defaults", "configurations"}
    missing_sections = required_sections.difference(payload)
    if missing_sections:
        raise ValueError(f"Configuration is missing sections: {sorted(missing_sections)}")
    if not payload["configurations"]:
        raise ValueError("Configuration must contain at least one BERTopic setup.")
    required_embedding = {"model_name", "cache_folder", "device", "batch_size", "shard_rows"}
    required_evaluation = {"sample_rows", "random_seed"}
    required_defaults = {
        "umap_n_components", "umap_min_dist", "umap_metric", "hdbscan_metric",
        "vectorizer_ngram_range", "vectorizer_min_df", "top_n_words", "nr_topics",
        "calculate_probabilities", "random_seed", "document_map_sample_rows",
        "run_topics_over_time", "topics_over_time_nr_bins",
    }
    for section_name, required_fields in {
        "embedding": required_embedding,
        "evaluation": required_evaluation,
        "model_defaults": required_defaults,
    }.items():
        missing_fields = required_fields.difference(payload[section_name])
        if missing_fields:
            raise ValueError(f"Configuration section {section_name!r} is missing: {sorted(missing_fields)}")
    embedding = payload["embedding"]
    for field in ("batch_size", "shard_rows", "max_seq_length"):
        value = embedding.get(field, 512 if field == "max_seq_length" else None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"embedding.{field} must be a positive integer.")
    if int(payload["evaluation"]["sample_rows"]) < 2:
        raise ValueError("evaluation.sample_rows must be at least 2.")
    excluded = payload["model_defaults"].get("excluded_topic_terms", [])
    if not isinstance(excluded, list) or not all(isinstance(item, str) and item.strip() for item in excluded):
        raise ValueError("excluded_topic_terms must be a list of non-empty strings.")
    allowed_clustering_parameters = {"n_neighbors", "min_cluster_size", "min_samples", "cluster_selection_method"}
    for configuration_name, configuration in payload["configurations"].items():
        if set(configuration) != allowed_clustering_parameters:
            raise ValueError(
                f"{configuration_name} must contain exactly "
                f"{sorted(allowed_clustering_parameters)} for the custom HDBSCAN stage."
            )
        if configuration["cluster_selection_method"] not in {"eom", "leaf"}:
            raise ValueError(f"{configuration_name}.cluster_selection_method must be 'eom' or 'leaf'.")
        configured_min_samples = configuration["min_samples"]
        valid_min_samples = configured_min_samples is None or (
            isinstance(configured_min_samples, int)
            and not isinstance(configured_min_samples, bool)
            and configured_min_samples >= 1
        )
        valid_integer_controls = all(
            isinstance(configuration[field], int)
            and not isinstance(configuration[field], bool)
            and configuration[field] >= minimum
            for field, minimum in (("n_neighbors", 2), ("min_cluster_size", 2))
        )
        if not valid_integer_controls or not valid_min_samples:
            raise ValueError(f"{configuration_name} has an invalid HDBSCAN or UMAP numeric value.")
    reduction = payload["model_defaults"]["nr_topics"]
    if reduction is not None and reduction != "auto" and (isinstance(reduction, bool) or not isinstance(reduction, int) or reduction < 1):
        raise ValueError("nr_topics must be None, 'auto', or a positive integer.")
    if int(payload["model_defaults"]["topics_over_time_nr_bins"]) < 1:
        raise ValueError("topics_over_time_nr_bins must be a positive integer.")
    return payload


def original_post_mask(posts: pd.DataFrame) -> pd.Series:
    required_columns = {"platform", "is_retweet", "is_quote", "is_reply", "is_shared_post"}
    missing_columns = required_columns.difference(posts.columns)
    if missing_columns:
        raise ValueError(f"Input Parquet is missing original-post flags: {sorted(missing_columns)}")

    x_original = (
        posts["platform"].eq("X")
        & ~posts["is_retweet"].fillna(False)
        & ~posts["is_quote"].fillna(False)
        & ~posts["is_reply"].fillna(False)
    )
    meta_original = (
        posts["platform"].isin(["Facebook", "Instagram"])
        & ~posts["is_shared_post"].fillna(False)
    )
    return x_original | meta_original


def prepare_posts(input_path: Path, run_root: Path) -> None:
    output_path = run_root / "01_original_posts_for_bertopic.parquet"
    manifest_path = run_root / "01_original_posts_manifest.json"
    source_checksum = file_sha256(input_path)

    if output_path.is_file() and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (existing.get("status") == "complete"
                and existing.get("source_sha256") == source_checksum
                and existing.get("prepare_policy") == PREPARE_POLICY
                and existing.get("linkify_version") == importlib.metadata.version("linkify-it-py")
                and (run_root / "01_excluded_empty_after_link_removal.parquet").is_file()):
            log("prepare_skipped_existing_valid_output", output=str(output_path), rows=existing.get("retained_rows"))
            return
        raise RuntimeError(
            "The existing prepared-post output belongs to a different source Parquet. "
            "Use a new BERTOPIC_RUN_ROOT rather than mixing inputs."
        )

    log("prepare_started", input=str(input_path))
    posts = pd.read_parquet(input_path)
    input_rows = len(posts)
    original_mask = original_post_mask(posts)
    original_posts = posts.loc[original_mask].copy()
    original_rows = len(original_posts)

    if "gensim_language_rule" not in original_posts.columns:
        raise ValueError("Input Parquet must contain gensim_language_rule to identify nonlinguistic posts.")
    if "gensim_language" not in original_posts.columns:
        raise ValueError("Input Parquet must contain gensim_language.")
    nonlinguistic = original_posts["gensim_language_rule"].eq("not_linguistic_or_empty").fillna(False)
    eligible_language = (original_posts["gensim_language"].notna()
                         & original_posts["gensim_language"].ne("und").fillna(False)
                         & ~nonlinguistic)
    linguistic_original_posts = original_posts.loc[eligible_language].copy()

    if "original_text" not in original_posts.columns:
        raise ValueError("Input Parquet has no original_text column.")

    nonempty_mask = linguistic_original_posts["original_text"].fillna("").astype(str).str.strip().ne("")
    analysis_posts = linguistic_original_posts.loc[nonempty_mask].copy()
    detector = make_link_detector()
    cleaned_texts = []
    for start in range(0, len(analysis_posts), 25000):
        batch = analysis_posts["original_text"].iloc[start:start + 25000]
        cleaned_texts.extend(embedding_text_for_post(text, detector) for text in batch)
        log("prepare_text_progress", completed_rows=min(start + len(batch), len(analysis_posts)), total_rows=len(analysis_posts))
    analysis_posts["embedding_text"] = cleaned_texts
    empty_cleaned = analysis_posts["embedding_text"].str.strip().eq("")
    excluded_empty_cleaned = analysis_posts.loc[empty_cleaned].copy()
    analysis_posts = analysis_posts.loc[~empty_cleaned].copy()
    analysis_posts.insert(0, "analysis_row_number", np.arange(len(analysis_posts), dtype=np.int64))

    if analysis_posts.empty:
        raise ValueError("No posts remain after the agreed filters and link cleaning.")

    if analysis_posts["post_id"].isna().any() or analysis_posts["post_id"].duplicated().any():
        raise ValueError("post_id must be present and unique after the original-post filter.")

    write_parquet(excluded_empty_cleaned, run_root / "01_excluded_empty_after_link_removal.parquet")
    write_parquet(analysis_posts, output_path)
    manifest = {
        "status": "complete",
        "created_at": utc_now(),
        "source_input": str(input_path),
        "source_sha256": source_checksum,
        "prepare_policy": PREPARE_POLICY,
        "linkify_version": importlib.metadata.version("linkify-it-py"),
        "input_rows": int(input_rows),
        "original_rows_before_empty_text_exclusion": int(original_rows),
        "retained_rows": int(len(analysis_posts)),
        "excluded_non_original_rows": int(input_rows - original_rows),
        "excluded_nonlinguistic_original_posts": int(nonlinguistic.sum()),
        "excluded_other_und_or_missing_language_posts": int(((~eligible_language) & (~nonlinguistic)).sum()),
        "excluded_blank_remaining_original_text_rows": int((~nonempty_mask).sum()),
        "excluded_posts_empty_after_link_removal": int(empty_cleaned.sum()),
        "retained_platform_counts": {
            str(key): int(value)
            for key, value in analysis_posts["platform"].value_counts(dropna=False).items()
        },
        "language_filter_applied": True,
        "nonlinguistic_filter_applied": True,
        "text_column": "embedding_text",
        "database_mutated": False,
    }
    write_json(manifest_path, manifest)
    log("prepare_complete", output=str(output_path), **manifest)


def load_analysis_posts(run_root: Path) -> pd.DataFrame:
    path = run_root / "01_original_posts_for_bertopic.parquet"
    manifest_path = run_root / "01_original_posts_manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Run prepare stage first. Missing prepared posts or manifest under: {run_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "complete"
            or manifest.get("prepare_policy") != PREPARE_POLICY
            or manifest.get("linkify_version") != importlib.metadata.version("linkify-it-py")):
        raise RuntimeError("Prepared posts have an incompatible policy or link detector version; prepare a new run.")
    posts = pd.read_parquet(path)
    if len(posts) != manifest.get("retained_rows"):
        raise ValueError("Prepared-post row count differs from the completed manifest.")
    if posts["analysis_row_number"].tolist() != list(range(len(posts))):
        raise ValueError("analysis_row_number is not an ordered zero-based sequence.")
    return posts


def embedding_paths(run_root: Path) -> tuple[Path, Path, Path]:
    output_folder = run_root / "02_labse_post_embeddings"
    return output_folder, output_folder / "embedding_index.parquet", output_folder / "embedding_manifest.json"


def embed_posts(run_root: Path, configuration: dict) -> None:
    from sentence_transformers import SentenceTransformer

    posts = load_analysis_posts(run_root)
    output_folder, index_path, manifest_path = embedding_paths(run_root)
    source_path = run_root / "01_original_posts_for_bertopic.parquet"
    source_checksum = file_sha256(source_path)
    embedding_settings = configuration["embedding"]
    model_name = str(embedding_settings["model_name"])
    requested_device = str(embedding_settings.get("device", "cuda"))
    batch_size = int(embedding_settings["batch_size"])
    shard_rows = int(embedding_settings["shard_rows"])
    requested_maximum_tokens = int(embedding_settings.get("max_seq_length", 512))

    if index_path.is_file() and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_matches = (
            existing.get("status") == "complete"
            and isinstance(existing.get("shard_rows"), int)
            and existing.get("shard_rows") > 0
            and existing.get("prepared_posts_sha256") == source_checksum
            and existing.get("rows") == len(posts)
            and existing.get("model_name") == model_name
            and existing.get("normalized_embeddings") is True
            and existing.get("model_max_tokens") == requested_maximum_tokens
        )
        if existing_matches:
            expected_shards = (len(posts) + int(existing["shard_rows"]) - 1) // int(existing["shard_rows"])
            shard_paths = sorted((output_folder / "vectors").glob("part-*.npy"))
            if len(shard_paths) != expected_shards or not all(path.stat().st_size for path in shard_paths):
                raise RuntimeError("The completed embedding index references missing or empty vector shards.")
            log("embedding_skipped_existing_valid_output", output=str(output_folder), rows=len(posts), model=model_name)
            return
        raise RuntimeError(
            "Existing embedding output does not match the prepared-post input or LaBSE model. "
            "Use a new BERTOPIC_RUN_ROOT instead of overwriting completed embeddings."
        )

    cache_folder = Path(str(embedding_settings["cache_folder"]))
    cache_folder.mkdir(parents=True, exist_ok=True)
    output_folder.mkdir(parents=True, exist_ok=True)

    device_details: dict[str, str | int] = {"requested_device": requested_device}
    if requested_device.lower().startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The embedding configuration requests CUDA, but this job has no PyTorch-visible GPU. "
                "Submit slurm_embed_posts.sbatch to a GPU partition and verify the installed PyTorch build."
            )
        device_index = torch.cuda.current_device()
        device_details.update({
            "torch_version": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda),
            "gpu_index": int(device_index),
            "gpu_name": str(torch.cuda.get_device_name(device_index)),
        })
    log("embedding_started", rows=len(posts), model=model_name, batch_size=batch_size, **device_details)
    encoder = SentenceTransformer(model_name, cache_folder=str(cache_folder), device=requested_device)
    architecture_limit = int(encoder[0].auto_model.config.max_position_embeddings)
    if requested_maximum_tokens < 1 or requested_maximum_tokens > architecture_limit:
        raise ValueError(f"Requested {requested_maximum_tokens} tokens, but the model limit is {architecture_limit}.")
    encoder.max_seq_length = requested_maximum_tokens
    actual_device = str(encoder.device)
    vectors_folder = output_folder / "vectors"
    vectors_folder.mkdir(exist_ok=True)
    index_frames: list[pd.DataFrame] = []
    if "embedding_text" not in posts:
        raise ValueError("Prepared posts have no embedding_text; rerun prepare in a new results folder.")
    if posts["embedding_text"].str.strip().eq("").any():
        raise ValueError("Some retained posts become empty after URL/email removal; inspect the prepared Parquet before embedding.")
    texts = posts["embedding_text"].astype(str).tolist()
    maximum_tokens = int(encoder.max_seq_length)
    truncated_rows = 0
    started_at = time.monotonic()

    for shard_number, start_row in enumerate(range(0, len(posts), shard_rows)):
        end_row = min(start_row + shard_rows, len(posts))
        shard_texts = texts[start_row:end_row]
        tokenized = encoder.tokenizer(shard_texts, truncation=False, padding=False, add_special_tokens=True, verbose=False)
        token_counts = np.array([len(token_ids) for token_ids in tokenized["input_ids"]], dtype=np.int32)
        truncated_rows += int((token_counts > maximum_tokens).sum())
        vectors = encoder.encode(
            shard_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32, copy=False)
        if (vectors.ndim != 2 or vectors.shape[0] != len(shard_texts)
                or vectors.shape[1] != encoder.get_sentence_embedding_dimension()
                or not np.isfinite(vectors).all()):
            raise RuntimeError("LaBSE returned an embedding array with an unexpected shape.")
        vector_norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(vector_norms, 1.0, rtol=0.0, atol=1e-3):
            raise RuntimeError("LaBSE returned non-normalized or zero vectors.")
        shard_file = vectors_folder / f"part-{shard_number:05d}.npy"
        temporary_file = shard_file.with_suffix(".npy.partial")
        with temporary_file.open("wb") as output_file:
            np.save(output_file, vectors)
        temporary_file.replace(shard_file)
        index_frames.append(pd.DataFrame({
            "analysis_row_number": posts.iloc[start_row:end_row]["analysis_row_number"].to_numpy(),
            "post_id": posts.iloc[start_row:end_row]["post_id"].to_numpy(),
            "embedding_shard": shard_number,
            "embedding_row": np.arange(len(vectors), dtype=np.int32),
            "embedding_l2_norm": vector_norms,
            "original_token_count": token_counts,
            "model_max_tokens": maximum_tokens,
            "was_truncated": token_counts > maximum_tokens,
        }))
        elapsed = time.monotonic() - started_at
        log(
            "embedding_progress",
            completed_rows=end_row,
            total_rows=len(posts),
            percent_complete=round(100 * end_row / len(posts), 2),
            elapsed_seconds=round(elapsed, 2),
            vectors_dimension=int(vectors.shape[1]),
            posts_exceeding_model_token_limit=int(truncated_rows),
        )

    embedding_index = pd.concat(index_frames, ignore_index=True)
    write_parquet(embedding_index, index_path)
    norms = embedding_index["embedding_l2_norm"].to_numpy()
    manifest = {
        "status": "complete",
        "created_at": utc_now(),
        "prepared_posts_sha256": source_checksum,
        "rows": int(len(posts)),
        "model_name": model_name,
        "model_revision": getattr(encoder[0].auto_model.config, "_commit_hash", None),
        "device": actual_device,
        "device_details": device_details,
        "batch_size": batch_size,
        "shard_rows": shard_rows,
        "embedding_dimensions": int(vectors.shape[1]),
        "model_max_tokens": maximum_tokens,
        "posts_exceeding_model_token_limit": int(truncated_rows),
        "normalized_embeddings": True,
        "dtype": "float32",
        "embedding_norm_min": float(norms.min()),
        "embedding_norm_max": float(norms.max()),
        "embedding_norm_max_abs_deviation_from_one": float(np.abs(norms - 1).max()),
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "python": sys.version,
        "platform": platform.platform(),
        "database_mutated": False,
    }
    write_json(manifest_path, manifest)
    log("embedding_complete", output=str(output_folder), **manifest)


def load_embeddings(run_root: Path, selected_rows: np.ndarray | None = None) -> np.ndarray:
    output_folder, index_path, manifest_path = embedding_paths(run_root)
    if not index_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Run the embedding stage first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prepared_posts_path = run_root / "01_original_posts_for_bertopic.parquet"
    if manifest.get("status") != "complete" or manifest.get("prepared_posts_sha256") != file_sha256(prepared_posts_path):
        raise ValueError("Embedding manifest does not match the current prepared posts.")
    embedding_index = pd.read_parquet(index_path)
    expected_rows = int(manifest["rows"])
    if len(embedding_index) != expected_rows:
        raise ValueError("Embedding index row count does not agree with the embedding manifest.")
    expected_analysis_rows = np.arange(expected_rows, dtype=np.int64)
    actual_analysis_rows = embedding_index["analysis_row_number"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual_analysis_rows, expected_analysis_rows):
        raise ValueError("Embedding index is not in the required prepared-post row order.")
    expected_ids = pd.read_parquet(prepared_posts_path, columns=["post_id"])["post_id"].astype(str).to_numpy()
    if not np.array_equal(embedding_index["post_id"].astype(str).to_numpy(), expected_ids):
        raise ValueError("Embedding index post IDs do not match the prepared-post order.")
    parts = sorted((output_folder / "vectors").glob("part-*.npy"))
    if not parts:
        raise FileNotFoundError("Embedding manifest exists but no embedding shards were found.")
    arrays = [np.load(part, mmap_mode="r") for part in parts]
    dimensions = {array.shape[1] for array in arrays if array.ndim == 2}
    if len(dimensions) != 1 or any(array.ndim != 2 for array in arrays):
        raise ValueError("Embedding shards do not have one consistent two-dimensional shape.")
    if sum(len(array) for array in arrays) != expected_rows or next(iter(dimensions)) != int(manifest["embedding_dimensions"]):
        raise ValueError("Embedding arrays do not agree with the embedding manifest.")
    for shard_number, array in enumerate(arrays):
        shard_index = embedding_index.loc[embedding_index["embedding_shard"].eq(shard_number)]
        if (len(shard_index) != len(array)
                or not np.array_equal(shard_index["embedding_row"].to_numpy(dtype=np.int64), np.arange(len(array)))
                or not np.isfinite(array).all()):
            raise ValueError(f"Embedding shard {shard_number} does not match its index or contains non-finite values.")
    if selected_rows is None:
        return np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
    selected_rows = np.asarray(selected_rows, dtype=np.int64)
    if selected_rows.ndim != 1 or np.any(selected_rows < 0) or np.any(selected_rows >= expected_rows):
        raise ValueError("Selected embedding rows must be a one-dimensional array of valid indices.")
    vectors = np.empty((len(selected_rows), int(manifest["embedding_dimensions"])), dtype=np.float32)
    offset = 0
    for array in arrays:
        mask = (selected_rows >= offset) & (selected_rows < offset + len(array))
        vectors[mask] = array[selected_rows[mask] - offset]
        offset += len(array)
    return vectors


def top_language_stopwords(posts: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Use the twelve most frequent resolved analysis languages."""
    import stopwordsiso

    if "gensim_language" not in posts:
        raise ValueError("gensim_language is required to select the twelve language stopword lists.")
    languages = posts["gensim_language"].astype("string").str.strip().str.lower()
    languages = languages.loc[languages.notna() & ~languages.isin(["", "und"])]
    counts = languages.value_counts().rename_axis("language").reset_index(name="posts")
    counts = counts.sort_values(["posts", "language"], ascending=[False, True], kind="stable")
    selected = counts.head(12)["language"].tolist()
    unsupported = [code for code in selected if not stopwordsiso.has_lang(code)]
    if unsupported:
        raise ValueError(f"No stopwordsiso list for top languages: {unsupported}")
    words = sorted({word.casefold() for code in selected for word in stopwordsiso.stopwords(code)})
    return selected, words


def build_topic_model(configuration: dict, embedding_model):
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired
    from hdbscan import HDBSCAN
    from umap import UMAP

    vectorizer = ExcludingCountVectorizer(
        stop_words=configuration.get("topic_stopwords"),
        excluded_terms=tuple(str(term).strip().casefold() for term in configuration.get("excluded_topic_terms", [])),
        tokenizer=slogan_style_word_tokenizer,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(configuration["vectorizer_ngram_range"]),
        min_df=int(configuration["vectorizer_min_df"]),
    )
    umap_settings = {
        "n_neighbors": int(configuration["n_neighbors"]),
        "n_components": int(configuration["umap_n_components"]),
        "min_dist": float(configuration["umap_min_dist"]),
        "metric": str(configuration["umap_metric"]),
        "random_state": int(configuration["random_seed"]),
        "n_jobs": 1,
    }
    umap_cache_folder = configuration.get("umap_cache_folder")
    umap_model = CachedTuningUMAP(umap_settings, str(umap_cache_folder)) if umap_cache_folder else UMAP(**umap_settings)
    configured_min_samples = configuration["min_samples"]
    hdbscan_min_samples = None if configured_min_samples is None else int(configured_min_samples)
    cache_folder = configuration.get("hdbscan_cache_folder")
    cache_options = {"memory": str(cache_folder)} if cache_folder else {}
    hdbscan_model = HDBSCAN(
        min_cluster_size=int(configuration["min_cluster_size"]),
        min_samples=hdbscan_min_samples,
        metric=str(configuration["hdbscan_metric"]),
        cluster_selection_method=str(configuration["cluster_selection_method"]),
        prediction_data=True,
        core_dist_n_jobs=int(configuration["hdbscan_core_dist_n_jobs"]),
        **cache_options,
    )
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        representation_model=KeyBERTInspired(),
        top_n_words=int(configuration["top_n_words"]),
        nr_topics=configuration["nr_topics"],
        calculate_probabilities=bool(configuration.get("calculate_probabilities", False)),
        verbose=True,
    )


def deterministic_evaluation_rows(assignments: np.ndarray, requested_size: int, random_seed: int) -> np.ndarray:
    all_rows = np.arange(len(assignments))
    if len(all_rows) <= requested_size:
        return all_rows[assignments != -1]
    rng = np.random.default_rng(random_seed)
    base_rows = np.sort(rng.choice(all_rows, size=requested_size, replace=False))
    return base_rows[assignments[base_rows] != -1]


def calculate_metrics(model, documents: list[str], vectors: np.ndarray, topics: np.ndarray, evaluation: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate diagnostics without treating BERTopic outliers as a topic.

    Silhouette needs at least two sampled documents in each evaluated topic.
    Coherence uses only sampled topics whose displayed terms occur in the
    evaluation vocabulary; unsupported rare topics remain explicit NaN rows.
    """
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
    from sklearn.metrics import silhouette_samples

    evaluation_rows = deterministic_evaluation_rows(
        topics,
        int(evaluation["sample_rows"]),
        int(evaluation["random_seed"]),
    )
    sampled_topics = topics[evaluation_rows]
    sampled_vectors = vectors[evaluation_rows]
    sampled_documents = [documents[index] for index in evaluation_rows]
    unique_topics = sorted(int(topic) for topic in np.unique(topics) if topic != -1)

    sampled_topic_counts = pd.Series(sampled_topics).value_counts()
    silhouette_topic_ids = sorted(
        int(topic_id) for topic_id, count in sampled_topic_counts.items() if int(count) >= 2
    )
    silhouette_mask = np.isin(sampled_topics, silhouette_topic_ids)
    silhouette_topics = sampled_topics[silhouette_mask]
    silhouette_vectors = sampled_vectors[silhouette_mask]
    overall_silhouette = np.nan
    per_topic_silhouette: dict[int, float] = {}
    if len(silhouette_vectors) >= 2 and len(silhouette_topic_ids) >= 2:
        sample_scores = silhouette_samples(silhouette_vectors, silhouette_topics, metric="cosine")
        overall_silhouette = float(sample_scores.mean())
        for topic_id in silhouette_topic_ids:
            per_topic_silhouette[topic_id] = float(sample_scores[silhouette_topics == topic_id].mean())

    analyzer = model.vectorizer_model.build_analyzer()
    tokenized_documents = [analyzer(document) for document in sampled_documents]
    dictionary = Dictionary(tokenized_documents)
    vocabulary = dictionary.token2id
    coherence_topic_ids: list[int] = []
    coherence_topics: list[list[str]] = []
    for topic_id in sorted(int(topic) for topic in np.unique(sampled_topics)):
        terms = [term for term, _ in (model.get_topic(topic_id) or [])]
        known_terms = [term for term in terms if term in vocabulary]
        if len(known_terms) >= 2:
            coherence_topic_ids.append(topic_id)
            coherence_topics.append(known_terms)

    coherence_cv = np.nan
    coherence_npmi = np.nan
    per_topic_cv: dict[int, float] = {}
    per_topic_npmi: dict[int, float] = {}
    if coherence_topics and tokenized_documents:
        coherence_cv_model = CoherenceModel(
            topics=coherence_topics,
            texts=tokenized_documents,
            dictionary=dictionary,
            coherence="c_v",
            processes=1,
        )
        coherence_npmi_model = CoherenceModel(
            topics=coherence_topics,
            texts=tokenized_documents,
            dictionary=dictionary,
            coherence="c_npmi",
            processes=1,
        )
        coherence_cv = float(coherence_cv_model.get_coherence())
        coherence_npmi = float(coherence_npmi_model.get_coherence())
        per_topic_cv = dict(zip(coherence_topic_ids, coherence_cv_model.get_coherence_per_topic()))
        per_topic_npmi = dict(zip(coherence_topic_ids, coherence_npmi_model.get_coherence_per_topic()))

    all_topic_words = [
        word
        for topic_id in unique_topics
        for word, _ in (model.get_topic(topic_id) or [])
    ]
    diversity = len(set(all_topic_words)) / len(all_topic_words) if all_topic_words else np.nan
    evaluation_scope = f"deterministic non-outlier sample of {len(evaluation_rows):,} posts"
    silhouette_scope = (
        f"{evaluation_scope}; {len(silhouette_vectors):,} posts in "
        f"{len(silhouette_topic_ids):,} topics with at least two sampled posts"
    )
    coherence_scope = (
        f"{evaluation_scope}; {len(coherence_topic_ids):,} represented topics "
        "with at least two in-vocabulary topic terms"
    )
    overall = pd.DataFrame([
        {"metric": "topic_count_excluding_outlier", "value": len(unique_topics), "scope": "full fitted corpus"},
        {"metric": "outlier_share", "value": float((topics == -1).mean()), "scope": "full fitted corpus"},
        {"metric": "silhouette_cosine", "value": overall_silhouette, "scope": silhouette_scope},
        {"metric": "silhouette_excluded_singleton_topic_rows", "value": int(len(sampled_topics) - len(silhouette_topics)), "scope": evaluation_scope},
        {"metric": "coherence_c_v", "value": coherence_cv, "scope": coherence_scope},
        {"metric": "coherence_c_npmi", "value": coherence_npmi, "scope": coherence_scope},
        {"metric": "coherence_topics_evaluated", "value": len(coherence_topic_ids), "scope": coherence_scope},
        {"metric": "topic_diversity", "value": diversity, "scope": "all topic top-word lists"},
    ])
    per_topic = pd.DataFrame([
        {
            "topic_id": topic_id,
            "silhouette_cosine": per_topic_silhouette.get(topic_id, np.nan),
            "coherence_c_v": per_topic_cv.get(topic_id, np.nan),
            "coherence_c_npmi": per_topic_npmi.get(topic_id, np.nan),
        }
        for topic_id in unique_topics
    ])
    return overall, per_topic


def write_standard_bertopic_figures(model, documents: list[str], vectors: np.ndarray, topics: np.ndarray, output_folder: Path, configuration: dict, topics_over_time: pd.DataFrame | None) -> dict:
    """Write the June-style BERTopic figures and record every success or failure."""
    figures_folder = output_folder / "figures"
    figures_folder.mkdir(exist_ok=True)
    statuses: dict[str, dict] = {}

    def save_figure(name: str, build_figure) -> None:
        try:
            figure = build_figure()
            output_path = figures_folder / f"{name}.html"
            figure.write_html(output_path, include_plotlyjs=True)
            statuses[name] = {"status": "complete", "path": str(output_path.name)}
        except Exception as error:  # The manifest is explicit; a failed visual is never silently accepted.
            statuses[name] = {"status": "failed", "error_type": type(error).__name__, "message": str(error)[:500]}

    non_outlier_topics = sorted(int(topic) for topic in np.unique(topics) if topic != -1)
    save_figure("topic_barchart", lambda: model.visualize_barchart(top_n_topics=min(30, len(non_outlier_topics))))
    save_figure("topic_map", lambda: model.visualize_topics(top_n_topics=min(30, len(non_outlier_topics))))
    save_figure("topic_heatmap", lambda: model.visualize_heatmap(top_n_topics=min(30, len(non_outlier_topics))))
    if len(non_outlier_topics) >= 2:
        save_figure("topic_hierarchy", model.visualize_hierarchy)
    else:
        statuses["topic_hierarchy"] = {"status": "not_applicable", "reason": "fewer_than_two_non_outlier_topics"}

    document_map_rows = min(int(configuration["document_map_sample_rows"]), len(documents))
    if document_map_rows >= 2:
        rng = np.random.default_rng(int(configuration["random_seed"]))
        selected_rows = np.sort(rng.choice(len(documents), size=document_map_rows, replace=False))
        selected_topics = topics[selected_rows].tolist()
        def document_map():
            from umap import UMAP
            import plotly.express as px
            selected_reduced_embeddings = UMAP(
                n_components=2,
                metric="cosine",
                random_state=int(configuration["random_seed"]),
                n_jobs=1,
            ).fit_transform(vectors[selected_rows])
            map_data = pd.DataFrame({
                "x": selected_reduced_embeddings[:, 0],
                "y": selected_reduced_embeddings[:, 1],
                "topic": ["Unassigned (-1)" if topic == -1 else f"Topic {topic}" for topic in selected_topics],
            })
            figure = px.scatter(
                map_data, x="x", y="y", color="topic", opacity=0.65,
                labels={"x": "UMAP dimension 1", "y": "UMAP dimension 2", "topic": "Topic"},
                title=f"Document map · {len(map_data):,} sampled posts (2D visualization)",
                color_discrete_map={"Unassigned (-1)": "#9ca3af"},
            )
            figure.update_traces(marker={"size": 5})
            figure.update_layout(template="plotly_white", legend_title_text="Topic")
            return figure
        save_figure(
            "document_map_sample",
            document_map,
        )
    else:
        statuses["document_map_sample"] = {"status": "not_applicable", "reason": "fewer_than_two_documents"}
    if topics_over_time is not None and not topics_over_time.empty:
        save_figure(
            "topics_over_time",
            lambda: model.visualize_topics_over_time(
                topics_over_time,
                top_n_topics=min(20, len(non_outlier_topics)),
            ),
        )
    else:
        statuses["topics_over_time"] = {"status": "not_available", "reason": "dynamic_topic_stage_disabled_or_failed"}
    return statuses


def probability_of_assigned_topic(probabilities, topics: np.ndarray, topic_reduction=None) -> np.ndarray:
    """Return one-dimensional original membership strengths when unambiguous."""
    values = np.full(len(topics), np.nan, dtype=float)
    if probabilities is None or topic_reduction is not None:
        return values
    source = np.asarray(probabilities)
    if source.ndim != 1 or len(source) != len(topics):
        return values
    mask = topics != -1
    values[mask] = source[mask]
    return values


def save_model_outputs(model, posts: pd.DataFrame, topics: np.ndarray, probabilities, vectors: np.ndarray, output_folder: Path, configuration: dict, evaluation: dict, scope: str, provenance: dict, save_model_artifact: bool = True, save_figures: bool = True) -> dict:
    output_folder.mkdir(parents=True, exist_ok=True)
    assigned_probability = probability_of_assigned_topic(probabilities, topics, configuration.get("nr_topics"))
    assignment_columns = [
        "analysis_row_number", "post_id", "platform", "influencer_id", "influencer_name",
        "account_id", "account_country_primary", "posted_date", "original_text",
    ]
    available_columns = [column for column in assignment_columns if column in posts.columns]
    assignments = posts[available_columns].copy()
    assignments["topic_id"] = topics.astype(int)
    assignments["topic_probability"] = assigned_probability
    write_parquet(assignments, output_folder / "topic_assignments.parquet")

    topic_info = model.get_topic_info().copy()
    topic_info.to_csv(output_folder / "topic_info.csv", index=False)
    write_parquet(topic_info, output_folder / "topic_info.parquet")

    topic_term_columns = ["topic_id", "rank", "term", "representation_weight", "representation_model"]
    topic_rows: list[dict] = []
    for topic_id in topic_info.loc[topic_info["Topic"].ne(-1), "Topic"].astype(int):
        for rank, (term, weight) in enumerate(model.get_topic(topic_id) or [], start=1):
            topic_rows.append({
                "topic_id": topic_id,
                "rank": rank,
                "term": term,
                "representation_weight": float(weight),
                "representation_model": type(model.representation_model).__name__,
            })
    topic_terms = pd.DataFrame(topic_rows, columns=topic_term_columns)
    topic_terms.to_csv(output_folder / "topic_terms.csv", index=False)
    write_parquet(topic_terms, output_folder / "topic_terms.parquet")

    representatives = (
        assignments.loc[assignments["topic_id"].ne(-1) & assignments["topic_probability"].notna()]
        .sort_values(["topic_id", "topic_probability"], ascending=[True, False])
        .groupby("topic_id", as_index=False, group_keys=False)
        .head(10)
        .copy()
    )
    representatives["representative_rank"] = representatives.groupby("topic_id").cumcount() + 1
    write_parquet(representatives, output_folder / "topic_representative_posts.parquet")

    assignment_dates = assignments.copy()
    assignment_dates["posted_date"] = pd.to_datetime(assignment_dates["posted_date"], errors="coerce")
    assignment_dates = assignment_dates.loc[assignment_dates["topic_id"].ne(-1) & assignment_dates["posted_date"].notna()].copy()
    assignment_dates["posted_week"] = assignment_dates["posted_date"].dt.to_period("W-SUN").dt.start_time
    weekly = assignment_dates.groupby(["posted_week", "topic_id"], as_index=False).agg(
        posts=("post_id", "nunique"),
        unique_influencers=("influencer_id", "nunique"),
        unique_accounts=("account_id", "nunique"),
        countries=("account_country_primary", "nunique"),
    )
    write_parquet(weekly, output_folder / "topic_weekly_trajectories.parquet")

    country_assignments = assignments.loc[assignments["topic_id"].ne(-1)].copy()
    topic_country = country_assignments.groupby(["topic_id", "account_country_primary"], as_index=False).agg(
        posts=("post_id", "nunique"),
        unique_influencers=("influencer_id", "nunique"),
        unique_accounts=("account_id", "nunique"),
    )
    write_parquet(topic_country, output_folder / "topic_country_reach.parquet")

    topics_over_time: pd.DataFrame | None = None
    topics_over_time_status = "disabled"
    topics_over_time_input_rows = 0
    topics_over_time_excluded_invalid_date_rows = 0
    if bool(configuration.get("run_topics_over_time", True)):
        timestamps = pd.to_datetime(posts["posted_date"], errors="coerce")
        valid_date_mask = timestamps.notna()
        topics_over_time_input_rows = int(valid_date_mask.sum())
        topics_over_time_excluded_invalid_date_rows = int((~valid_date_mask).sum())
        if topics_over_time_input_rows >= 2:
            try:
                topics_over_time = model.topics_over_time(
                    docs=posts.loc[valid_date_mask, "embedding_text"].astype(str).tolist(),
                    topics=topics[valid_date_mask.to_numpy()].tolist(),
                    timestamps=timestamps.loc[valid_date_mask].tolist(),
                    nr_bins=int(configuration["topics_over_time_nr_bins"]),
                )
                write_parquet(topics_over_time, output_folder / "bertopic_topics_over_time.parquet")
                topics_over_time_status = "complete"
            except Exception as error:
                topics_over_time_status = f"failed:{type(error).__name__}"
                write_json(output_folder / "topics_over_time_failure.json", {"error_type": type(error).__name__, "message": str(error)[:500]})
        else:
            topics_over_time_status = "not_available:fewer_than_two_valid_dates"

    topic_centroid_rows: list[dict] = []
    for topic_id in sorted(int(topic) for topic in np.unique(topics) if topic != -1):
        member_vectors = vectors[topics == topic_id]
        centroid = member_vectors.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0:
            centroid = centroid / norm
        topic_centroid_rows.append({"topic_id": topic_id, "embedding": centroid.astype(np.float32).tolist()})
    topic_centroids = pd.DataFrame(topic_centroid_rows, columns=["topic_id", "embedding"])
    write_parquet(topic_centroids, output_folder / "topic_centroids.parquet")

    overall_metrics, per_topic_metrics = calculate_metrics(
        model=model,
        documents=posts["embedding_text"].astype(str).tolist(),
        vectors=vectors,
        topics=topics,
        evaluation=evaluation,
    )
    overall_metrics.to_csv(output_folder / "quality_metrics_overall.csv", index=False)
    per_topic_metrics.to_csv(output_folder / "quality_metrics_per_topic.csv", index=False)

    if save_model_artifact:
        # BERTopic's safetensors export expects a standard CountVectorizer.
        # Preserve its fitted vocabulary; the saved run manifest records the
        # exclusions needed if a user later recomputes topic representations.
        fitted_vectorizer = model.vectorizer_model
        parameters = fitted_vectorizer.get_params().copy()
        parameters.pop("excluded_terms", None)
        export_vectorizer = CountVectorizer(**parameters)
        export_vectorizer.vocabulary_ = fitted_vectorizer.vocabulary_.copy()
        export_vectorizer.fixed_vocabulary_ = True
        model.vectorizer_model = export_vectorizer
        try:
            model.save(
                output_folder / "bertopic_model",
                serialization="safetensors",
                save_ctfidf=True,
                save_embedding_model=configuration["labse_model_name"],
            )
        finally:
            model.vectorizer_model = fitted_vectorizer

    if save_figures:
        figure_status = write_standard_bertopic_figures(
            model=model,
            documents=posts["original_text"].astype(str).tolist(),
            vectors=vectors,
            topics=topics,
            output_folder=output_folder,
            configuration=configuration,
            topics_over_time=topics_over_time,
        )
    else:
        figure_status = {"status": "not_created_for_tuning_comparison"}
    write_json(output_folder / "figure_manifest.json", figure_status)

    run_manifest = {
        "status": "complete",
        "engine_version": ENGINE_VERSION,
        "created_at": utc_now(),
        "scope": scope,
        "configuration": configuration,
        "provenance": provenance,
        "rows": int(len(posts)),
        "outlier_rows": int((topics == -1).sum()),
        "representative_selection_status": "membership_strength_available" if np.isfinite(assigned_probability).any() else "membership_strength_unavailable",
        "topic_count_excluding_outlier": int((topic_info["Topic"] != -1).sum()),
        "outputs": {
            "assignments": "topic_assignments.parquet",
            "topic_info": "topic_info.parquet",
            "topic_terms": "topic_terms.parquet",
            "representatives": "topic_representative_posts.parquet",
            "weekly_trajectories": "topic_weekly_trajectories.parquet",
            "country_reach": "topic_country_reach.parquet",
            "topic_centroids": "topic_centroids.parquet",
            "overall_metrics": "quality_metrics_overall.csv",
            "per_topic_metrics": "quality_metrics_per_topic.csv",
            "figures": "figures/" if save_figures else None,
            "figure_manifest": "figure_manifest.json",
            "bertopic_model": "bertopic_model/" if save_model_artifact else None,
            "bertopic_topics_over_time": "bertopic_topics_over_time.parquet" if topics_over_time_status == "complete" else None,
        },
        "topics_over_time_status": topics_over_time_status,
        "topics_over_time_input_rows": topics_over_time_input_rows,
        "topics_over_time_excluded_invalid_date_rows": topics_over_time_excluded_invalid_date_rows,
        "database_mutated": False,
    }
    write_json(output_folder / "run_manifest.json", run_manifest)
    return run_manifest


def load_labse_for_topic_representation(configuration: dict):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        configuration["labse_model_name"],
        cache_folder=str(configuration["labse_cache_folder"]),
        device="cpu",
        local_files_only=True,
        revision=configuration.get("labse_model_revision"),
    )
    model.max_seq_length = int(configuration.get("labse_max_seq_length", 512))
    return model


def run_tuning_configuration(run_root: Path, configuration_payload: dict, configuration_name: str) -> None:
    posts = load_analysis_posts(run_root)
    configurations = configuration_payload["configurations"]
    if configuration_name not in configurations:
        raise ValueError(f"Unknown configuration: {configuration_name}. Available: {sorted(configurations)}")
    sample_posts = posts
    sample_vectors = load_embeddings(run_root)
    if len(sample_posts) != len(sample_vectors):
        raise ValueError("Prepared post and embedding counts differ.")
    model_configuration = {**configuration_payload["model_defaults"], **configurations[configuration_name]}
    stopword_languages, stopwords = top_language_stopwords(posts)
    model_configuration["stopword_languages"] = stopword_languages
    model_configuration["stopwordsiso_version"] = importlib.metadata.version("stopwordsiso")
    model_configuration["topic_stopwords"] = stopwords
    model_configuration["labse_model_name"] = configuration_payload["embedding"]["model_name"]
    model_configuration["labse_cache_folder"] = configuration_payload["embedding"]["cache_folder"]
    model_configuration["labse_max_seq_length"] = int(configuration_payload["embedding"].get("max_seq_length", 512))
    model_configuration["labse_model_revision"] = json.loads(embedding_paths(run_root)[2].read_text(encoding="utf-8")).get("model_revision")
    model_configuration["hdbscan_core_dist_n_jobs"] = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    model_configuration["hdbscan_cache_folder"] = str(run_root / "cache_h")
    model_configuration["umap_cache_folder"] = str(run_root / "cache_u")
    model_configuration["run_topics_over_time"] = False
    provenance = run_provenance(run_root, configuration_payload["evaluation"])
    output_folder = run_root / "03_tuning" / configuration_name
    existing_manifest_path = output_folder / "run_manifest.json"
    if existing_manifest_path.is_file():
        existing = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing.get("engine_version") == ENGINE_VERSION and existing.get("configuration") == model_configuration and existing.get("provenance") == provenance:
            validate_saved_outputs(output_folder, existing)
            log("tuning_skipped_existing_compatible_output", configuration=configuration_name, output=str(output_folder))
            return
        raise RuntimeError(
            "Existing tuning output was produced by a different runner version or configuration. "
            "Use a new BERTOPIC_RUN_ROOT instead of mixing outputs."
        )
    log("tuning_configuration_started", configuration=configuration_name, rows=len(sample_posts))
    topic_model = build_topic_model(model_configuration, load_labse_for_topic_representation(model_configuration))
    topics, probabilities = topic_model.fit_transform(sample_posts["embedding_text"].astype(str).tolist(), sample_vectors)
    manifest = save_model_outputs(
        model=topic_model,
        posts=sample_posts,
        topics=np.asarray(topics),
        probabilities=probabilities,
        vectors=sample_vectors,
        output_folder=output_folder,
        configuration=model_configuration,
        evaluation=configuration_payload["evaluation"],
        provenance=provenance,
        scope="full eligible original-post corpus",
        save_model_artifact=False,
        save_figures=False,
    )
    log("tuning_configuration_complete", configuration_name=configuration_name,
        rows=manifest["rows"], topics=manifest["topic_count_excluding_outlier"],
        outlier_rows=manifest["outlier_rows"], output=str(output_folder))



def fit_full_configuration(run_root: Path, configuration_payload: dict, configuration_name: str) -> None:
    posts = load_analysis_posts(run_root)
    vectors = load_embeddings(run_root)
    if len(posts) != len(vectors):
        raise ValueError("Prepared post and embedding row counts differ.")
    configurations = configuration_payload["configurations"]
    if configuration_name not in configurations:
        raise ValueError(f"Unknown configuration: {configuration_name}. Available: {sorted(configurations)}")
    model_configuration = {**configuration_payload["model_defaults"], **configurations[configuration_name]}
    stopword_languages, stopwords = top_language_stopwords(posts)
    model_configuration["stopword_languages"] = stopword_languages
    model_configuration["stopwordsiso_version"] = importlib.metadata.version("stopwordsiso")
    model_configuration["topic_stopwords"] = stopwords
    model_configuration["labse_model_name"] = configuration_payload["embedding"]["model_name"]
    model_configuration["labse_cache_folder"] = configuration_payload["embedding"]["cache_folder"]
    model_configuration["labse_max_seq_length"] = int(configuration_payload["embedding"].get("max_seq_length", 512))
    model_configuration["labse_model_revision"] = json.loads(embedding_paths(run_root)[2].read_text(encoding="utf-8")).get("model_revision")
    model_configuration["hdbscan_core_dist_n_jobs"] = int(os.getenv("SLURM_CPUS_PER_TASK", "1"))
    model_configuration["hdbscan_cache_folder"] = str(run_root / "cache_h")
    model_configuration["umap_cache_folder"] = str(run_root / "cache_u")
    provenance = run_provenance(run_root, configuration_payload["evaluation"])
    output_folder = run_root / "04_full_model" / configuration_name
    existing_manifest_path = output_folder / "run_manifest.json"
    if existing_manifest_path.is_file():
        existing = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing.get("engine_version") == ENGINE_VERSION and existing.get("configuration") == model_configuration and existing.get("provenance") == provenance:
            validate_saved_outputs(output_folder, existing)
            log("full_fit_skipped_existing_compatible_output", configuration=configuration_name, output=str(output_folder))
            return
        raise RuntimeError(
            "Existing full-fit output was produced by a different runner version or configuration. "
            "Use a new BERTOPIC_RUN_ROOT instead of mixing outputs."
        )
    log("full_fit_started", configuration=configuration_name, rows=len(posts))
    embedding_model = load_labse_for_topic_representation(model_configuration)
    topic_model = build_topic_model(model_configuration, embedding_model)
    topics, probabilities = topic_model.fit_transform(posts["embedding_text"].astype(str).tolist(), vectors)
    manifest = save_model_outputs(
        model=topic_model,
        posts=posts,
        topics=np.asarray(topics),
        probabilities=probabilities,
        vectors=vectors,
        output_folder=output_folder,
        configuration=model_configuration,
        evaluation=configuration_payload["evaluation"],
        provenance=provenance,
        scope="full original-post corpus",
    )
    log("full_fit_complete", configuration_name=configuration_name,
        rows=manifest["rows"], topics=manifest["topic_count_excluding_outlier"],
        outlier_rows=manifest["outlier_rows"], output=str(output_folder))


def resolve_configuration_name(arguments: argparse.Namespace, configuration: dict) -> str:
    if arguments.configuration_name:
        return arguments.configuration_name
    if arguments.configuration_index is not None:
        configuration_names = list(configuration["configurations"].keys())
        if arguments.configuration_index < 0:
            raise ValueError("Configuration index must not be negative.")
        try:
            return configuration_names[arguments.configuration_index]
        except IndexError as error:
            raise ValueError(
                f"Configuration index {arguments.configuration_index} is outside 0-{len(configuration_names) - 1}."
            ) from error
    raise ValueError("Provide --configuration-name or --configuration-index for tune/full stages.")


def parse_arguments() -> argparse.Namespace:
    default_output_root = Path(os.getenv("OUTPUT_ROOT", "."))
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["prepare", "embed", "tune", "full"])
    parser.add_argument("--input-path", default=os.getenv("PREPROCESSED_INPUT"))
    parser.add_argument("--run-root", default=os.getenv("BERTOPIC_RUN_ROOT", str(default_output_root / "bertopic_full_post_v1")))
    parser.add_argument("--configuration-path", default=None)
    parser.add_argument("--configuration-name", default=os.getenv("CONFIGURATION_NAME"))
    parser.add_argument("--configuration-index", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    run_root = Path(arguments.run_root).expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    configuration_path = Path(arguments.configuration_path or run_root / "00_bertopic_configurations.json")
    log("job_started", requested_stage=arguments.stage, run_root=str(run_root))
    if arguments.stage == "prepare":
        if not arguments.input_path:
            raise ValueError("PREPROCESSED_INPUT is unset. Set it to the input Parquet path first.")
        preflight_dependencies()
        prepare_posts(Path(arguments.input_path), run_root)
    else:
        configuration = read_configuration(configuration_path)
        if arguments.stage == "embed":
            embed_posts(run_root, configuration)
        else:
            configuration_name = resolve_configuration_name(arguments, configuration)
            if arguments.stage == "tune":
                run_tuning_configuration(run_root, configuration, configuration_name)
            elif arguments.stage == "full":
                fit_full_configuration(run_root, configuration, configuration_name)
    log("job_complete", requested_stage=arguments.stage, database_mutated=False)



if __name__ == "__main__":
    main()
