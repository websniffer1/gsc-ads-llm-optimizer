# src/vector_store.py
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Try the modern import first, fall back to legacy to avoid breaking existing envs
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    _EMBEDDINGS_BACKEND = "langchain_huggingface"
except Exception:
    try:
        # Deprecated in LangChain 0.2.2+, but still works
        from langchain.embeddings import HuggingFaceEmbeddings  # type: ignore
        _EMBEDDINGS_BACKEND = "langchain"
    except Exception:
        HuggingFaceEmbeddings = None  # type: ignore
        _EMBEDDINGS_BACKEND = "none"

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None  # type: ignore
    HAS_FAISS = False


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """L2 normalize a 2D matrix (rows = vectors)."""
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class VectorStoreManager:
    """
    Lightweight FAISS manager with sidecar metadata persistence.

    - Index type: IndexFlatIP (cosine via L2-normalization)
    - Metadata sidecar: <index_path>.meta.json  mapping {int_id: {...metadata...}}
    - Public API:
        * build(embedding_df)
        * load()
        * save()
        * search(text, k=5)
        * get_stats() -> {"num_vectors": int}
    """

    def __init__(
        self,
        faiss_index_path: Path,
        model_name: str = "BAAI/bge-small-en-v1.5",
        normalize_embeddings: bool = True,
    ):
        self.faiss_index_path = Path(faiss_index_path)
        # Optional extension to make files clearer (we won't require it)
        if self.faiss_index_path.suffix == "":
            self.faiss_index_path = self.faiss_index_path.with_suffix(".index")

        self.meta_path = self.faiss_index_path.with_suffix(".meta.json")
        self.dim_path = self.faiss_index_path.with_suffix(".dim.json")

        self.index = None  # faiss index
        self.id_to_metadata: Dict[int, Dict[str, Any]] = {}  # ✅ always defined
        self.dim: Optional[int] = None

        # Embedding model (lazy)
        self._embedding_model = None
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings

    # -----------------------
    # Embeddings
    # -----------------------

    def _ensure_embedding_model(self):
        if self._embedding_model is not None:
            return
        if HuggingFaceEmbeddings is None:
            logger.warning("HuggingFaceEmbeddings not available; search() will be disabled.")
            return
        logger.info(f"Load pretrained SentenceTransformer: {self.model_name} (backend={_EMBEDDINGS_BACKEND})")
        self._embedding_model = HuggingFaceEmbeddings(
            model_name=self.model_name,
            encode_kwargs={"normalize_embeddings": self.normalize_embeddings},
        )

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of texts using the configured model.
        Returns float32 array shape (n, d).
        """
        self._ensure_embedding_model()
        if self._embedding_model is None:
            return np.empty((0, 0), dtype=np.float32)

        # langchain_huggingface / legacy LC both expose .embed_documents
        vecs = self._embedding_model.embed_documents(texts)
        arr = np.asarray(vecs, dtype=np.float32)
        if self.normalize_embeddings and arr.size:
            arr = _l2_normalize(arr)
        return arr

    def _embed_one(self, text: str) -> np.ndarray:
        vec = self._embed_texts([text])
        return vec[0:1] if vec.size else np.empty((0, 0), dtype=np.float32)

    # -----------------------
    # Build / Load / Save
    # -----------------------

    def build(self, embedding_df) -> bool:
        """
        Build a FAISS index from a DataFrame with embeddings and text.

        Heuristics:
          - preferred: 'embedding' column containing lists/arrays
          - else: numeric columns that look like vector dims ('e0','e1',... or many float columns)
        Metadata:
          - include 'normalized_query' as 'text' if available
          - keep any other useful columns alongside
        """
        if not HAS_FAISS:
            logger.error("faiss not available; cannot build vector store.")
            return False

        if embedding_df is None or len(embedding_df) == 0:
            logger.warning("Empty embedding DataFrame; nothing to build.")
            self.index = None
            self.id_to_metadata = {}
            self.dim = None
            return False

        # --- Extract embedding matrix ---
        mat, dim = self._infer_embeddings_matrix(embedding_df)
        if mat.size == 0 or dim is None:
            logger.error("Could not infer embeddings from DataFrame; build aborted.")
            return False

        # Normalize for cosine search if configured
        if self.normalize_embeddings:
            mat = _l2_normalize(mat)

        # --- Create FAISS index ---
        index = faiss.IndexFlatIP(dim)  # cosine via IP on normalized vectors
        index.add(mat)
        self.index = index
        self.dim = dim

        # --- Build metadata dict ---
        self.id_to_metadata = self._build_metadata_map(embedding_df)

        # Persist to disk
        self.save()
        return True

    def _infer_embeddings_matrix(self, df) -> Tuple[np.ndarray, Optional[int]]:
        """
        Try to extract embeddings from df in a robust way.
        Returns (matrix, dim)
        """
        # Case 1: single 'embedding' column with lists/arrays or JSON-encoded vectors
        if "embedding" in df.columns:
            try:
                def _to_vec(x):
                    if isinstance(x, (list, tuple, np.ndarray)):
                        return np.asarray(x, dtype=np.float32)
                    if isinstance(x, str):
                        # Try JSON loads
                        try:
                            return np.asarray(json.loads(x), dtype=np.float32)
                        except Exception:
                            return np.array([], dtype=np.float32)
                    return np.array([], dtype=np.float32)

                vecs = [ _to_vec(v) for v in df["embedding"].tolist() ]
                # filter out empties
                vecs = [v for v in vecs if v.size > 0]
                if not vecs:
                    raise ValueError("No usable vectors found in 'embedding' column.")
                # pad shapes check
                dim = int(vecs[0].shape[0])
                mat = np.vstack([v if v.shape[0] == dim else np.resize(v, (dim,)) for v in vecs]).astype(np.float32)
                return mat, dim
            except Exception as e:
                logger.warning(f"Failed to use 'embedding' column directly: {e}")

        # Case 2: numeric columns (e.g., e0..e383) — take many float columns as embedding dims
        numeric_cols = [c for c in df.columns if np.issubdtype(getattr(df[c], "dtype", np.float32), np.number)]
        # Heuristic: at least 32 dims means it's likely a vector table
        if len(numeric_cols) >= 32:
            try:
                mat = df[numeric_cols].to_numpy(dtype=np.float32, copy=False)
                dim = mat.shape[1]
                return mat, dim
            except Exception as e:
                logger.warning(f"Failed to construct matrix from numeric columns: {e}")

        # Nothing worked
        return np.empty((0, 0), dtype=np.float32), None

    def _build_metadata_map(self, df) -> Dict[int, Dict[str, Any]]:
        """
        Create id->metadata mapping. We store minimally:
          - 'text': from 'normalized_query' if present, else string(df index)
          - pass through a few known useful columns if present
        """
        meta_cols = [c for c in df.columns if c not in ("embedding",)]
        rows = df.reset_index(drop=True)
        mapping: Dict[int, Dict[str, Any]] = {}

        for i in range(len(rows)):
            meta: Dict[str, Any] = {}
            # Preferred text field
            if "normalized_query" in rows.columns:
                meta["text"] = str(rows.at[i, "normalized_query"])
            elif "text" in rows.columns:
                meta["text"] = str(rows.at[i, "text"])
            else:
                meta["text"] = str(i)

            # Add a small set of helpful fields if they exist
            for k in ("brand_code", "source", "cluster_id"):
                if k in rows.columns:
                    meta[k] = rows.at[i, k]

            mapping[int(i)] = meta
        return mapping

    def save(self) -> bool:
        """Write FAISS index + sidecar files (metadata + dim)."""
        try:
            if self.index is None or self.dim is None:
                logger.warning("No index to save.")
                return False

            # Ensure parent dir exists
            self.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)

            faiss.write_index(self.index, str(self.faiss_index_path))
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.id_to_metadata, f)
            with open(self.dim_path, "w", encoding="utf-8") as f:
                json.dump({"dim": self.dim}, f)

            logger.info(f"Vector store saved: {self.faiss_index_path.name} (+ sidecars)")
            return True
        except Exception as e:
            logger.error(f"Failed to save vector store: {e}", exc_info=True)
            return False

    def load(self) -> bool:
        """Load FAISS index and sidecar metadata if available."""
        try:
            if not HAS_FAISS:
                logger.error("faiss not available; cannot load vector store.")
                return False

            if not self.faiss_index_path.exists():
                return False

            self.index = faiss.read_index(str(self.faiss_index_path))

            # dim sidecar (optional)
            self.dim = None
            if self.dim_path.exists():
                try:
                    with open(self.dim_path, "r", encoding="utf-8") as f:
                        obj = json.load(f)
                    self.dim = int(obj.get("dim")) if obj else None
                except Exception:
                    self.dim = None

            # metadata sidecar
            if self.meta_path.exists():
                try:
                    with open(self.meta_path, "r", encoding="utf-8") as f:
                        self.id_to_metadata = json.load(f)
                    # keys may be strings; coerce to int
                    self.id_to_metadata = {int(k): v for k, v in self.id_to_metadata.items()}
                except Exception:
                    self.id_to_metadata = {}
            else:
                self.id_to_metadata = {}

            if self.dim is None and self.index is not None:
                # Try to infer dimension from FAISS index if not stored
                self.dim = int(self.index.d)

            logger.info("Vector store loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}", exc_info=True)
            self.index = None
            self.id_to_metadata = {}
            self.dim = None
            return False

    # -----------------------
    # Query
    # -----------------------

    def search(self, text: str, k: int = 5) -> List[Tuple[int, float, Dict[str, Any]]]:
        """
        Search similar items; returns list of tuples:
           (int_id, score, metadata_dict)
        NOTE: your report expects metadata at index 2 (tuple[2]).
        """
        if not text or self.index is None:
            return []

        try:
            q = self._embed_one(text)
            if q.size == 0:
                return []

            # Make sure shapes are correct + normalized if needed
            if self.normalize_embeddings:
                q = _l2_normalize(q.astype(np.float32, copy=False))

            scores, ids = self.index.search(q, k)
            ids = ids[0].tolist()
            scores = scores[0].tolist()

            results: List[Tuple[int, float, Dict[str, Any]]] = []
            for _id, _score in zip(ids, scores):
                if _id == -1:
                    continue
                meta = self.id_to_metadata.get(int(_id), {"text": ""})
                # Return (id, score, metadata) so caller can use tuple[2] for metadata
                results.append((int(_id), float(_score), meta))
            return results
        except Exception as e:
            logger.error(f"Vector search failed: {e}", exc_info=True)
            return []

    # -----------------------
    # Stats
    # -----------------------
def get_stats(self):
    stats = {}
    try:
        stats["num_vectors"] = int(self.index.ntotal) if getattr(self, "index", None) else 0
    except Exception:
        stats["num_vectors"] = 0
    try:
        stats["num_items"] = len(self.id_to_metadata)  # if you maintain this map
    except Exception:
        stats["num_items"] = stats["num_vectors"]
    return stats
