"""Product similarity engine.

Pipeline:
  1. Text cleaning   -> lowercase, strip punctuation, collapse whitespace
  2. Tokenisation    -> whitespace split
  3. Representation  -> mean of Word2Vec word vectors (dense, meaning-based)
                        TF-IDF on char n-grams (sparse, keyword baseline)
  4. Similarity      -> cosine similarity against every catalogue product
  5. Ranking         -> top-N by score, de-duplicated by product name

Unknown (out-of-vocabulary) words are handled by trying simple variants
(plural stripping, letter/digit splitting). If nothing in the query is known
to Word2Vec, the engine falls back to the char n-gram TF-IDF model, which
can still match partial words it has never seen.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ARTIFACTS = Path(__file__).parent / "artifacts"

_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")
_ALPHA_NUM_SPLIT = re.compile(r"[a-z]+|[0-9]+")


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = _NON_ALNUM.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


@dataclass
class TokenInfo:
    token: str
    status: str  # "known" | "variant" | "oov"
    used: list[str]


class SimilarityEngine:
    def __init__(self, artifacts: Path = ARTIFACTS):
        t0 = time.perf_counter()
        df = pd.read_csv(artifacts / "prepared_products.csv")
        df = df.rename(columns={"Unnamed: 0": "source_index"})
        df["id"] = np.arange(len(df))
        for col in ("name", "main_category", "sub_category", "combined_text"):
            df[col] = df[col].fillna("").astype(str)
        self.df = df

        self.model = Word2Vec.load(str(artifacts / "word2vec.model"))
        self.wv = self.model.wv

        vectors = np.load(artifacts / "product_vectors.npy").astype(np.float32)
        if len(vectors) != len(df):
            raise ValueError("product_vectors.npy rows do not match the catalogue")
        self.raw_vectors = vectors
        self.w2v_matrix = normalize(vectors)  # unit length -> dot product == cosine

        # Keyword baseline. char_wb n-grams also give partial-word matching for OOV words.
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                     sublinear_tf=True, dtype=np.float32)
        self.tfidf_matrix = self.tfidf.fit_transform(df["combined_text"])

        self.names = df["name"].to_numpy()
        self.main_cats = df["main_category"].to_numpy()
        self.load_seconds = round(time.perf_counter() - t0, 2)

    # ---------------------------------------------------------------- helpers
    def _resolve_token(self, tok: str) -> TokenInfo:
        if tok in self.wv:
            return TokenInfo(tok, "known", [tok])
        candidates = []
        if tok.endswith("ies") and len(tok) > 4:
            candidates.append(tok[:-3] + "y")
        if tok.endswith("es") and len(tok) > 3:
            candidates.append(tok[:-2])
        if tok.endswith("s") and len(tok) > 2:
            candidates.append(tok[:-1])
        else:
            candidates.append(tok + "s")
        for c in candidates:
            if c in self.wv:
                return TokenInfo(tok, "variant", [c])
        parts = _ALPHA_NUM_SPLIT.findall(tok)
        if len(parts) > 1:
            known = [p for p in parts if p in self.wv]
            if known:
                return TokenInfo(tok, "variant", known)
        return TokenInfo(tok, "oov", [])

    def embed_text(self, text: str):
        cleaned = clean_text(text)
        tokens = cleaned.split()
        infos = [self._resolve_token(t) for t in tokens]
        used = [w for i in infos for w in i.used]
        vec = np.mean([self.wv[w] for w in used], axis=0) if used else None
        return cleaned, infos, vec

    def product(self, pid: int) -> dict:
        r = self.df.iloc[pid]
        return {
            "id": int(r["id"]),
            "source_index": int(r["source_index"]),
            "name": r["name"],
            "main_category": r["main_category"],
            "sub_category": r["sub_category"],
        }

    # -------------------------------------------------------------- recommend
    def recommend(self, *, product_id: int | None = None, text: str | None = None,
                  top_n: int = 10, method: str = "word2vec", alpha: float = 0.7,
                  same_category: bool = False) -> dict:
        t0 = time.perf_counter()
        query_product = None
        if product_id is not None:
            if not 0 <= product_id < len(self.df):
                raise KeyError(product_id)
            query_product = self.product(product_id)
            text = self.df.iloc[product_id]["combined_text"]
        if not text or not clean_text(text):
            raise ValueError("Query text is empty after cleaning")

        cleaned, infos, vec = self.embed_text(text)
        notes = []

        # Dense scores
        w2v_scores = None
        if product_id is not None:
            w2v_scores = self.w2v_matrix @ self.w2v_matrix[product_id]
        elif vec is not None:
            q = vec / (np.linalg.norm(vec) + 1e-12)
            w2v_scores = self.w2v_matrix @ q

        # Sparse scores (only computed when needed)
        tfidf_scores = None
        effective = method
        if method == "word2vec" and w2v_scores is None:
            effective = "tfidf"
            notes.append("No query words are in the Word2Vec vocabulary; fell back to the "
                         "character n-gram TF-IDF model.")
        if method == "hybrid" and w2v_scores is None:
            effective = "tfidf"
            notes.append("Hybrid needs at least one known word; used TF-IDF only.")
        if effective in ("tfidf", "hybrid"):
            q_sparse = self.tfidf.transform([clean_text(text)])
            tfidf_scores = (self.tfidf_matrix @ q_sparse.T).toarray().ravel()

        if effective == "word2vec":
            scores = w2v_scores
        elif effective == "tfidf":
            scores = tfidf_scores
        else:
            scores = alpha * w2v_scores + (1 - alpha) * tfidf_scores

        scores = scores.astype(np.float32).copy()
        if product_id is not None:
            scores[product_id] = -np.inf
        if same_category and query_product is not None:
            scores[self.main_cats != query_product["main_category"]] = -np.inf

        # Over-fetch then de-duplicate identical product names
        k = min(len(scores), top_n * 5 + 20)
        cand = np.argpartition(-scores, k - 1)[:k]
        cand = cand[np.argsort(-scores[cand])]
        seen = {query_product["name"]} if query_product else set()
        results = []
        for idx in cand:
            if not np.isfinite(scores[idx]):
                break
            name = self.names[idx]
            if name in seen:
                continue
            seen.add(name)
            item = self.product(int(idx))
            item["score"] = round(float(scores[idx]), 4)
            if w2v_scores is not None:
                item["w2v_score"] = round(float(w2v_scores[idx]), 4)
            if tfidf_scores is not None:
                item["tfidf_score"] = round(float(tfidf_scores[idx]), 4)
            item["rank"] = len(results) + 1
            results.append(item)
            if len(results) >= top_n:
                break

        oov = [i.token for i in infos if i.status == "oov"]
        if oov and vec is not None:
            notes.append(f"{len(oov)} unknown word(s) ignored by Word2Vec: {', '.join(oov[:8])}")

        return {
            "query": {
                "product": query_product,
                "text": text,
                "cleaned_text": cleaned,
                "tokens": [i.__dict__ for i in infos],
                "known_ratio": round(sum(i.status != "oov" for i in infos) / max(len(infos), 1), 3),
                "vector_preview": [round(float(x), 4) for x in vec[:12]] if vec is not None else None,
                "vector_dim": int(self.wv.vector_size),
            },
            "method": effective,
            "requested_method": method,
            "alpha": alpha if effective == "hybrid" else None,
            "notes": notes,
            "results": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # ------------------------------------------------------------------ misc
    def search(self, q: str, limit: int = 8) -> list[dict]:
        q = clean_text(q)
        if not q:
            return []
        terms = q.split()
        mask = np.ones(len(self.df), dtype=bool)
        for t in terms:
            mask &= self.df["name"].str.contains(t, regex=False).to_numpy()
        idx = np.flatnonzero(mask)
        # prefer shorter names (more specific matches) and unique names
        idx = idx[np.argsort([len(self.names[i]) for i in idx], kind="stable")]
        out, seen = [], set()
        for i in idx:
            if self.names[i] in seen:
                continue
            seen.add(self.names[i])
            out.append(self.product(int(i)))
            if len(out) >= limit:
                break
        return out

    def similar_words(self, word: str, topn: int = 10) -> list[dict]:
        info = self._resolve_token(clean_text(word).replace(" ", ""))
        if not info.used:
            return []
        return [{"word": w, "score": round(float(s), 4)}
                for w, s in self.wv.most_similar(positive=info.used, topn=topn)]

    def stats(self) -> dict:
        cats = self.df.groupby("main_category").size().sort_values(ascending=False)
        return {
            "products": int(len(self.df)),
            "vocabulary": int(len(self.wv)),
            "vector_dim": int(self.wv.vector_size),
            "categories": [{"name": k, "count": int(v)} for k, v in cats.items()],
            "tfidf_features": int(self.tfidf_matrix.shape[1]),
            "load_seconds": self.load_seconds,
        }
