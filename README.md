# Similarity Studio: Product Recommendation Similarity System

A React and FastAPI app. You give it a product, either as a catalogue product or as free text, and it returns the top-N most similar products from a 70,000-item catalogue. It uses Word2Vec embeddings and cosine similarity.

## Run

**Backend** (Python 3.10+). The first start takes about 12s to load the model and fit TF-IDF.

```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```

API docs: http://localhost:8000/docs

**Frontend** (Node 16+)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Vite forwards `/api` requests to the backend.

## Pipeline (`backend/engine.py`)

1. **Cleaning**: lowercase the text, strip punctuation, collapse whitespace.
2. **Tokenisation**: split on whitespace.
3. **Vocabulary lookup**: each token is classed as *known*, *variant* or *unknown*. A variant is a word that only matches the vocabulary after removing a plural (`sarees` → `saree`) or splitting letters from digits (`8uk` → `8`, `uk`).
4. **Embedding**: the mean of the 100-d Word2Vec vectors, then L2-normalised. Catalogue products use the precomputed `product_vectors.npy`.
5. **Similarity**: cosine similarity, which is a dot product of unit vectors, against all 70k products.
6. **Ranking**: top-N results, with the query product and duplicate product names removed. There is an optional same-category filter.

### Representations
| Method | What it is | Strength / limit |
|---|---|---|
| `word2vec` | Mean of word vectors | Matches meaning: *earbuds* finds *headphones*. Ignores words it has never seen. |
| `tfidf` | Char 3–5-gram TF-IDF | Keyword baseline. Copes with typos and unseen words, but has no sense of meaning. |
| `hybrid` | `α·w2v + (1−α)·tfidf` | Combines the meaning-based matching of Word2Vec with the typo tolerance of TF-IDF. |

**Unknown words:** if none of the query's words are in the vocabulary, Word2Vec mode switches to TF-IDF on its own and the response explains why. For example, `smartwach with hart rate moniter` still returns smartwatches.

## API
- `POST /api/recommend` with body `{product_id | text, top_n, method, alpha, same_category}`. The response has the ranked results plus a pipeline trace: cleaned text, token statuses, and a preview of the vector.
- `GET /api/products/search?q=` searches product names.
- `GET /api/products/random`, `GET /api/products/{id}`, `GET /api/stats`
- `GET /api/words/{word}/similar` returns the nearest words in Word2Vec.
