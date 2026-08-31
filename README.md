# PathFinder

PathFinder is a course recommendation system built from the Udemy course dataset. It compares TF-IDF and Sentence-Transformer semantic similarity, combines them with popularity, evaluates ranking quality offline, and generates explainable learning paths from a learner profile.

## Structure

- `ml/train.py` builds and saves the recommendation artifacts.
- `ml/evaluate.py` compares popularity, TF-IDF, semantic, and hybrid ranking models with Precision@10, Recall@10, and NDCG@10.
- `ml/artifacts/` contains the generated TF-IDF vectorizer, matrix, and cosine similarity matrix.
- `backend/app.py` serves the CSV-backed FastAPI API.
- `frontend/` contains the React + Vite + Tailwind single-page app.

## Run locally

### 1. Install Python dependencies

From the repository root:

```powershell
python -m pip install -r backend\requirements.txt
```

### 2. Build the ML artifacts

Run this whenever the source CSV changes:

```powershell
python ml\train.py
```

### 3. Start the API

```powershell
python -m uvicorn backend.app:app --reload --port 8000
```

The API is available at `http://localhost:8000`. Interactive docs are at `http://localhost:8000/docs`.

### 4. Start the frontend

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## API

- `GET /courses?subject=web%20development&level=all%20levels&is_paid=false`
- `GET /search?q=javascript`
- `GET /recommend?title=learn%20json%20for%20beginners%20with%20javascript&top_n=10`
- `POST /learning-path` with `{ "subject": "learn to build websites with javascript", "level": "beginner level", "hours_per_week": 5 }` — the free-text goal is semantically matched to the closest catalog subject before the path is generated.

Recommendations combine `35%` TF-IDF similarity, `35%` Sentence-Transformer similarity, and `30%` popularity. Popularity is the mean of normalized subscribers and normalized reviews. Each recommendation includes component scores and an explanation.

### Train and evaluate

The first semantic training run downloads `all-MiniLM-L6-v2` from Hugging Face:

```powershell
python ml\train.py
python ml\evaluate.py
```

The offline relevance proxy treats courses with the same subject and level as relevant. This is clearly documented because the public catalog does not contain user clicks, enrollments, or completion labels.

## Notes

No database, authentication, Docker, or collaborative filtering is required. The API loads the CSV and pickle artifacts at startup.
