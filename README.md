# PathFinder

PathFinder is a beginner-friendly course recommendation system built from the Udemy course dataset. It uses TF-IDF content similarity plus a popularity signal to surface useful next courses.

## Structure

- `ml/train.py` builds and saves the recommendation artifacts.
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

Recommendations combine `70%` TF-IDF cosine similarity and `30%` popularity. Popularity is the mean of the dataset's normalized subscribers and normalized reviews.

## Notes

No database, authentication, Docker, or collaborative filtering is required. The API loads the CSV and pickle artifacts at startup.
