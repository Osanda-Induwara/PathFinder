from pathlib import Path
from typing import Optional
import pickle

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "udemy_cleaned.csv"
ARTIFACT_DIR = ROOT_DIR / "ml" / "artifacts"

app = FastAPI(title="PathFinder API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

courses = pd.DataFrame()
vectorizer = None
tfidf_matrix = None
cosine_similarity_matrix = None
semantic_similarity_matrix = None
semantic_model = None


class LearningProfile(BaseModel):
    subject: str = Field(min_length=1, description="Free-text learning goal")
    level: str = "beginner level"
    is_paid: Optional[bool] = None
    hours_per_week: float = Field(default=5, gt=0, le=100)


def _load_pickle(name: str):
    with (ARTIFACT_DIR / name).open("rb") as file:
        return pickle.load(file)


def _number(value, default=0):
    number = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(number) else number.item() if hasattr(number, "item") else number


def _course_payload(row: pd.Series) -> dict:
    return {
        "course_title": str(row.get("course_title", "")),
        "url": str(row.get("url", "")),
        "is_paid": bool(row.get("is_paid", False)),
        "price": _number(row.get("price")),
        "num_subscribers": int(_number(row.get("num_subscribers"))),
        "num_reviews": int(_number(row.get("num_reviews"))),
        "num_lectures": int(_number(row.get("num_lectures"))),
        "level": str(row.get("level", "")),
        "content_duration": _number(row.get("content_duration")),
        "subject": str(row.get("subject", "")),
        "published_date": str(row.get("published_date", "")),
    }


def _filtered_courses(subject: Optional[str], level: Optional[str], is_paid: Optional[bool]) -> pd.DataFrame:
    result = courses
    if subject:
        result = result[result["subject"].str.casefold() == subject.casefold()]
    if level:
        result = result[result["level"].str.casefold() == level.casefold()]
    if is_paid is not None:
        result = result[result["is_paid"].astype(bool) == is_paid]
    return result


def _resolve_goal_subject(goal: str) -> tuple[str, str]:
    """Map a free-text goal to the most relevant subject in the catalog."""
    global semantic_model
    subject_values = courses["subject"].dropna().unique().tolist()
    query = goal.strip()
    if query.casefold() in {value.casefold() for value in subject_values}:
        return next(value for value in subject_values if value.casefold() == query.casefold()), "exact subject match"

    subject_scores = {}
    if semantic_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            semantic_model = False

    if semantic_model:
        query_embedding = semantic_model.encode([query], normalize_embeddings=True)
        content_embeddings = _load_pickle("semantic_embeddings.pkl")
        scores = cosine_similarity(query_embedding, content_embeddings)[0]
    else:
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, tfidf_matrix)[0]

    for subject in subject_values:
        subject_indexes = courses.index[courses["subject"] == subject]
        subject_scores[subject] = float(np.max(scores[subject_indexes.to_numpy()]))
    matched_subject = max(subject_scores, key=subject_scores.get)
    return matched_subject, f"semantic search matched '{query}' to {matched_subject}"


@app.on_event("startup")
def load_resources() -> None:
    global courses, vectorizer, tfidf_matrix, cosine_similarity_matrix, semantic_similarity_matrix
    courses = pd.read_csv(DATA_PATH)
    courses["course_title"] = courses["course_title"].fillna("").astype(str)
    courses["subject"] = courses["subject"].fillna("").astype(str)
    courses["level"] = courses["level"].fillna("").astype(str)
    courses["is_paid"] = courses["is_paid"].astype(str).str.lower().isin(["true", "1", "yes"])
    vectorizer = _load_pickle("tfidf_vectorizer.pkl")
    tfidf_matrix = _load_pickle("tfidf_matrix.pkl")
    cosine_similarity_matrix = _load_pickle("cosine_similarity.pkl")
    semantic_path = ARTIFACT_DIR / "semantic_similarity.pkl"
    semantic_similarity_matrix = _load_pickle("semantic_similarity.pkl") if semantic_path.exists() else None


@app.get("/courses")
def get_courses(
    subject: Optional[str] = None,
    level: Optional[str] = None,
    is_paid: Optional[bool] = None,
    limit: int = Query(100, ge=1, le=5000),
):
    result = _filtered_courses(subject, level, is_paid)
    return {"total": int(len(result)), "courses": [_course_payload(row) for _, row in result.head(limit).iterrows()]}


@app.get("/search")
def search_courses(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=100)):
    matches = courses[courses["course_title"].str.contains(q, case=False, na=False, regex=False)].head(limit)
    return {"total": int(len(matches)), "courses": [_course_payload(row) for _, row in matches.iterrows()]}


@app.get("/recommend")
def recommend_courses(title: str = Query(..., min_length=1), top_n: int = Query(10, ge=1, le=50)):
    exact_matches = courses.index[courses["course_title"].str.casefold() == title.casefold()].tolist()
    if not exact_matches:
        partial_matches = courses.index[courses["course_title"].str.contains(title, case=False, na=False, regex=False)].tolist()
        if not partial_matches:
            raise HTTPException(status_code=404, detail="Course title not found")
        course_index = partial_matches[0]
    else:
        course_index = exact_matches[0]

    tfidf_scores = np.asarray(cosine_similarity_matrix[course_index]).ravel()
    semantic_scores = np.asarray(semantic_similarity_matrix[course_index]).ravel() if semantic_similarity_matrix is not None else tfidf_scores
    scores = 0.5 * tfidf_scores + 0.5 * semantic_scores
    popularity = (
        pd.to_numeric(courses["num_subscribers_normalized"], errors="coerce").fillna(0)
        + pd.to_numeric(courses["num_reviews_normalized"], errors="coerce").fillna(0)
    ) / 2
    hybrid = 0.7 * scores + 0.3 * popularity.to_numpy()
    ranking = np.argsort(-hybrid)
    ranking = [index for index in ranking if index != course_index][:top_n]

    recommendations = []
    for index in ranking:
        payload = _course_payload(courses.iloc[index])
        payload.update({
            "similarity_score": round(float(scores[index]), 4),
            "tfidf_score": round(float(tfidf_scores[index]), 4),
            "semantic_score": round(float(semantic_scores[index]), 4),
            "popularity_score": round(float(popularity.iloc[index]), 4),
            "hybrid_score": round(float(hybrid[index]), 4),
            "explanation": f"Matches {courses.iloc[course_index]['subject']} content and has a popularity score of {popularity.iloc[index]:.2f}.",
        })
        recommendations.append(payload)
    return {"source_course": _course_payload(courses.iloc[course_index]), "recommendations": recommendations}


@app.post("/learning-path")
def learning_path(profile: LearningProfile):
    matched_subject, match_reason = _resolve_goal_subject(profile.subject)
    eligible = _filtered_courses(matched_subject, None, profile.is_paid)
    if eligible.empty:
        raise HTTPException(status_code=404, detail="No courses found for this subject")

    target_level = profile.level.casefold()
    level_order = {"beginner level": 0, "intermediate level": 1, "expert level": 2, "all levels": 1}
    target_rank = level_order.get(target_level, 0)
    eligible = eligible.copy()
    eligible["level_rank"] = eligible["level"].str.casefold().map(level_order).fillna(target_rank)
    eligible["level_distance"] = (eligible["level_rank"] - target_rank).abs()
    eligible["popularity"] = (
        pd.to_numeric(eligible["num_subscribers_normalized"], errors="coerce").fillna(0)
        + pd.to_numeric(eligible["num_reviews_normalized"], errors="coerce").fillna(0)
    ) / 2
    eligible = eligible.sort_values(["level_distance", "popularity"], ascending=[True, False])
    selected = []
    seen_levels = set()
    for _, row in eligible.iterrows():
        level_name = row["level"].casefold()
        if level_name not in seen_levels or len(selected) < 3:
            selected.append(row)
            seen_levels.add(level_name)
        if len(selected) == 3:
            break

    path = []
    for position, row in enumerate(selected, start=1):
        payload = _course_payload(row)
        estimated_weeks = max(1, round(float(row["content_duration"]) / profile.hours_per_week))
        payload.update({
            "step": position,
            "estimated_weeks": estimated_weeks,
            "explanation": f"Step {position}: {row['level']} course in {row['subject']}, selected for your {profile.hours_per_week:g} hours/week study plan.",
        })
        path.append(payload)
    return {"profile": profile.model_dump(), "matched_subject": matched_subject, "match_reason": match_reason, "learning_path": path}
