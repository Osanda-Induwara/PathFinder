from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "udemy_cleaned.csv"
ARTIFACT_DIR = ROOT_DIR / "ml" / "artifacts"


def dcg(relevance):
    relevance = np.asarray(relevance)
    return float(np.sum((2**relevance - 1) / np.log2(np.arange(2, len(relevance) + 2))))


def evaluate(scores, courses, k=10):
    subjects = courses["subject"].fillna("").str.casefold().to_numpy()
    levels = courses["level"].fillna("").str.casefold().to_numpy()
    precisions, recalls, ndcgs = [], [], []
    for source_index in range(len(courses)):
        relevant = (subjects == subjects[source_index]) & (levels == levels[source_index])
        relevant[source_index] = False
        ranking = np.argsort(-scores[source_index])
        ranking = ranking[ranking != source_index][:k]
        hits = relevant[ranking]
        ideal_count = min(k, int(relevant.sum()))
        precisions.append(float(hits.mean()))
        recalls.append(float(hits.sum() / relevant.sum()) if relevant.sum() else 0.0)
        ideal = dcg(np.ones(ideal_count)) if ideal_count else 1.0
        ndcgs.append(dcg(hits.astype(int)) / ideal)
    return {
        f"precision_at_{k}": round(float(np.mean(precisions)), 4),
        f"recall_at_{k}": round(float(np.mean(recalls)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)), 4),
    }


def main():
    courses = pd.read_csv(DATA_PATH)
    with (ARTIFACT_DIR / "tfidf_matrix.pkl").open("rb") as file:
        tfidf_matrix = pickle.load(file)
    tfidf_scores = cosine_similarity(tfidf_matrix)
    popularity = (
        courses["num_subscribers_normalized"].fillna(0)
        + courses["num_reviews_normalized"].fillna(0)
    ).to_numpy() / 2
    popularity_scores = np.tile(popularity, (len(courses), 1))
    with (ARTIFACT_DIR / "semantic_similarity.pkl").open("rb") as file:
        semantic_scores = pickle.load(file)

    results = {
        "popularity_baseline": evaluate(popularity_scores, courses),
        "tfidf_baseline": evaluate(tfidf_scores, courses),
        "semantic_model": evaluate(semantic_scores, courses),
        "hybrid_model": evaluate(0.35 * tfidf_scores + 0.35 * semantic_scores + 0.3 * popularity_scores, courses),
    }
    output_path = ROOT_DIR / "ml" / "evaluation_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
