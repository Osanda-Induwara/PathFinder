from pathlib import Path
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "udemy_cleaned.csv"
ARTIFACT_DIR = ROOT_DIR / "ml" / "artifacts"


def main() -> None:
    courses = pd.read_csv(DATA_PATH)
    content = courses["content"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(content)
    cosine_similarity_matrix = cosine_similarity(tfidf_matrix)
    semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
    semantic_embeddings = semantic_model.encode(content.tolist(), normalize_embeddings=True, show_progress_bar=True)
    semantic_similarity_matrix = cosine_similarity(semantic_embeddings)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "tfidf_vectorizer.pkl": vectorizer,
        "tfidf_matrix.pkl": tfidf_matrix,
        "cosine_similarity.pkl": cosine_similarity_matrix,
        "semantic_similarity.pkl": semantic_similarity_matrix,
        "semantic_embeddings.pkl": semantic_embeddings,
    }
    for filename, value in artifacts.items():
        with (ARTIFACT_DIR / filename).open("wb") as file:
            pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Trained PathFinder on {len(courses)} courses")
    print(f"TF-IDF shape: {tfidf_matrix.shape}")
    print(f"Semantic embedding shape: {semantic_embeddings.shape}")
    print(f"Saved artifacts to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
