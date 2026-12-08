"""Docker build step: train the local NLP models from source and cache the embedding model.

Deployment staging deliberately never ships pickles (see stage_hf_deployment.py), so the
image must produce its own artifacts. Training uses a throwaway database: no production
data or secrets exist at build time. With no RAG chunks the optional curriculum
TF-IDF/FAISS corpus is skipped; its loaders return None and fall back. An admin can
build it later from the retrain action once the curriculum is indexed.
"""
import os
import sys
import tempfile
from pathlib import Path

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main(argv: list[str]) -> int:
    build_db = Path(tempfile.mkdtemp()) / "build.db"
    os.environ["APP_ENV"] = "development"
    os.environ["DATABASE_PATH"] = str(build_db)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from app.llm.factory import NLP_MODEL_DIR, REQUIRED_NLP_ARTIFACTS
    from app.rag.store import init_rag_tables
    from app.nlp.trainer import train_models

    init_rag_tables()
    results = train_models()
    for name, info in results.items():
        if isinstance(info, dict) and "cv_accuracy" in info:
            print(f"{name}: {info['samples']} samples, CV accuracy {info['cv_accuracy']:.3f}")

    missing = [n for n in REQUIRED_NLP_ARTIFACTS if not (NLP_MODEL_DIR / n).is_file()]
    if missing:
        print(f"missing artifacts: {missing}", file=sys.stderr)
        return 1

    if "--skip-embeddings" not in argv:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(EMBEDDING_MODEL)
        print(f"cached {EMBEDDING_MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
