"""
ranker.py
---------
Two methods to rank resumes against a job description:

Method 1 — TF-IDF + Cosine Similarity  (default, fast)
    - Converts text into keyword frequency vectors
    - Cosine similarity finds which resume "overlaps" most with the JD
    - Simple, fast, works well when skills/keywords match

Method 2 — BERT Sentence Embeddings  (optional, more accurate)
    - Uses a pre-trained language model to convert text into meaning vectors
    - Can understand that "Python developer" ≈ "software engineer"
    - Slower first run (downloads the model), then fast
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import config


# ============================================================
# METHOD 1: TF-IDF + Cosine Similarity
# ============================================================

def rank_tfidf(job_description, resumes):
    """
    Rank resumes using TF-IDF + cosine similarity.

    How it works:
    - Build a vocabulary from the JD + all resumes combined
    - Convert each document into a vector of word frequencies (TF-IDF weighted)
    - Compute cosine similarity between the JD vector and each resume vector
    - Higher similarity = better match

    Args:
        job_description : str — the job description text
        resumes         : dict { filename: text }

    Returns:
        list of (filename, score) sorted by score descending
    """
    filenames = list(resumes.keys())
    texts     = list(resumes.values())

    # Combine JD + all resumes into one list for the vectorizer
    all_docs = [job_description] + texts

    # TF-IDF vectorizer
    # max_features: limits vocabulary size for speed
    # ngram_range:  also considers word pairs like "machine learning"
    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        stop_words="english"    # removes "the", "is", "and", etc.
    )

    tfidf_matrix = vectorizer.fit_transform(all_docs)

    jd_vector      = tfidf_matrix[0]       # job description vector
    resume_vectors = tfidf_matrix[1:]       # all resume vectors

    # Compute cosine similarity between JD and each resume
    scores = cosine_similarity(jd_vector, resume_vectors).flatten()

    # Pair filenames with scores and sort
    results = sorted(
        zip(filenames, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return results


# ============================================================
# METHOD 2: BERT Sentence Embeddings
# ============================================================

def rank_bert(job_description, resumes):
    """
    Rank resumes using BERT sentence embeddings (semantic similarity).

    Uses the sentence-transformers library which wraps HuggingFace models.
    The model converts text into a 384-dimensional meaning vector.
    Cosine similarity is then computed between JD and resume vectors.

    Args:
        job_description : str
        resumes         : dict { filename: text }

    Returns:
        list of (filename, score) sorted by score descending
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[ERROR] sentence-transformers not installed.")
        print("  Run: pip install sentence-transformers")
        return []

    print(f"\n🤖 Loading BERT model: {config.BERT_MODEL}")
    print("   (First run downloads ~90MB — wait a moment)")
    model = SentenceTransformer(config.BERT_MODEL)

    filenames   = list(resumes.keys())
    resume_texts = list(resumes.values())

    # BERT works better on shorter chunks — truncate if needed
    # MiniLM handles up to 512 tokens (~400 words)
    def truncate(text, max_words=400):
        return " ".join(text.split()[:max_words])

    jd_truncated     = truncate(job_description)
    resumes_truncated = [truncate(t) for t in resume_texts]

    print("   Encoding job description...")
    jd_embedding = model.encode([jd_truncated])

    print("   Encoding resumes...")
    resume_embeddings = model.encode(resumes_truncated, show_progress_bar=True)

    # Cosine similarity
    scores = cosine_similarity(jd_embedding, resume_embeddings).flatten()

    results = sorted(
        zip(filenames, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return results


# ============================================================
# UNIFIED RANKER
# ============================================================

def rank_resumes(job_description, resumes, method=None):
    """
    Choose ranking method from config and run it.

    Args:
        job_description : str
        resumes         : dict { filename: text }
        method          : "tfidf" or "bert" (defaults to config.RANKING_METHOD)

    Returns:
        list of (filename, score) sorted by score descending
    """
    method = method or config.RANKING_METHOD

    if method == "bert":
        return rank_bert(job_description, resumes)
    else:
        return rank_tfidf(job_description, resumes)
