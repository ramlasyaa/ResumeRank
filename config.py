# ============================================================
# ResumeRank — Configuration
# ============================================================

# --- Paths ---
RESUMES_FOLDER      = "resumes"          # Drop your resume PDFs/DOCX here
JD_FILE             = "job_description.txt"  # The job description text file
OUTPUT_CSV          = "results/ranked_resumes.csv"

# --- Ranking Method ---
# "tfidf"  → Fast, no GPU, great for keyword matching
# "bert"   → Slower, more accurate, understands meaning not just keywords
RANKING_METHOD      = "tfidf"

# --- TF-IDF Settings ---
TFIDF_MAX_FEATURES  = 5000    # How many unique words to consider
TFIDF_NGRAM_RANGE   = (1, 2)  # Use single words AND pairs (e.g. "machine learning")

# --- BERT Settings (only used if RANKING_METHOD = "bert") ---
BERT_MODEL          = "all-MiniLM-L6-v2"   # Fast + good quality sentence model

# --- Output ---
TOP_N               = 10      # Show top N candidates in results
SCORE_THRESHOLD     = 0.0     # Skip resumes below this score (0 = show all)
