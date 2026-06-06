"""
Configuration: the job description (JD) understanding, encoded as data.

Everything here is derived from job_description.md. The goal is to capture what
the role *means*, not just the keywords it contains. Each constant below maps to
an explicit requirement, preference, or disqualifier stated in the JD.

This file is intentionally readable: a reviewer should be able to trace every
scoring decision back to a line in the JD.
"""

from datetime import date

# Reference "today" for recency / honeypot date math. Derived from the dataset's
# signal date envelope (latest activity ~2026-05). Fixed for reproducibility.
REFERENCE_DATE = date(2026, 6, 6)

# ---------------------------------------------------------------------------
# Composite weights (sum ~= 1.0). These are the base-fit components.
# ---------------------------------------------------------------------------
WEIGHTS = {
    "title_role_fit": 0.26,        # Is this actually an ML/SWE/data engineer?
    "production_ai_fit": 0.24,     # Real retrieval/ranking/embeddings production work
    "semantic_fit": 0.15,          # BM25 dual-query similarity to the JD
    "experience_fit": 0.12,        # 5-9 yrs, sweet spot 6-8
    "company_type_fit": 0.12,      # product company vs pure services/consulting
    "location_fit": 0.07,          # Pune/Noida/NCR/relocate
    "education_fit": 0.04,         # minor: institution tier
}

# ---------------------------------------------------------------------------
# TITLE / ROLE FIT
# The single strongest anti-keyword-stuffer signal. A "Marketing Manager" who
# lists every AI skill is NOT a fit; an engineer who built recsys is.
# ---------------------------------------------------------------------------
# Strong-fit role tokens (current / recent title)
STRONG_ENGINEER_TITLES = [
    "machine learning engineer", "ml engineer", "ai engineer",
    "applied scientist", "research engineer", "data scientist",
    "search engineer", "relevance engineer", "ranking engineer",
    "recommendation", "nlp engineer", "ml scientist",
]
# Adjacent engineering titles (capable of transitioning; partial credit)
ADJACENT_ENGINEER_TITLES = [
    "software engineer", "backend engineer", "data engineer",
    "platform engineer", "analytics engineer", "full stack",
    "sde", "software developer", "staff engineer", "principal engineer",
]
# Clear non-fit titles. Keyword stuffers usually sit here.
NON_FIT_TITLES = [
    "marketing manager", "hr manager", "human resources", "accountant",
    "sales executive", "graphic designer", "content writer",
    "civil engineer", "mechanical engineer", "operations manager",
    "customer support", "business analyst", "project manager",
    "recruiter", "finance", "interior designer", "teacher",
]

# ---------------------------------------------------------------------------
# PRODUCTION AI / ML FIT
# We weight evidence of actual retrieval/ranking/embeddings systems, not the
# presence of trendy skill tokens alone.
# ---------------------------------------------------------------------------
# Core "this is what the JD wants" concepts. Highest value.
CORE_AI_CONCEPTS = [
    "embedding", "embeddings", "retrieval", "ranking", "rank",
    "recommendation", "recommender", "recsys", "vector search",
    "semantic search", "hybrid search", "information retrieval",
    "learning to rank", "learning-to-rank", "ltr",
    "sentence-transformers", "sentence transformers",
]
# Vector DB / search infra (JD: "things you absolutely need").
VECTOR_INFRA = [
    "pinecone", "weaviate", "qdrant", "milvus", "faiss",
    "opensearch", "elasticsearch", "elastic", "bm25", "vespa",
]
# Embedding model families named in the JD.
EMBEDDING_MODELS = ["bge", "e5", "sentence-transformers", "openai embeddings"]
# Evaluation literacy (JD: NDCG/MRR/MAP, A/B testing).
EVAL_CONCEPTS = ["ndcg", "mrr", "map", "a/b test", "ab test", "offline eval",
                 "evaluation framework", "precision@", "recall@"]
# "Nice to have" (won't reject for absence).
NICE_TO_HAVE = ["lora", "qlora", "peft", "fine-tun", "xgboost", "learning to rank",
                "distributed", "inference optimization", "open source", "open-source"]
# General ML/NLP foundation tokens.
ML_FOUNDATION = ["nlp", "natural language", "transformer", "pytorch", "tensorflow",
                 "deep learning", "machine learning", "ml ", "bert", "llm",
                 "language model", "rag", "retrieval augmented", "vector"]
# Strong Python signal.
PYTHON_TOKENS = ["python", "pyspark", "pytorch", "fastapi", "flask", "pandas", "numpy"]

# ---------------------------------------------------------------------------
# NEGATIVE SIGNALS (JD disqualifiers / "explicitly do NOT want")
# ---------------------------------------------------------------------------
# Pure research with no production.
RESEARCH_TOKENS = ["phd", "postdoc", "research scientist", "academic", "publication",
                   "research lab", "research assistant", "thesis", "university research"]
# CV / speech / robotics WITHOUT NLP/IR.
NON_NLP_DOMAIN = ["computer vision", "image classification", "object detection",
                  "speech recognition", "tts", "robotics", "gans", "image segmentation",
                  "opencv", "yolo", "autonomous"]
# Recent-only LangChain wrappers.
WRAPPER_TOKENS = ["langchain", "llamaindex", "openai api", "prompt engineering",
                  "chatgpt wrapper", "gpt wrapper"]
# Consulting / services firms (JD: bad fit if entire career here).
CONSULTING_FIRMS = ["tcs", "tata consultancy", "infosys", "wipro", "accenture",
                    "cognizant", "capgemini", "hcl", "tech mahindra", "mindtree",
                    "ltimindtree", "mphasis", "deloitte", "ibm services", "dxc"]

# ---------------------------------------------------------------------------
# LOCATION FIT (JD: Pune/Noida preferred; NCR/Mumbai/Hyderabad/Bangalore welcome)
# ---------------------------------------------------------------------------
PREFERRED_LOCATIONS = ["pune", "noida"]
WELCOME_LOCATIONS = ["delhi", "ncr", "gurgaon", "gurugram", "ghaziabad",
                     "mumbai", "hyderabad", "bangalore", "bengaluru", "faridabad"]
TARGET_COUNTRY = "india"

# ---------------------------------------------------------------------------
# EXPERIENCE (JD: 5-9 yrs, ideal 6-8)
# ---------------------------------------------------------------------------
EXP_MIN, EXP_IDEAL_LOW, EXP_IDEAL_HIGH, EXP_MAX = 5.0, 6.0, 8.0, 9.0

# ---------------------------------------------------------------------------
# The JD text itself, used for TF-IDF semantic similarity. Condensed but faithful
# to job_description.md (no network needed; this is the query document).
# ---------------------------------------------------------------------------
JD_TEXT = """
Senior AI Engineer founding team. Own the intelligence layer: ranking, retrieval,
and matching systems that decide what recruiters see when they search for candidates.
Production experience with embeddings-based retrieval systems sentence-transformers
BGE E5 deployed to real users, handled embedding drift index refresh retrieval
quality regression. Production experience with vector databases or hybrid search
infrastructure Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS.
Strong Python and code quality. Hands-on designing evaluation frameworks for ranking
systems NDCG MRR MAP offline to online correlation A/B test interpretation.
Shipped at least one end-to-end ranking search or recommendation system to real
users at meaningful scale. Strong opinions about retrieval hybrid vs dense,
evaluation offline vs online, LLM integration when to fine-tune vs prompt.
Scrappy product engineering attitude willing to ship a working ranker. Applied ML
at product companies not pure services. LLM fine-tuning LoRA QLoRA PEFT, learning to
rank XGBoost neural, HR-tech recruiting marketplace. Located in or willing to
relocate to Pune or Noida. Not title chasers, not framework enthusiasts, not pure
researchers, not consulting-only, not computer vision or speech or robotics only.
"""

# ---------------------------------------------------------------------------
# BM25 DUAL-QUERY TERMS
# POSITIVE = the ideal candidate the JD describes. NEGATIVE = the profiles the JD
# explicitly does NOT want. The semantic signal is norm(pos) - 0.5*norm(neg).
# Multi-word phrases are matched as n-grams (punctuation stripped in preprocess).
# ---------------------------------------------------------------------------
POSITIVE_QUERY = {
    # Core retrieval / ranking (the heart of the role)
    "retrieval": 3.0, "ranking": 3.0, "ranking system": 3.0, "rank": 1.5,
    "information retrieval": 3.0, "vector search": 3.0, "semantic search": 3.0,
    "hybrid search": 2.5, "search engine": 2.0, "search relevance": 2.5,
    "relevance": 2.0, "matching": 1.5,
    "recommendation": 2.5, "recommendation system": 3.0, "recommender": 2.0,
    "recsys": 2.0,
    # Embeddings + vector infra
    "embedding": 2.5, "embeddings": 2.5, "sentence transformers": 2.0,
    "faiss": 2.0, "pinecone": 2.0, "weaviate": 2.0, "qdrant": 2.0, "milvus": 2.0,
    "opensearch": 1.5, "elasticsearch": 1.5, "bm25": 1.5,
    # Evaluation literacy
    "ndcg": 2.0, "mrr": 2.0, "evaluation": 1.5, "offline": 1.0, "experiment": 1.0,
    # ML / NLP foundation
    "nlp": 2.0, "natural language": 2.0, "llm": 1.5, "language model": 1.5,
    "transformer": 1.5, "fine tuning": 1.2, "lora": 1.2, "pytorch": 1.2,
    "machine learning": 1.5, "deep learning": 1.2, "python": 1.0,
    # Shipper / product signals
    "production": 1.5, "scale": 1.0, "product": 1.0, "shipped": 1.0,
    "real users": 1.5,
}

NEGATIVE_QUERY = {
    # Off-target roles (keyword-stuffer giveaways)
    "marketing": 2.0, "sales": 2.0, "accountant": 2.0, "accounting": 2.0,
    "human resources": 2.0, "recruiter": 1.5, "graphic design": 2.0,
    "content writing": 1.5, "brand": 1.5, "campaign": 1.5, "bookkeeping": 2.0,
    "interior": 2.0, "teaching": 1.5, "civil": 1.5, "mechanical": 1.5,
    "customer support": 1.5,
    # Framework-wrapper-only
    "langchain": 1.5, "prompt engineering": 1.0, "chatgpt wrapper": 1.0,
    # Consulting / services
    "consulting": 1.5, "tcs": 1.5, "infosys": 1.5, "wipro": 1.5,
    "accenture": 1.5, "cognizant": 1.5, "capgemini": 1.5,
    # CV / speech / robotics (without NLP)
    "computer vision": 1.5, "image classification": 1.2, "object detection": 1.2,
    "speech recognition": 1.2, "robotics": 1.5, "opencv": 1.2,
}
NEG_WEIGHT = 0.5

# ---------------------------------------------------------------------------
# BEHAVIORAL MODIFIER bounds (JD: down-weight unavailable/unresponsive candidates)
# ---------------------------------------------------------------------------
BEHAVIORAL_FLOOR = 0.45   # worst-case multiplier
BEHAVIORAL_CEIL = 1.10    # best-case boost
INACTIVE_DAYS_SOFT = 60   # start penalizing recency past this
INACTIVE_DAYS_HARD = 180  # heavy penalty past this

# Honeypot multiplier: forces flagged impossible profiles to the bottom.
HONEYPOT_MULTIPLIER = 0.02
