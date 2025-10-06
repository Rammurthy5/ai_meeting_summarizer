import os

# General generation
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# Gemini chat model defaults aligned to your account's list
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-pro")

# Google text embeddings model
GOOGLE_EMBEDDINGS_MODEL = os.getenv("GOOGLE_EMBEDDINGS_MODEL", "models/text-embedding-004")

# Hugging Face generation repo
HUGGINGFACEHUB_REPO_ID = os.getenv(
    "HUGGINGFACEHUB_REPO_ID",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
)
HUGGINGFACEHUB_MAX_NEW_TOKENS = int(os.getenv("HUGGINGFACEHUB_MAX_NEW_TOKENS", "512"))

# Hugging Face embeddings model
HUGGINGFACE_EMBEDDINGS_MODEL = os.getenv(
    "HUGGINGFACE_EMBEDDINGS_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)


