Install uv package manager for python, and python3 installed. 

create venv 'uv venv'
activate 'source .venv/bin/activate'

Run 'uv pip install -r pyproject.toml' to install all necessary dependencies

Create a `.env` file with API keys for the providers you plan to use:

```
# OpenAI
OPENAI_API_KEY=sk-...

# Google Gemini
GOOGLE_API_KEY=AIza...

# Optional config (override defaults)
TEMPERATURE=0.2
GEMINI_MODEL=gemini-1.5-flash-latest
GEMINI_FALLBACK_MODEL=gemini-1.5-pro-latest
GOOGLE_EMBEDDINGS_MODEL=models/text-embedding-004
HUGGINGFACEHUB_REPO_ID=mistralai/Mixtral-8x7B-Instruct-v0.1
HUGGINGFACEHUB_MAX_NEW_TOKENS=512
HUGGINGFACE_EMBEDDINGS_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Hugging Face Hub
HUGGINGFACEHUB_API_TOKEN=hf_...
```

run the app 'uvicorn main:app --reload'

# upload some transacript
curl -X POST "http://localhost:8000/upload" -F "file=@meeting.txt" -F "provider=gemini"

# ask a qn (OpenAI by default)
curl "http://localhost:8000/ask?q=What%20decisions%20were%20made%20in%20the%20meeting?"

# ask with Gemini
curl "http://localhost:8000/ask?q=What%20decisions%20were%20made%20in%20the%20meeting?&provider=gemini"

# ask with Hugging Face
curl "http://localhost:8000/ask?q=What%20decisions%20were%20made%20in%20the%20meeting?&provider=huggingface"

expect a response.

## Streamlit UI

Run the UI (in a separate terminal):

```
streamlit run streamlit_app.py
```

Use the sidebar to select provider and API base URL (default `http://localhost:8000`). Upload a transcript and ask questions from the UI.