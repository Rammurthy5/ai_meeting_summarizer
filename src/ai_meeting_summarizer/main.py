# main.py

import os
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.llms import OpenAI, HuggingFaceHub
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from dotenv import load_dotenv
from config import (
    TEMPERATURE,
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    GOOGLE_EMBEDDINGS_MODEL,
    HUGGINGFACEHUB_REPO_ID,
    HUGGINGFACEHUB_MAX_NEW_TOKENS,
    HUGGINGFACE_EMBEDDINGS_MODEL,
)
import google.generativeai as genai

load_dotenv()

app = FastAPI()

# Allow simple frontends (like local React or HTML forms)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

db = None  # FAISS memory vector store (global)
last_provider = None  # track which provider created the index


prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Use the retrieved context to answer the question. "
     "If you don't know, say you don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

def _normalize_gemini_model(model_id: str) -> str:
    if not model_id:
        return model_id
    if model_id.startswith("models/"):
        return model_id.split("/", 1)[1]
    return model_id

def get_embeddings(provider: str):
    provider_normalized = (provider or "openai").lower()
    if provider_normalized == "openai":
        return OpenAIEmbeddings()
    if provider_normalized == "gemini":
        # Google text embeddings model
        return GoogleGenerativeAIEmbeddings(model=_normalize_gemini_model(GOOGLE_EMBEDDINGS_MODEL), vertexai=False)
    if provider_normalized == "huggingface":
        # Popular sentence transformer
        return HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDINGS_MODEL)
    raise ValueError(f"Unsupported provider for embeddings: {provider}")


@app.post("/upload")
async def upload_transcript(file: UploadFile, provider: str = Form("openai")):
    global db, last_provider
    contents = await file.read()
    text = contents.decode()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents([text])

    # Build embeddings per user-selected provider and store in FAISS
    try:
        index_embeddings = get_embeddings(provider)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    db = FAISS.from_documents(docs, index_embeddings)
    last_provider = provider

    return {"status": "Transcript uploaded and memory created."}

def get_llm(provider: str):
    provider_normalized = (provider or "openai").lower()
    if provider_normalized == "openai":
        # Uses OPENAI_API_KEY from environment
        return OpenAI(temperature=TEMPERATURE)
    if provider_normalized == "gemini":
        # Requires GOOGLE_API_KEY
        return ChatGoogleGenerativeAI(model=_normalize_gemini_model(GEMINI_MODEL), temperature=TEMPERATURE)
    if provider_normalized == "huggingface":
        # Requires HUGGINGFACEHUB_API_TOKEN
        # Choose a reasonable default instruction-tuned model
        return HuggingFaceHub(
            repo_id=HUGGINGFACEHUB_REPO_ID,
            model_kwargs={"temperature": TEMPERATURE, "max_new_tokens": HUGGINGFACEHUB_MAX_NEW_TOKENS}
        )
    raise ValueError(f"Unsupported provider: {provider}")


@app.get("/ask")
async def ask_question(q: str, provider: str = "gemini"):
    global db
    if db is None:
        return JSONResponse(status_code=400, content={"error": "Upload a transcript first."})

    retriever = db.as_retriever()
    try:
        llm = get_llm(provider)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
    )
    try:
        answer = rag_chain.invoke(q)
    except Exception as e:
        # Retry with an alternative Gemini model if provider is gemini
        if (provider or "").lower() == "gemini":
            try:
                llm_fallback = ChatGoogleGenerativeAI(model=_normalize_gemini_model(GEMINI_FALLBACK_MODEL), temperature=TEMPERATURE)
                qa_fallback = RetrievalQA.from_chain_type(llm=llm_fallback, retriever=retriever)
                answer = qa_fallback.run(q)
            except Exception as e2:
                return JSONResponse(status_code=500, content={"error": str(e2)})
        else:
            return JSONResponse(status_code=500, content={"error": str(e)})

    return {"question": q, "answer": answer, "provider": provider}


@app.get("/models/gemini")
async def list_gemini_models():
    try:
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        models = genai.list_models()
        # return only ids and supported methods info
        result = []
        for m in models:
            # Some SDK versions expose 'name', newer expose 'model'
            model_id = getattr(m, "name", None) or getattr(m, "model", None)
            # Supported methods vary; include a compact summary
            result.append({
                "id": model_id,
                "input_token_limit": getattr(m, "input_token_limit", None),
                "output_token_limit": getattr(m, "output_token_limit", None),
                "supported_generation_methods": getattr(m, "supported_generation_methods", None),
            })
        return {"models": result}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

