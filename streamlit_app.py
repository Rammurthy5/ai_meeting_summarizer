import os
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="AI Meeting Summarizer", page_icon="📝", layout="centered")

st.title("AI Meeting Summarizer")
st.caption("Upload a transcript, choose a provider, and ask questions.")

with st.sidebar:
    st.header("Backend Settings")
    api_base = st.text_input("API Base URL", value=API_BASE)
    provider = st.selectbox("Provider", options=["openai", "gemini", "huggingface"], index=1)

st.subheader("1) Upload transcript")
uploaded = st.file_uploader("Choose a transcript file", type=["txt", "md"])
if st.button("Upload", disabled=uploaded is None):
    if uploaded is None:
        st.warning("Please select a file first.")
    else:
        files = {"file": (uploaded.name, uploaded.getvalue())}
        data = {"provider": provider}
        try:
            r = requests.post(f"{api_base}/upload", files=files, data=data, timeout=60)
            if r.ok:
                st.success("Uploaded successfully. Vector store created.")
            else:
                st.error(f"Upload failed: {r.status_code} {r.text}")
        except Exception as e:
            st.error(f"Error: {e}")

st.subheader("2) Ask a question")
q = st.text_input("Your question")
if st.button("Ask", disabled=not q):
    try:
        r = requests.get(f"{api_base}/ask", params={"q": q, "provider": provider}, timeout=60)
        if r.ok:
            data = r.json()
            st.write(":blue[Provider:]", data.get("provider"))
            st.write(":green[Answer:]")
            st.write(data.get("answer"))
        else:
            st.error(f"Ask failed: {r.status_code} {r.text}")
    except Exception as e:
        st.error(f"Error: {e}")


