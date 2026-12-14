import io

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()
st.set_page_config(page_title="College FAQ Assistant", page_icon="🎓")


@st.cache_resource
def get_embedder():
    return rag.load_embedder()


@st.cache_resource
def get_retriever(data: bytes, name: str):
    return rag.Retriever(rag.load_data(io.BytesIO(data), name), get_embedder())


def show_sources(hits):
    if hits:
        with st.expander(f"Sources ({len(hits)} records)"):
            for h in hits:
                st.markdown(f"**ID {h['id']}**, similarity {h['score']:.2f}")
                st.text(h["text"])


st.title("🎓 College FAQ Assistant")
st.caption("Answers come only from the loaded dataset.")

with st.sidebar:
    upload = st.file_uploader("Use your own dataset", type=["csv", "json"])
    provider = st.selectbox("LLM provider", list(rag.PROVIDERS))
    model = st.selectbox("Model", rag.PROVIDERS[provider])
    k = st.slider("Records to retrieve (top-k)", 1, 8, 3)
    min_score = st.slider("Minimum similarity", 0.0, 0.8, 0.30, 0.05)
    if st.button("Clear chat"):
        st.session_state.history = []

try:
    if upload:
        data, name = upload.getvalue(), upload.name
    else:
        name = "data/college_faq.csv"
        with open(name, "rb") as f:
            data = f.read()
    retriever = get_retriever(data, name)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

if st.session_state.get("dataset") != data:
    st.session_state.dataset, st.session_state.history = data, []
st.sidebar.write(f"{len(retriever.docs)} records indexed")

for turn in st.session_state.history:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_sources(turn["hits"])

if question := st.chat_input("Ask about admissions, fees, hostel, exams..."):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the dataset"):
                text, hits = rag.answer(question, retriever, provider, model, k, min_score)
        except Exception as e:
            st.error(f"The model call failed: {e}")
        else:
            st.write(text)
            show_sources(hits)
            st.session_state.history.append(
                {"question": question, "answer": text, "hits": hits}
            )
