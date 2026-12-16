"""Web front end. Run with:  streamlit run app.py"""
import streamlit as st

import rag_core

st.set_page_config(page_title="Filing Q&A", page_icon="📄")
st.title("📄 Ask a company filing")

filings = rag_core.list_filings()
if not filings:
    st.warning("No filings in the cache folder yet. Run the notebook first.")
    st.stop()

with st.sidebar:
    doc = st.selectbox("Filing", filings)
    method = st.radio("Search method", ["hybrid", "vector", "bm25"])
    k = st.slider("Chunks to retrieve", 1, 8, 5)


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_model():
    return rag_core.get_model()


question = st.text_input("Your question")

if st.button("Ask") and question.strip():
    load_model()
    try:
        with st.spinner("Indexing this filing (first time only)..."):
            rag_core.index_filing(doc)
        with st.spinner("Searching and answering..."):
            result = rag_core.ask(doc, question, method, k)
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
        st.stop()

    st.subheader("Answer")
    st.markdown(result["answer"].replace("$", "\\$"))   # keep $ from becoming maths

    st.subheader("Pages used")
    for c in result["sources"]:
        with st.expander(f"Page {c['page']} (PDF page {c['page'] + 1})"):
            st.text(c["text"])
