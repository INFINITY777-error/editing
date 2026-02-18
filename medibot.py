import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

DB_FAISS_PATH = "vectorstore/db_faiss"

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Don't provide anything out of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt


def format_source_documents(source_docs):
    """Format source documents into clean, readable markdown."""
    if not source_docs:
        return ""
    formatted = "\n\n---\n📚 **Sources**\n"
    for i, doc in enumerate(source_docs, 1):
        meta = doc.metadata
        source_file = os.path.basename(meta.get("source", "Unknown"))
        page = meta.get("page", "N/A")
        snippet = doc.page_content.strip().replace("\n", " ")[:200]
        if len(doc.page_content.strip()) > 200:
            snippet += "..."
        formatted += f"\n**[{i}] {source_file}** — Page {page}\n> {snippet}\n"
    return formatted


def main():
    st.set_page_config(page_title="MediBot", page_icon="🏥", layout="centered")
    st.title("🏥 MediBot — AI Medical Assistant")
    st.caption("Powered by RAG | Ask questions about medical topics from the knowledge base.")

    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        st.error("❌ GROQ_API_KEY not found. Please add it to your .env file.")
        st.stop()

    try:
        vectorstore = get_vectorstore()
    except Exception as e:
        st.error(f"❌ Failed to load vector store: {str(e)}\nMake sure you have run create_memory_for_llm.py first.")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a medical question...")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=ChatGroq(
                            model_name="llama-3.3-70b-versatile",  # Free, actively supported Groq model
                            temperature=0.0,
                            groq_api_key=groq_api_key,
                        ),
                        chain_type="stuff",
                        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
                        return_source_documents=True,
                        chain_type_kwargs={"prompt": set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)},
                    )

                    response = qa_chain.invoke({"query": prompt})
                    result = response["result"]
                    source_docs = response.get("source_documents", [])

                    full_response = result + format_source_documents(source_docs)
                    st.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})

                except Exception as e:
                    st.error(f"⚠️ Error: {str(e)}")


if __name__ == "__main__":
    main()
