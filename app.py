from dotenv import load_dotenv
import streamlit as st
import os
import numpy as np
import json
from datetime import datetime
from PyPDF2 import PdfReader
from docx import Document
import pandas as pd
from pptx import Presentation
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit_mermaid as stmd
import html
import re


class TfidfEmbeddings(Embeddings):
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self._fitted = False

    def fit(self, texts):
        self.vectorizer.fit(texts)
        self._fitted = True

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0].tolist()


def extract_text(file) -> str:
    ext = os.path.splitext(file.name)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file)
        return "\n".join(p.extract_text() for p in reader.pages if p.extract_text())
    elif ext == ".docx":
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs if p.text)
    elif ext in (".xlsx", ".xls", ".csv"):
        df = pd.read_excel(file) if ext != ".csv" else pd.read_csv(file)
        return df.to_string(index=False)
    elif ext == ".pptx":
        prs = Presentation(file)
        return "\n".join(shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, "text"))
    elif ext == ".txt" or ext == ".md":
        return file.read().decode("utf-8")
    else:
        st.warning(f"Unsupported file type: {file.name}")
        return ""


@st.cache_resource(show_spinner=False)
def build_vectorstore(files):
    # Extract text from all files
    text = ""
    for f in files:
        text += extract_text(f) + "\n"

    # Split into chunks
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    embeddings = TfidfEmbeddings()
    embeddings.fit(chunks)

    return FAISS.from_texts(chunks, embeddings)

def get_llm():
    openai_models = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
    for model in openai_models:
        try:
            llm = ChatOpenAI(model=model, temperature=0, streaming=True)
            llm.invoke("test")
            return llm
        except Exception:
            continue
    return None


def generate_summary(text: str, llm) -> str:
    summary_prompt = PromptTemplate.from_template(
        "Summarize the following document content in 3-4 sentences. "
        "Focus on the main topics covered.\n\nContent:\n{text}"
    )
    chain = summary_prompt | llm | StrOutputParser()
    return chain.invoke({"text": text[:3000]})


def generate_suggested_questions(text: str, llm) -> list:
    q_prompt = PromptTemplate.from_template(
        "Based on the following document content, suggest exactly 4 short questions "
        "a user might ask. Return them as a numbered list 1. 2. 3. 4. only, no extra text.\n\nContent:\n{text}"
    )
    chain = q_prompt | llm | StrOutputParser()
    result = chain.invoke({"text": text[:3000]})
    questions = []
    for line in result.strip().split("\n"):
        line = re.sub(r"^\d+\.\s*", "", line.strip())
        if line:
            questions.append(line)
    return questions[:4]


def export_chat(chat_history: list, fmt: str) -> tuple:
    lines = []
    for msg in chat_history:
        role = "You" if msg["role"] == "user" else "DocPilot"
        lines.append(f"{role}:\n{msg['content']}\n")
    content = "\n".join(lines)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "txt":
        return content.encode(), f"chat_{timestamp}.txt", "text/plain"
    elif fmt == "md":
        md_lines = []
        for msg in chat_history:
            role = "**You**" if msg["role"] == "user" else "**DocPilot**"
            md_lines.append(f"{role}\n\n{msg['content']}\n\n---\n")
        return "\n".join(md_lines).encode(), f"chat_{timestamp}.md", "text/markdown"
    else:
        data = [{"role": m["role"], "content": m["content"]} for m in chat_history]
        return json.dumps(data, indent=2).encode(), f"chat_{timestamp}.json", "application/json"


def main():
    load_dotenv()
    st.set_page_config(page_title="DocPilot", layout="wide")

    st.markdown("""
        <style>
            .block-container { padding-top: 2rem; padding-bottom: 5rem; }
            .stChatMessage { border-radius: 12px; padding: 0.5rem; margin-bottom: 0.25rem; }
            .stFileUploader { border: 1px solid #e0e0e0; border-radius: 8px; padding: 0.5rem; }
            .stButton > button { border-radius: 6px; font-size: 0.75rem; padding: 0.25rem 0.5rem; }
            .suggestion-chip > button {
                border-radius: 20px !important; border: 1px solid #e5e7eb !important;
                background: #f9fafb !important; font-size: 0.8rem !important;
                padding: 0.3rem 0.8rem !important; color: #374151 !important;
            }
            .suggestion-chip > button:hover { background: #f3f4f6 !important; border-color: #6366f1 !important; }
            /* User message bubble - right aligned */
            .user-bubble {
                display: flex;
                justify-content: flex-end;
                align-items: flex-end;
                gap: 0.4rem;
                margin: 0.5rem 0;
            }
            .user-bubble .bubble {
                background: #dbeafe;
                padding: 0.75rem 1rem;
                border-radius: 16px 16px 4px 16px;
                max-width: 70%;
                word-wrap: break-word;
                color: #1e293b;
                font-size: 0.95rem;
            }
            .user-bubble .avatar {
                width: 28px;
                height: 28px;
                border-radius: 50%;
                background: #1d4ed8;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
                margin-bottom: 2px;
            }
            .user-bubble .avatar svg {
                width: 16px;
                height: 16px;
                fill: white;
            }
            /* Assistant messages - left aligned */
            [data-testid="stChatMessage"] {
                margin-right: 25% !important;
            }
            /* Thinking dots animation */
            .thinking-dots {
                color: #9ca3af;
                font-size: 1.5rem;
                letter-spacing: 0.3rem;
                animation: pulse 1.5s ease-in-out infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 0.3; }
                50% { opacity: 1; }
            }
        </style>
    """, unsafe_allow_html=True)

    for key, default in [("chat_history", []), ("file_uploader_key", 0),
                         ("summaries", {}), ("suggested_questions", []),
                         ("doc_text", ""), ("pending_question", None)]:
        if key not in st.session_state:
            st.session_state[key] = default

    col1, col2, col3 = st.columns([7, 1, 1])
    with col1:
        st.markdown("## DocPilot")
        st.caption("Upload documents and ask questions. Supports PDF, Word, Excel, PowerPoint, CSV, TXT and Markdown.")
    with col2:
        st.write("")
        st.write("")
        if st.session_state.chat_history:
            export_fmt = st.selectbox("fmt", ["txt", "md", "json"], label_visibility="collapsed", key="export_fmt")
    with col3:
        st.write("")
        st.write("")
        if st.session_state.chat_history:
            data, fname, mime = export_chat(st.session_state.chat_history, st.session_state.get("export_fmt", "txt"))
            st.download_button("Export", data=data, file_name=fname, mime=mime, use_container_width=True)
        if st.button("Clear", type="secondary", use_container_width=True):
            for key in ["chat_history", "summaries", "suggested_questions", "doc_text"]:
                st.session_state[key] = [] if isinstance(st.session_state[key], list) else ({} if isinstance(st.session_state[key], dict) else "")
            st.session_state.file_uploader_key += 1
            st.cache_resource.clear()
            st.rerun()

    st.divider()

    files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "xlsx", "xls", "csv", "pptx", "txt", "md"],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.file_uploader_key}"
    )

    if files:
        with st.spinner("Indexing documents..."):
            vectorstore = build_vectorstore(tuple(files))

        llm = get_llm()
        if llm is None:
            st.error("No OpenAI model is available. Check your OPENAI_API_KEY.")
            st.stop()

        # document summaries + suggested questions
        file_names = [f.name for f in files]
        new_files = [f for f in files if f.name not in st.session_state.summaries]
        if new_files:
            with st.spinner("Generating summaries and suggested questions..."):
                full_text = ""
                for f in new_files:
                    text = extract_text(f)
                    full_text += text + "\n"
                    st.session_state.summaries[f.name] = generate_summary(text, llm)
                st.session_state.doc_text = full_text
                st.session_state.suggested_questions = generate_suggested_questions(full_text, llm)

        with st.expander("Document Summaries", expanded=False):
            for fname, summary in st.session_state.summaries.items():
                if fname in file_names:
                    st.markdown(f"**{fname}**")
                    st.write(summary)
                    st.divider()

        st.success(f"{len(files)} document(s) indexed. You can now ask questions below.")
        st.divider()

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                escaped = html.escape(msg["content"])
                st.markdown(
                    f'<div class="user-bubble"><div class="bubble">{escaped}</div><div class="avatar"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 12a5 5 0 1 0-5-5 5 5 0 0 0 5 5zm0 2c-4.42 0-8 2.24-8 5v1h16v-1c0-2.76-3.58-5-8-5z"/></svg></div></div>',
                    unsafe_allow_html=True
                )
            else:
                with st.chat_message("assistant"):
                    if msg.get("is_mermaid"):
                        stmd.st_mermaid(msg["content"])
                    else:
                        st.markdown(msg["content"])

        # suggested questions as clickable buttons
        if st.session_state.suggested_questions and not st.session_state.chat_history:
            st.markdown("**Suggested questions:**")
            cols = st.columns(2)
            for i, q in enumerate(st.session_state.suggested_questions):
                with cols[i % 2]:
                    st.markdown('<div class="suggestion-chip">', unsafe_allow_html=True)
                    if st.button(q, key=f"sq_{i}", use_container_width=True):
                        st.session_state["prefill_question"] = q
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)

        user_question = st.chat_input("Ask a question about your documents...")

        if not user_question and "prefill_question" in st.session_state:
            user_question = st.session_state.pop("prefill_question")

        if user_question and (not st.session_state.chat_history or st.session_state.chat_history[-1]["role"] == "assistant"):
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            st.session_state.pending_question = user_question
            st.rerun()

        if st.session_state.pending_question:
            user_question = st.session_state.pending_question
            docs = vectorstore.similarity_search(user_question, k=6)

            is_visual = any(w in user_question.lower() for w in ["flow", "diagram", "chart", "visual", "flowchart", "process", "steps", "map"])

            if is_visual:
                prompt = PromptTemplate.from_template(
                    "You are a helpful document assistant. Use ONLY the following context "
                    "to create a Mermaid diagram. Do not use any external knowledge.\n\n"
                    "Context:\n{context}\n\n"
                    "Question: {question}\n\n"
                    "Instructions:\n"
                    "1. If the context does not contain enough information to create a diagram, "
                    "clearly state: 'The provided document does not contain sufficient information to generate a diagram.' Do NOT guess.\n"
                    "2. Return ONLY a valid Mermaid diagram code block.\n"
                    "3. Start with ```mermaid and end with ```.\n"
                    "4. Use flowchart TD or graph TD format.\n"
                    "5. Use only nodes and labels that are directly present in the context.\n"
                    "6. No explanation or text outside the code block.\n"
                )
            else:
                prompt = PromptTemplate.from_template(
                    "You are a helpful document assistant. Use ONLY the following context "
                    "to answer the question in detail. Do not use any external knowledge.\n\n"
                    "Context:\n{context}\n\n"
                    "Question: {question}\n\n"
                    "Instructions:\n"
                    "1. If the context does not contain enough information to answer the "
                    "question, clearly state: 'The provided document does not contain "
                    "sufficient information to answer this question.' Do NOT guess.\n"
                    "2. Start with a brief introductory paragraph summarizing the answer.\n"
                    "3. List key points using bullet points.\n"
                    "4. If the question is a 'how-to' or procedural, provide numbered "
                    "step-by-step instructions.\n"
                    "5. If comparing items, use a markdown table.\n"
                    "6. Include any code snippets, commands, or examples from the context "
                    "as-is using proper markdown code blocks.\n"
                    "7. Pull exact examples, numbers, or data directly from the context.\n"
                    "8. When possible, reference which section or part of the context "
                    "your answer is drawn from.\n"
                    "9. If the question is ambiguous, acknowledge it briefly and answer "
                    "the most likely interpretation.\n"
                    "10. Answer in the same language as the question.\n"
                    "11. End with a short conclusion if needed.\n"
                    "12. Suggest 1-2 related follow-up questions the user might ask.\n"
                )

            chain = prompt | llm | StrOutputParser()
            context = "\n\n".join(doc.page_content for doc in docs)

            with st.chat_message("assistant"):
                if is_visual:
                    thinking = st.empty()
                    thinking.markdown('<div class="thinking-dots">...</div>', unsafe_allow_html=True)
                    response = chain.invoke({"context": context, "question": user_question})
                    thinking.empty()
                    match = re.search(r"```mermaid\n(.*?)```", response, re.DOTALL)
                    if match:
                        mermaid_code = match.group(1).strip()
                        stmd.st_mermaid(mermaid_code)
                        st.session_state.chat_history.append({"role": "assistant", "content": mermaid_code, "is_mermaid": True})
                    else:
                        st.markdown(response)
                        st.session_state.chat_history.append({"role": "assistant", "content": response, "is_mermaid": False})
                else:
                    thinking = st.empty()
                    thinking.markdown('<div class="thinking-dots">...</div>', unsafe_allow_html=True)
                    def stream_response():
                        first = True
                        for chunk in chain.stream({"context": context, "question": user_question}):
                            if first:
                                thinking.empty()
                                first = False
                            yield chunk
                    response = st.write_stream(stream_response())
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.session_state.pending_question = None
            st.rerun()
    else:
        st.info("Upload one or more documents to get started.")


if __name__ == "__main__":
    main()