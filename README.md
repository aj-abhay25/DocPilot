# DocPilot

DocPilot is an AI-powered document chat assistant that lets you upload files (PDF, DOCX, XLSX, CSV, PPTX, TXT, MD), ask questions, get concise answers, generate Mermaid diagrams, and export full chat history.

## Features

- Chat with uploaded documents using retrieval-augmented generation (RAG)
- Supports multiple document formats:
  - PDF, DOCX, XLSX/XLS, CSV, PPTX, TXT, MD
- Auto-generated document summaries
- Suggested starter questions
- Diagram generation in Mermaid for process/flow questions
- Export chat history as TXT, Markdown, or JSON
- Right-aligned user message bubbles with avatar-style UI

## Tech Stack

- Streamlit
- LangChain
- OpenAI (ChatOpenAI)
- FAISS vector store
- scikit-learn TF-IDF embeddings

## Project Structure

- `app.py` - Main Streamlit application
- `requirements.txt` - Python dependencies

## Setup

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies
4. Add your OpenAI API key to `.env`

Example:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Run

```powershell
streamlit run app.py
```

## Usage

1. Upload one or more documents
2. Ask a question in the chat input
3. Review generated answers/diagrams
4. Export chat when needed

## Notes

- Keep your API key private
- For sharing publicly, deploy via Streamlit Community Cloud, a reverse proxy setup, or another hosting platform
