# GR AI Data Viz Analytics Studio

A Gradio learning app that brings together data visualization (Matplotlib and Seaborn),
a local LLM prompt page and a simple RAG assistant. Models run locally with Ollama.

## Pages

| Sidebar section | Page | What it does |
|---|---|---|
| Visualization(ML) | Matplotlib | Data file → Load data → chart → Display chart |
| Visualization(ML) | Seaborn | The same, with Seaborn plots |
| Ollama and RAG(AI-LLM) | Gradio Ollama | Send a prompt to a local model |
| Ollama and RAG(AI-LLM) | Naive RAG | Ask questions about your own TXT, PDF or DOCX documents |

## Setup

1. Install Ollama from https://ollama.com and download the models:

```powershell
ollama pull llama3.2:3b
ollama pull mistral
ollama pull deepseek-r1:1.5b
ollama pull gemma3:270m
```

2. Install the Python packages, with your virtual environment active:

```powershell
pip install -r requirements.txt
```

3. The CSV files are in the `CSV-DATA` folder, so start the app **from this folder**:

```powershell
python app.py
```

4. Open the address shown in the terminal, usually http://127.0.0.1:7860.

The first use of Naive RAG downloads the embedding model `all-MiniLM-L6-v2`.

## Project structure

```
GR-AI-DATA-VIZ-ANALYTICS-STUDIO/        start the app from this folder
├── CSV-DATA/                       CSV files used by the charts
│   ├── data.csv
│   ├── tips.csv
│   └── titanic_ dataset_final.csv
├── pages/
│   ├── chart_ui.py                 controls shared by the two chart pages
│   ├── mpl_page.py                 Matplotlib page
│   ├── sns_page.py                 Seaborn page
│   ├── ollama_page.py              Gradio Ollama page
│   └── rag_page.py                 Naive RAG page
├── rag/                            chunking, embeddings, vector store, retrieval, LLM
├── data/
│   ├── raw/company_hr_policy.txt   sample document
│   └── processed/vector_store.db   SQLite vector store
├── app.py                          sidebar and page navigation
├── common.py                       data files, chart settings, shared helpers
├── models.py                       model list and timer
├── requirements.txt
├── README.md
└── .gitignore
```

## Known limitations

- **AI answers can be wrong.** Check them before relying on them.
- **Speed:** without a dedicated graphics card, an answer can take 1 to 3 minutes.
- **Cloud option in Naive RAG:** sends your question and the retrieved text to that service.
  It needs `OPENAI_API_KEY`.
- **Learning project**, not ready for production use.
