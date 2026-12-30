# GR AI Data Viz Analytics Studio

A Gradio learning app that brings together data visualization (Matplotlib and Seaborn),
a local LLM prompt page and a simple RAG assistant. Models run locally with Ollama.

## Pages

| Sidebar section | Page | What it does |
|---|---|---|
| Visualization(ML) | Matplotlib | Data file → Load data → chart → Display chart |
| Visualization(ML) | Seaborn | The same, with Seaborn plots |
| Ollama and RAG(AI-LLM) | Gradio Ollama | Send a prompt to a local model |
| Ollama and RAG(AI-LLM) | Naive RAG | Ask questions about your own TXT, MD, PDF, DOCX, HTML or PPTX documents |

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

## Company documents in Naive RAG

`data/datasets` holds made-up documents for five companies, from the RAG-Multi-Corpus dataset
(MIT license, © 2025 UDAY ALLU): Aventro Motors, Cendara University, CloudWay-24,
Velvera Technologies and ZX Bank. Load them once, from this folder. It takes a few minutes:

```powershell
python ingest_corpus.py
```

### Choose a company

Pick one in the **Company** dropdown in the sidebar. Answers then come only from its documents,
and the document list on **Manage documents** shows only its files.
**All documents** searches everything, and **My uploads** searches only files added without a
company name.

### Add a company

1. Open **Naive RAG > Manage documents**.
2. Type a company name (letters, numbers, spaces, `-` and `_`). An existing name adds to that company.
3. Choose the files and click **Process uploaded documents**.

Copies are kept in `data/datasets/<company>/uploads`. Git includes them unless you ignore them,
so take care with private documents. A file with the same name replaces the old one.

### Delete a document or a company

- **One document:** choose it under **Indexed documents** and click **Delete selected document**.
- **A whole company:** pick it in the sidebar, tick the confirm box and click
  **Delete selected company**. Its folder moves to `data/removed_datasets`. To get it back, move
  the folder to `data/datasets` and run `python ingest_corpus.py`.

### Supported files

| Type | What gets read |
|---|---|
| TXT, MD | All the text (UTF-8) |
| PDF | Selectable text only, not scanned pages or images |
| DOCX | Paragraphs and tables |
| HTML, HTM | Visible text and tables |
| PPTX | Slide text, tables and speaker notes |

CSV, XLSX, images and the old `.doc` and `.ppt` formats are not supported.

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
├── rag/
│   ├── __init__.py
│   ├── pipeline.py                 document ingestion and question answering
│   ├── readers.py                  text from HTML and PPTX files
│   ├── recursive_chunker.py        splits text into chunks
│   ├── embedding_generator.py      creates embeddings
│   ├── vector_store.py             saves, reads and deletes chunks and companies
│   ├── retriever.py                hybrid search
│   └── llm.py                      prompt and model call
├── data/
│   ├── datasets/                   company documents, one folder each
│   ├── removed_datasets/           companies deleted in the app
│   ├── raw/company_hr_policy.txt   sample document
│   └── processed/vector_store.db   SQLite vector store
├── ingest_corpus.py                loads the company documents
├── app.py                          sidebar and page navigation
├── common.py                       data files, chart settings, shared helpers
├── models.py                       model list and timer
├── requirements.txt
├── README.md
└── .gitignore
```

## Known limitations

- **AI answers can be wrong.** Check them before relying on them.
- **PDF tables** often come out jumbled. Use MD, DOCX or HTML where you can.
- **Speed:** without a dedicated graphics card, an answer can take 1 to 3 minutes.
- **Cloud option in Naive RAG:** sends your question and the retrieved text to that service.
  It needs `OPENAI_API_KEY`.
- **Learning project**, not ready for production use.
