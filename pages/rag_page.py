"""Naive RAG page (the retrieval code is in the rag folder)."""
import os
from pathlib import Path

import gradio as gr

from models import model_dropdown
from rag.pipeline import ask, ingest
from rag.vector_store import get_chunks, get_sources, remove_source

LOCAL = "Ollama (local)"
CLOUD = "OpenAI-compatible API (cloud)"

BANNER = """<div style="padding:1.3rem;border-radius:14px;
background:linear-gradient(120deg,#102a43,#176b87)">
<h1 style="color:white;margin:0">AI · Knowledge Assistant</h1>
<p style="color:#dceaf2;margin:.5rem 0 0">Ask questions across your documents using
Retrieval-Augmented Generation.</p></div>"""

ABOUT = """**Workflow:** Upload → extract text → recursive chunking → embeddings → SQLite →
hybrid retrieval → LLM answer.

The keyword component is a simple token-overlap score, not BM25. The hybrid score
is a ranking signal, not a probability. This is a learning prototype, not a
production-ready enterprise system."""


def build_settings():
    """The configuration shown in the sidebar while this page is open."""
    gr.Markdown("### Configuration")
    provider = gr.Radio([LOCAL, CLOUD], value=LOCAL, label="LLM provider")
    local_model = model_dropdown("Ollama model", "llama3.2:3b")
    cloud_model = gr.Textbox(os.getenv("OPENAI_MODEL", ""), label="Cloud model", visible=False,
                             info="Needs the OPENAI_API_KEY environment variable. Your question "
                                  "and the retrieved text are sent to that service.")
    top_k = gr.Slider(1, 8, value=4, step=1, label="Retrieved chunks (Top-K)")
    provider.change(lambda p: (gr.update(visible=p == LOCAL), gr.update(visible=p == CLOUD)),
                    provider, [local_model, cloud_model])
    return provider, local_model, cloud_model, top_k


def source_list(results):
    return "\n\n".join(
        f"**{r['source']}** · hybrid {r['score']:.3f} · semantic {r['semantic_score']:.3f} · "
        f"keyword {r['keyword_score']:.3f}\n\n```\n{r['content'][:700]}\n```"
        for r in results)


def reply(question, history, provider, local_model, cloud_model, top_k):
    if not question.strip():
        yield history, "", ""
        return
    history = history + [{"role": "user", "content": question},
                         {"role": "assistant", "content": "⏳ Retrieving context and generating answer..."}]
    yield history, "", ""
    results = []
    try:
        if not get_chunks():
            answer = "Upload and process a document first."
        else:
            model = local_model if provider == LOCAL else cloud_model
            answer, results = ask(question, provider, int(top_k), model)
    except Exception as error:      # show any failure in the chat
        answer = (f"Generation failed: {error}\n\nCheck Ollama/model for local mode, "
                  "or API secrets for cloud mode.")
    history[-1] = {"role": "assistant", "content": answer}
    yield history, "", source_list(results)


def process(files):
    lines = []
    for path in files or []:
        path = Path(path)
        try:
            lines.append(f"✅ {path.name}: indexed {ingest(path.name, path.read_bytes())} chunks.")
        except Exception as error:
            lines.append(f"❌ {path.name}: {error}")
    return "\n\n".join(lines) or "Choose a file first."


def documents():
    return gr.update(choices=get_sources(), value=None)


def build(page, settings):
    gr.HTML(BANNER)
    with gr.Tab("💬 Ask questions"):
        chat = gr.Chatbot(show_label=False, height=180)        # full width; change height here
        with gr.Accordion("Retrieved sources", open=False, elem_classes="pick"):
            sources = gr.Markdown()
        question = gr.Textbox(show_label=False, submit_btn=True, elem_classes="pick",
                              placeholder="Ask a question about your documents...")
    with gr.Tab("📚 Manage documents"):
        uploads = gr.File(label="Upload TXT, PDF, or DOCX", file_count="multiple",
                          file_types=[".txt", ".pdf", ".docx"], elem_classes="pick")
        process_button = gr.Button("Process uploaded documents", variant="primary",
                                   size="sm", elem_classes="act")
        status = gr.Markdown()
        indexed = gr.Dropdown(get_sources(), value=None, label="Indexed documents", interactive=True,
                              elem_classes="pick")
        delete = gr.Button("Delete selected document", variant="stop", size="sm", elem_classes="act")
    with gr.Tab("ℹ️ About"):
        gr.Markdown(ABOUT)

    question.submit(reply, [question, chat, *settings], [chat, question, sources],
                    concurrency_id="llm")
    process_button.click(process, uploads, status).then(documents, None, indexed)

    def delete_document(name):
        if name:
            remove_source(name)
        return documents()

    delete.click(delete_document, indexed, indexed)
    page.load(documents, None, indexed)
