"""Naive RAG page (the retrieval code is in the rag folder)."""
import os
from pathlib import Path

import gradio as gr

from models import model_dropdown
from rag.pipeline import ask, ingest
from rag.vector_store import (ALL, UPLOADS, check_company_name, delete_company, get_chunks,
                              get_companies, get_sources, remove_source, save_company_file)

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
    company = gr.Dropdown([ALL, *get_companies(), UPLOADS], value=ALL, label="Company",
                          interactive=True)
    top_k = gr.Slider(1, 16, value=12, step=1, label="Retrieved chunks (Top-K)")
    provider.change(lambda p: (gr.update(visible=p == LOCAL), gr.update(visible=p == CLOUD)),
                    provider, [local_model, cloud_model])
    return provider, local_model, cloud_model, company, top_k


def source_list(results):
    return "\n\n".join(
        f"**{r['source']}** · hybrid {r['score']:.3f} · semantic {r['semantic_score']:.3f} · "
        f"keyword {r['keyword_score']:.3f}\n\n```\n{r['content'][:700]}\n```"
        for r in results)


def reply(question, history, provider, local_model, cloud_model, company, top_k):
    if not question.strip():
        yield history, "", ""
        return
    history = history + [{"role": "user", "content": question},
                         {"role": "assistant", "content": "⏳ Retrieving context and generating answer..."}]
    yield history, "", ""
    results = []
    try:
        if not get_chunks(company):
            answer = f"No documents loaded for '{company}'. Upload and process a document first."
        else:
            model = local_model if provider == LOCAL else cloud_model
            answer, results = ask(question, provider, int(top_k), model, company)
    except Exception as error:      # show any failure in the chat
        answer = (f"Generation failed: {error}\n\nCheck Ollama/model for local mode, "
                  "or API secrets for cloud mode.")
    history[-1] = {"role": "assistant", "content": answer}
    yield history, "", source_list(results)


def process(files, name, selected, progress=gr.Progress()):
    """Index the files; with a company name, add them to that company."""
    if not files:
        return "Choose a file first.", gr.update()
    company = ""
    if name.strip():
        try:
            company = check_company_name(name)
        except ValueError as error:
            return f"❌ {error}", gr.update()
    lines, added = [], 0
    for path in progress.tqdm(files, desc="Indexing"):
        path = Path(path)
        try:
            data = path.read_bytes()
            source = f"{company} - {path.name}" if company else path.name
            lines.append(f"✅ {path.name}: indexed {ingest(source, data)} chunks.")
            if company:
                save_company_file(company, path.name, data)
            added += 1
        except Exception as error:
            lines.append(f"❌ {path.name}: {error}")
    if company and added:
        lines.append(f"✅ Added {added} files to **{company}**.")
        return "\n\n".join(lines), company_choices(company)     # switch to that company
    return "\n\n".join(lines), gr.update()


def documents(company):
    return gr.update(choices=get_sources(company), value=None)


def confirm_label(company):
    if company in get_companies():
        return f"Yes, remove {company} and all its documents"
    return "Pick a company in the sidebar to delete it"


def company_choices(company):
    choices = [ALL, *get_companies(), UPLOADS]
    return gr.update(choices=choices, value=company if company in choices else ALL)


def reset_confirm(company):
    return gr.update(value=False, label=confirm_label(company),
                     interactive=company in get_companies())


def remove_company(company, confirmed):
    if not confirmed or company not in get_companies():
        return gr.update(), ""
    try:
        delete_company(company)
    except Exception as error:
        return gr.update(), f"❌ Could not delete {company}: {error}"
    return company_choices(ALL), f"✅ Deleted {company}."


def build(page, settings):
    company = settings[3]     # the Company dropdown in the sidebar
    gr.HTML(BANNER)
    with gr.Tab("💬 Ask questions"):
        chat = gr.Chatbot(show_label=False, height=180)        # full width; change height here
        with gr.Accordion("Retrieved sources", open=False, elem_classes="pick"):
            sources = gr.Markdown()
        question = gr.Textbox(show_label=False, submit_btn=True, elem_classes="pick",
                              placeholder="Ask a question about your documents...")
    with gr.Tab("📚 Manage documents"):
        company_name = gr.Textbox(label="Company name (leave empty for My uploads)",
                                  placeholder="For example: Acme Retail", elem_classes="pick")
        uploads = gr.File(label="Upload TXT, MD, PDF, DOCX, HTML or PPTX", file_count="multiple",
                          file_types=[".txt", ".md", ".pdf", ".docx", ".html", ".htm", ".pptx"], elem_classes="pick")
        process_button = gr.Button("Process uploaded documents", variant="primary",
                                   size="sm", elem_classes="act")
        status = gr.Markdown()
        indexed = gr.Dropdown(get_sources(), value=None, label="Indexed documents", interactive=True,
                              elem_classes="pick")
        delete = gr.Button("Delete selected document", variant="stop", size="sm", elem_classes="act")
        gr.Markdown("#### Delete a company")
        confirm = gr.Checkbox(label=confirm_label(ALL), value=False, interactive=False,
                              elem_classes="pick")
        delete_all = gr.Button("Delete selected company", variant="stop", size="sm",
                               elem_classes="act", interactive=False)
        company_status = gr.Markdown()
    with gr.Tab("ℹ️ About"):
        gr.Markdown(ABOUT)

    question.submit(reply, [question, chat, *settings], [chat, question, sources],
                    concurrency_id="llm")
    process_button.click(process, [uploads, company_name, company], [status, company]
                         ).then(documents, company, indexed)

    def delete_document(name, company):
        if name:
            remove_source(name)
        return documents(company)

    delete.click(delete_document, [indexed, company], indexed)
    company.change(documents, company, indexed)
    company.change(reset_confirm, company, confirm)
    confirm.change(lambda yes: gr.update(interactive=yes), confirm, delete_all)
    delete_all.click(remove_company, [company, confirm], [company, company_status])
    page.load(documents, company, indexed)
    page.load(company_choices, company, company)     # drop companies deleted since start-up
