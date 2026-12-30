"""Sidebar and page navigation. Start with: python app.py"""
import gradio as gr

from pages import mpl_page, ollama_page, rag_page, sns_page

SECTIONS = {
    "Visualization(ML)": ["Matplotlib", "Seaborn"],
    "Ollama and RAG(AI-LLM)": ["Gradio Ollama", "Naive RAG"],
}
PAGES = [name for names in SECTIONS.values() for name in names]

# size of the sidebar items: change these numbers to make them bigger or smaller
CSS = """
.nav-btn { font-size: 13px !important; min-height: 32px !important;
           padding: 4px 8px !important; justify-content: center !important; }
/* dropdowns and buttons on the data pages: compact instead of full width */
.pick, .form:has(> .pick) { max-width: 420px !important; align-self: flex-start !important; margin-left: 0 !important; }
.act  { width: 220px !important; min-width: 220px !important; align-self: flex-start !important;
        font-size: 14px !important; min-height: 36px !important; }
"""

with gr.Blocks(title="Data Viz & AI Analytics Studio") as app:
    buttons = {}
    with gr.Sidebar(width=270):      # smaller number = narrower buttons
        for section, names in SECTIONS.items():
            gr.Markdown(f"#### {section}")
            for name in names:
                buttons[name] = gr.Button(name, elem_classes="nav-btn",
                                          variant="primary" if name == PAGES[0] else "secondary")
        with gr.Column(visible=False) as rag_settings:
            settings = rag_page.build_settings()

    title = gr.Markdown(f"# {PAGES[0]}")
    columns = {}
    builders = {
        "Matplotlib": mpl_page.build,
        "Seaborn": sns_page.build,
        "Gradio Ollama": ollama_page.build,
        "Naive RAG": lambda: rag_page.build(app, settings),
    }
    for name in PAGES:
        with gr.Column(visible=name == PAGES[0]) as columns[name]:
            builders[name]()

    def open_page(selected):
        """Show one page, highlight its button and show the RAG settings when needed."""
        return ([f"# {selected}", gr.update(visible=selected == "Naive RAG")]
                + [gr.update(visible=name == selected) for name in PAGES]
                + [gr.update(variant="primary" if name == selected else "secondary") for name in PAGES])

    outputs = [title, rag_settings, *columns.values(), *buttons.values()]
    for name, button in buttons.items():
        button.click(lambda selected=name: open_page(selected), None, outputs)

if __name__ == "__main__":
    app.queue().launch(css=CSS)
