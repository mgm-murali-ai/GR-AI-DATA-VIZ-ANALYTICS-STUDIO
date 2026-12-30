"""Model list and helpers shared by the Ollama and RAG pages."""
import queue
import threading
import time

import gradio as gr
import httpx
import ollama

# add a model here after downloading it with `ollama pull`
MODELS = ["mistral:latest", "llama3.2:3b", "deepseek-r1:1.5b", "gemma3:270m"]

OLLAMA_ERRORS = (ConnectionError, ollama.ResponseError, httpx.HTTPError)


def model_dropdown(label, preferred, css_class=None):
    return gr.Dropdown(MODELS, value=preferred, label=label, interactive=True,
                       elem_classes=css_class)


def timed(label, make_pieces):
    """Run a slow model call in the background.

    Yields (finished, text): first a timer, then the answer as it grows.
    """
    inbox = queue.Queue()

    def work():
        try:
            for piece in make_pieces():
                inbox.put(("piece", piece))
            inbox.put(("done", None))
        except Exception as error:      # handed to the page that is waiting
            inbox.put(("error", error))

    threading.Thread(target=work, daemon=True).start()
    start, text = time.time(), ""
    while True:
        try:
            kind, value = inbox.get(timeout=1)
        except queue.Empty:
            if not text:
                yield False, f"⏳ {label}... {int(time.time() - start)} s"
            continue
        if kind == "error":
            raise value
        if kind == "done":
            yield True, text
            return
        text += value
        if text.strip():
            yield False, text
