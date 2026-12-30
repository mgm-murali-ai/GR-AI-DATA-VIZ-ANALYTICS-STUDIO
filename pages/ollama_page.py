"""Gradio version of RegularSessionCode/streamlit-integration-with-ollama.py."""
import gradio as gr
import ollama

from models import OLLAMA_ERRORS, model_dropdown, timed

client = ollama.Client(host="http://localhost:11434")


def generate(model, prompt):
    if not prompt.strip():
        yield "⚠️ Please enter a valid prompt."
        return

    def pieces():
        for chunk in client.chat(model=model, stream=True,
                                 messages=[{"role": "user", "content": prompt}]):
            if chunk.message.content:
                yield chunk.message.content

    try:
        for done, text in timed("Thinking", pieces):
            if done:
                text = "✅ Response generated successfully by LLM.\n\n" + text
            yield text
    except OLLAMA_ERRORS as error:
        yield f"❌ Ollama could not answer: {error}"


def build():
    gr.Markdown("### Mr.Murali 🤖 - Ollama App- Custom LLM Model")
    model = model_dropdown("Model", "deepseek-r1:1.5b", "pick")
    prompt = gr.Textbox(label="Enter your prompt:", lines=4, elem_classes="pick")
    button = gr.Button("Generate Response", variant="primary", size="sm", elem_classes="act")
    output = gr.Markdown()
    button.click(generate, [model, prompt], output,
                 concurrency_id="llm", show_progress="hidden")
