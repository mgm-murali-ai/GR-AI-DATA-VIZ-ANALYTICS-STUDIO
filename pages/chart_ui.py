"""The controls shared by the Matplotlib and Seaborn pages."""
import gradio as gr

from common import FILES, load_data


def chart_page(charts, make_chart):
    """Data file -> Load data -> Chart -> Display chart -> chart and data."""
    dataset = gr.Dropdown(list(FILES), value=None, label="Data file", interactive=True, elem_classes="pick")
    load = gr.Button("Load data", interactive=False, size="sm", elem_classes="act")

    with gr.Column(visible=False) as choose:
        chart = gr.Dropdown([], value=None, label="Chart", interactive=True, elem_classes="pick")
        display = gr.Button("Display chart", variant="primary", interactive=False,
                            size="sm", elem_classes="act")

    with gr.Column(visible=False) as result:
        picture = gr.Image(show_label=False, interactive=False)
        with gr.Accordion("Show data", open=False):
            table = gr.Dataframe(interactive=False)

    # a new data file starts again from Load data
    dataset.change(
        lambda name: (gr.update(interactive=name is not None),
                      gr.update(visible=False), gr.update(visible=False)),
        dataset, [load, choose, result])

    load.click(
        lambda name: (gr.update(visible=True), gr.update(choices=charts[name], value=None)),
        dataset, [choose, chart])

    chart.change(
        lambda title: (gr.update(interactive=title is not None), gr.update(visible=False)),
        chart, [display, result])

    display.click(
        lambda name, title: (gr.update(visible=True), make_chart(name, title),
                             load_data(FILES[name])),     # full file, with missing values
        [dataset, chart], [result, picture, table],
        concurrency_id="plot")      # pyplot draws one chart at a time
