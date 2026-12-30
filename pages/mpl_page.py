"""Matplotlib page."""
import matplotlib.pyplot as plt

from common import (CHARTS, FILES, GROUP, NUMBER_COLUMNS, ORDER, UNITS, add_columns, label,
                    load_data, to_image)
from pages.chart_ui import chart_page

COLORS = plt.cm.tab10.colors

def legend(ax, *args, title=None):
    # placed outside the chart so it never covers the data
    ax.legend(*args, title=title, loc="upper left", bbox_to_anchor=(1.02, 1))

def draw(ax, df, kind, x, y, order, dataset):
    if kind == "hist":
        median = df[x].median()
        ax.hist(df[x], bins=20, label=f"Number of {UNITS[dataset]}")
        ax.axvline(median, color="crimson", linestyle="--", label=f"Median: {median:.1f}")
        ax.set(xlabel=label(x), ylabel=f"Number of {UNITS[dataset]}")
        legend(ax)

    elif kind == "pie":
        values = df[x].value_counts().reindex(order)
        wedges, *_ = ax.pie(values, colors=COLORS[:len(order)], autopct="%.1f%%",
                            startangle=90, counterclock=False,
                            wedgeprops={"edgecolor": "white"})
        legend(ax, wedges, [str(value) for value in order], title=label(x))

    elif kind == "stacked":
        counts = df.groupby([x, y]).size().unstack(fill_value=0).reindex(order)
        parts = ORDER.get(y) or sorted(df[y].unique())
        names = [str(value) for value in order]
        bottom = 0
        for color, part in zip(COLORS, parts):
            bars = ax.bar(names, counts[part], bottom=bottom, color=color, label=str(part))
            ax.bar_label(bars, labels=[str(n) if n else "" for n in counts[part]],
                         label_type="center", color="white")
            bottom = bottom + counts[part]
        ax.set(xlabel=label(x), ylabel=f"Number of {UNITS[dataset]}")
        legend(ax, title=label(y))

    elif kind == "line":
        values = df.groupby(x)[y].mean().reindex(order)
        name = label(y) if y == "Survived" else f"Average {label(y).lower()}"
        names = [str(value) for value in order]
        ax.plot(names, values, marker="o", linewidth=2, label=name)
        for position, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (position, value), textcoords="offset points",
                        xytext=(0, 8), ha="center")
        ax.set_ylim(0, values.max() * 1.15)
        ax.set(xlabel=label(x), ylabel=name)
        legend(ax)

    elif kind == "heatmap":
        columns = NUMBER_COLUMNS[dataset]
        corr = df[columns].corr()
        image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        names = [label(column) for column in columns]
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        for row in range(len(names)):
            for col in range(len(names)):
                value = corr.iloc[row, col]
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        color="white" if abs(value) > 0.6 else "black")
        ax.grid(False)
        ax.figure.colorbar(image, ax=ax, label="Correlation (-1 to 1)")

    elif kind == "scatter":
        group = GROUP[dataset]
        for color, value in zip(COLORS, ORDER.get(group) or sorted(df[group].unique())):
            part = df[df[group] == value]
            ax.scatter(part[x], part[y], color=color, alpha=0.6, label=str(value))
        ax.set(xlabel=label(x), ylabel=label(y))
        legend(ax, title=label(group))

    else:
        names = [str(value) for value in order]
        colors = COLORS[:len(order)]

        if kind == "box":
            boxes = ax.boxplot([df.loc[df[x] == value, y] for value in order],
                               patch_artist=True, medianprops={"color": "black"})
            for box, color in zip(boxes["boxes"], colors):
                box.set_facecolor(color)
            ax.set_xticks(range(1, len(order) + 1), names)
            ax.set(xlabel=label(x), ylabel=label(y))
            legend(ax, boxes["boxes"], names, title=label(x))
            return

        if kind == "count":
            values = df[x].value_counts().reindex(order)
            y_label = f"Number of {UNITS[dataset]}"
        else:  # mean
            values = df.groupby(x)[y].mean().reindex(order)
            y_label = f"Average {label(y).lower()}" if y != "Survived" else label(y)

        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt="%.2f" if kind == "mean" else "%d")
        ax.set(xlabel=label(x), ylabel=y_label)
        legend(ax, bars, names, title=label(x))


def make_chart(dataset, title):
    kind, x, y = CHARTS[dataset][title]
    df = add_columns(load_data(FILES[dataset])).dropna(subset=[c for c in (x, y) if c])
    order = None
    if kind in ("box", "count", "mean", "pie", "stacked", "line"):
        order = ORDER.get(x) or sorted(df[x].unique())
    fig, ax = plt.subplots(figsize=(9, 5))
    draw(ax, df, kind, x, y, order, dataset)
    name = title.split(": ", 1)[1]                      # drop the chart type prefix
    ax.set_title(f"{name}\n{len(df)} {UNITS[dataset]}")
    return to_image(fig)


def build():
    chart_page({name: list(CHARTS[name]) for name in FILES}, make_chart)
