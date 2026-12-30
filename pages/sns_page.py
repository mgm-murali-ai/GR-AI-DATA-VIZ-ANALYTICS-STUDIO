"""Seaborn page."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from common import FILES, ORDER, SINGULAR, UNITS, label, load_data, to_image
from pages.chart_ui import chart_page

# Which columns each data file uses
COLUMNS = {
    "Countries": {"x": "InternetUsers", "y": "BirthRate", "cat": "IncomeGroup", "split": None,
                  "value": "BirthRate", "trend": "IncomeGroup",
                  "pair": ["BirthRate", "InternetUsers"]},
    "Tips":      {"x": "total_bill", "y": "tip", "cat": "day", "split": "sex",
                  "value": "tip", "trend": "size",
                  "pair": ["total_bill", "tip", "size"]},
    "Titanic":   {"x": "Age", "y": "Fare", "cat": "Pclass", "split": "Sex",
                  "value": "Survived", "trend": "Pclass",
                  "pair": ["Age", "Fare", "SibSp"]},
}

PLOTS = ["scatterplot", "lineplot", "regplot", "histplot", "kdeplot", "barplot",
         "countplot", "boxplot", "violinplot", "stripplot",
         "pairplot", "jointplot", "catplot", "facet plot", "displot"]


def make_chart(dataset, plot):
    c = COLUMNS[dataset]
    raw = load_data(FILES[dataset])
    df = raw.copy()
    # keep categories in their natural order
    cat_column = c["cat"]
    df[cat_column] = pd.Categorical(df[cat_column], ordered=True,
                                    categories=ORDER.get(cat_column) or sorted(df[cat_column].unique()))

    # use readable column names, so seaborn labels axes and legends with them
    df = df.rename(columns=label)
    x, y, cat, value, trend = (label(c[key]) for key in ("x", "y", "cat", "value", "trend"))
    split = label(c["split"]) if c["split"] else None
    pair = [label(column) for column in c["pair"]]

    units = UNITS[dataset]
    average = value if c["value"] == "Survived" else f"Average {value.lower()}"

    # chart title, and the columns the chart needs
    TITLES = {
        "scatterplot": (f"{y} vs {x}, colored by {cat.lower()}", [x, y]),
        "lineplot":    (f"{average} by {trend.lower()}", [trend, value]),
        "regplot":     (f"{y} vs {x}, with trend line", [x, y]),
        "histplot":    (f"Distribution of {x.lower()}", [x]),
        "kdeplot":     (f"Density of {x.lower()}", [x]),
        "barplot":     (f"{average} by {cat.lower()}", [cat, value]),
        "countplot":   (f"Number of {units} by {cat.lower()}", [cat]),
        "boxplot":     (f"{y} by {cat.lower()}: median and spread", [cat, y]),
        "violinplot":  (f"Shape of {y.lower()} by {cat.lower()}", [cat, y]),
        "stripplot":   (f"{y} of every {SINGULAR[dataset]}, by {cat.lower()}", [cat, y]),
        "pairplot":    (f"How the number columns relate, by {cat.lower()}", pair),
        "jointplot":   (f"{y} vs {x}, with the spread of each", [x, y]),
        "catplot":     (f"{average} by {cat.lower()}" + (f" and {split.lower()}" if split else ""),
                        [cat, value]),
        "facet plot":  (f"Distribution of {x.lower()} for each {(split or cat).lower()}", [x]),
        "displot":     (f"Distribution of {x.lower()}, with density curve", [x]),
    }
    title, needed = TITLES[plot]
    rows = len(df.dropna(subset=needed))

    # one fixed color per category, so the bars and the legend always match
    names = [str(value) for value in df[cat].cat.categories]
    colors = dict(zip(names, sns.color_palette(n_colors=len(names))))
    handles = {name: Patch(color=color) for name, color in colors.items()}
    # plain text categories with an explicit order (seaborn mixes up colors otherwise)
    text_df = df.assign(**{cat: df[cat].astype(str)})
    same_colors = dict(data=text_df, x=cat, order=names, hue=cat, hue_order=names,
                       palette=colors, dodge=False, legend=False)

    def add_median(ax, values):
        median = values.median()
        line = ax.axvline(median, color="crimson", linestyle="--")
        ax.legend([line], [f"Median: {median:.1f}"])

    def add_panel_medians(grid, column):
        """One median line and legend in each panel of a grid."""
        if column:
            for name, ax in grid.axes_dict.items():
                add_median(ax, df.loc[df[column] == name, x])
        else:
            add_median(grid.ax, df[x])

    # ---------- these five create their own figure ----------
    if plot == "displot":  # replaces the deprecated distplot
        grid = sns.displot(data=df, x=x, col=split, bins=20, kde=True)
        add_panel_medians(grid, split)
        fig = grid.figure

    elif plot == "facet plot":
        grid = sns.FacetGrid(df, col=split or cat, col_wrap=2, height=3.5)
        grid.map_dataframe(sns.histplot, x=x, bins=20)
        add_panel_medians(grid, split or cat)
        fig = grid.figure

    elif plot == "pairplot":
        grid = sns.pairplot(df[pair + [cat]], hue=cat)
        fig = grid.figure

    elif plot == "jointplot":
        grid = sns.jointplot(data=df, x=x, y=y)
        grid.ax_joint.legend(grid.ax_joint.collections[:1], [f"One {SINGULAR[dataset]}"])
        fig = grid.figure

    elif plot == "catplot":
        grid = sns.catplot(y=value, col=split, kind="bar", errorbar=None, **same_colors)
        grid.set_axis_labels(cat, average)
        grid.tick_params(axis="x", rotation=20)
        grid.add_legend(legend_data=handles, title=cat)
        fig = grid.figure

    # ---------- the rest draw on one chart area ----------
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        by_category = dict(ax=ax, **same_colors)

        if plot == "scatterplot":
            sns.scatterplot(data=df, x=x, y=y, hue=cat, ax=ax)
        elif plot == "lineplot":
            sns.lineplot(data=df, x=trend, y=value, marker="o", errorbar=None, label=average, ax=ax)
            ax.set_ylabel(average)
            if c["trend"] != c["cat"] or c["cat"] == "Pclass":     # whole-number ticks
                ax.set_xticks(sorted(df[trend].unique()))
        elif plot == "regplot":
            sns.regplot(data=df, x=x, y=y, ax=ax,
                        scatter_kws={"label": f"One {SINGULAR[dataset]}"},
                        line_kws={"label": "Trend line", "color": "crimson"})
        elif plot == "histplot":
            sns.histplot(data=df, x=x, bins=20, ax=ax)
            add_median(ax, df[x])
        elif plot == "kdeplot":
            sns.kdeplot(data=df, x=x, fill=True, ax=ax)
            add_median(ax, df[x])
        elif plot == "barplot":
            sns.barplot(y=value, errorbar=None, **by_category)
        elif plot == "countplot":
            sns.countplot(**by_category)
        elif plot == "boxplot":
            sns.boxplot(y=y, **by_category)
        elif plot == "violinplot":
            sns.violinplot(y=y, **by_category)
        elif plot == "stripplot":
            sns.stripplot(y=y, **by_category)

        if plot == "barplot":
            ax.set_ylabel(average)
        elif plot == "countplot":
            ax.set_ylabel(f"Number of {units}")

        # legend outside the chart so it never covers the data
        if plot in ("barplot", "countplot", "boxplot", "violinplot", "stripplot"):
            ax.legend(handles.values(), handles.keys(), title=cat,
                      loc="upper left", bbox_to_anchor=(1.02, 1))
        elif plot in ("scatterplot", "lineplot", "regplot"):
            if plot != "scatterplot":      # scatterplot already has a titled legend
                ax.legend()
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1))

    fig.suptitle(f"{title}\n{rows} {units}", y=1.0, va="bottom")
    return to_image(fig)


def build():
    chart_page({name: PLOTS for name in FILES}, make_chart)
