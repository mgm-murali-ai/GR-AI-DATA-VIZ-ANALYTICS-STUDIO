import io
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")      # draw off screen; Gradio shows the picture

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# one clean look for every chart (matplotlib and seaborn)
plt.rcParams.update({
    "axes.spines.top": True, "axes.spines.right": True,        # full frame around the chart
    "axes.edgecolor": "#4b5563", "axes.linewidth": 1.2,
    "axes.grid": True, "axes.grid.axis": "both", "axes.axisbelow": True,
    "grid.color": "#c4c9d1", "grid.linestyle": "--", "grid.linewidth": 0.8,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 14,
    "figure.titlesize": 13, "figure.titleweight": "bold",
    "legend.frameon": False,
})

# the CSV-DATA folder is inside the folder the app is started from
DATA_DIR = Path.cwd() / "CSV-DATA"

FILES = {
    "Countries": "data.csv",
    "Tips": "tips.csv",
    "Titanic": "titanic_ dataset_final.csv",   # the file name has a space
}

# chart name: (chart type, x column, y column) - used by the Matplotlib page
CHARTS = {
    "Countries": {
        "Birth rate by income group": ("box", "IncomeGroup", "BirthRate"),
        "Internet users by income group": ("box", "IncomeGroup", "InternetUsers"),
        "Internet users vs birth rate": ("scatter", "InternetUsers", "BirthRate"),
        "Spread of birth rates": ("hist", "BirthRate", None),
        "Countries per income group": ("count", "IncomeGroup", None),
        "Share of countries by income group": ("pie", "IncomeGroup", None),
        "Birth rate level by income group": ("stacked", "IncomeGroup", "BirthRateLevel"),
        "Average birth rate by income group": ("line", "IncomeGroup", "BirthRate"),
        "Correlation of number columns": ("heatmap", None, None),
    },
    "Tips": {
        "Total bill vs tip": ("scatter", "total_bill", "tip"),
        "Total bill by day": ("box", "day", "total_bill"),
        "Spread of total bills": ("hist", "total_bill", None),
        "Visits per day": ("count", "day", None),
        "Average tip by sex": ("mean", "sex", "tip"),
        "Share of bills by day": ("pie", "day", None),
        "Bills by day and sex": ("stacked", "day", "sex"),
        "Average tip by party size": ("line", "size", "tip"),
        "Correlation of number columns": ("heatmap", None, None),
    },
    "Titanic": {
        "Survival rate by sex": ("mean", "Sex", "Survived"),
        "Survival rate by class": ("mean", "Pclass", "Survived"),
        "Passengers per class": ("count", "Pclass", None),
        "Spread of ages": ("hist", "Age", None),
        "Fare by class": ("box", "Pclass", "Fare"),
        "Age vs fare": ("scatter", "Age", "Fare"),
        "Share of passengers by class": ("pie", "Pclass", None),
        "Survival by passenger class": ("stacked", "Pclass", "Outcome"),
        "Survival rate by age group": ("line", "AgeGroup", "Survived"),
        "Correlation of number columns": ("heatmap", None, None),
    },
}

# show the chart type in front of each name, e.g. "Histogram: Spread of ages"
TYPE_NAMES = {
    "box": "Box plot",
    "scatter": "Scatter plot",
    "hist": "Histogram",
    "count": "Count bar chart",
    "mean": "Average bar chart",
    "pie": "Pie chart",
    "stacked": "Stacked bar chart",
    "line": "Line chart",
    "heatmap": "Heatmap",
}
CHARTS = {
    dataset: {f"{TYPE_NAMES[spec[0]]}: {name}": spec for name, spec in charts.items()}
    for dataset, charts in CHARTS.items()
}

# categories that have a natural order
ORDER = {
    "IncomeGroup": ["Low income", "Lower middle income", "Upper middle income", "High income"],
    "day": ["Thur", "Fri", "Sat", "Sun"],
    "BirthRateLevel": ["Below 15", "15 to 30", "Above 30"],
    "AgeGroup": ["0-12", "13-19", "20-39", "40-59", "60+"],
}

# number columns compared in each heatmap
NUMBER_COLUMNS = {
    "Countries": ["BirthRate", "InternetUsers"],
    "Tips": ["total_bill", "tip", "size"],
    "Titanic": ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"],
}

# readable names for columns, used on axes, legends and titles
LABELS = {
    "IncomeGroup": "Income group", "BirthRate": "Birth rate", "InternetUsers": "Internet users (%)",
    "total_bill": "Total bill", "tip": "Tip", "day": "Day", "sex": "Sex", "size": "Party size",
    "Age": "Age (years)", "Fare": "Ticket fare", "Pclass": "Passenger class", "Sex": "Sex",
    "Survived": "Survival rate", "SibSp": "Siblings/spouses", "Parch": "Parents/children",
    "BirthRateLevel": "Birth rate level", "AgeGroup": "Age group", "Outcome": "Outcome",
}
UNITS = {"Countries": "countries", "Tips": "bills", "Titanic": "passengers"}    # what the rows are
SINGULAR = {"Countries": "country", "Tips": "bill", "Titanic": "passenger"}
GROUP = {"Countries": "IncomeGroup", "Tips": "day", "Titanic": "Pclass"}        # colors in scatter plots

def label(column):
    return LABELS.get(column, column)

@lru_cache(maxsize=None)
def _read(filename):
    return pd.read_csv(DATA_DIR / filename)

def load_data(filename):
    return _read(filename).copy()

def add_columns(df):
    """Make the group columns some charts need. The data file is not changed."""
    df = df.copy()
    if "BirthRate" in df:
        df["BirthRateLevel"] = pd.cut(df["BirthRate"], [0, 15, 30, 100],
                                      labels=ORDER["BirthRateLevel"]).astype(object)
    if "Age" in df:
        df["AgeGroup"] = pd.cut(df["Age"], [0, 13, 20, 40, 60, 200], right=False,
                                labels=ORDER["AgeGroup"]).astype(object)
        df["Outcome"] = df["Survived"].map({0: "Did not survive", 1: "Survived"})
    return df

def to_image(fig):
    """Turn a chart into a picture, keeping legends that sit outside the axes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer)
