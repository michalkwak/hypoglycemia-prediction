"""Writing tables and figures from the scripts."""
import matplotlib.pyplot as plt
import pandas as pd


def save_table(table, path, title=None, index=True):
    """Write a table to CSV and print it."""
    table.to_csv(path, index=index)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None):
        print(f"\n{title or path.stem}\n{table.to_string()}", flush=True)


def save_figure(fig, path):
    if fig is not None:
        fig.savefig(path, dpi=200)
        plt.close(fig)
