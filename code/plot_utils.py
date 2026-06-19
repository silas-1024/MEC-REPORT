"""
Shared plotting utilities for the MEC Stackelberg offloading project.

Provides consistent styling (grid, legend, font, tight layout) that matches
the IEEE-transaction look used in the report.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_line(x, ys, labels, xlabel, ylabel, title, path, marker="o"):
    """Single-axis line plot with grid and legend."""
    plt.figure(figsize=(6.4, 4.2))
    for y, label in zip(ys, labels):
        plt.plot(x, y, marker=marker, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_boxplot(data, labels, ylabel, title, path):
    """Box-and-whisker plot with mean marker."""
    plt.figure(figsize=(6.4, 4.2))
    plt.boxplot(data, labels=labels, showmeans=True)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
