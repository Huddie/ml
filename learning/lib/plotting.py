from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class XYPlot:
    """A line plot of y values (or a function) against x values."""

    ys: object
    xs: object = None
    xlabel: str = "x"
    ylabel: str = None
    title: str = None

    def draw(self):
        if callable(self.ys):
            xs = list(self.xs)
            ys = [self.ys(x) for x in xs]
            label = self.ylabel or f"{self.ys.__name__}(x)"
        else:
            ys = self.ys
            xs = list(self.xs) if self.xs is not None else range(len(ys))
            label = self.ylabel or "y"

        plt.plot(xs, ys)
        plt.xlabel(self.xlabel)
        plt.ylabel(label)
        plt.title(self.title or label)
        plt.grid(True)


@dataclass
class Scatter:
    """A scatter plot of (x1, x2) points, colored by class label."""

    x1: object
    x2: object
    labels: object
    xlabel: str = "x1"
    ylabel: str = "x2"
    title: str = None

    def draw(self):
        x1 = np.asarray(self.x1)
        x2 = np.asarray(self.x2)
        labels = np.asarray(self.labels)

        for label in np.unique(labels):
            mask = labels == label
            plt.scatter(x1[mask], x2[mask], label=f"class {int(label)}")

        plt.xlabel(self.xlabel)
        plt.ylabel(self.ylabel)
        plt.title(self.title or f"{self.ylabel} vs {self.xlabel}")
        plt.legend()
        plt.grid(True)


def plot(spec):
    """Draw a plot spec (XYPlot, Scatter, ...) and show it."""
    spec.draw()
    plt.show()
