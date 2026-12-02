"""Keep benchmark data in the kernel or in an explicit results directory."""

import csv
from pathlib import Path

import numpy as np

from .tester import save_run_archive


class RunResults:
    def __init__(self, directory=None):
        self.directory = None if directory is None else Path(directory)
        self.runs = {}

    def __contains__(self, key):
        if self.directory is None:
            return key in self.runs
        return (self.directory / key).is_file()

    def get(self, key, fields=None):
        if self.directory is None:
            data = self.runs.get(key)
            if data is None or fields is None:
                return data
            return {field: data[field] for field in fields if field in data}
        try:
            with np.load(self.directory / key, allow_pickle=False) as archive:
                if fields is None:
                    return dict(archive)
                return {field: archive[field] for field in fields if field in archive}
        except FileNotFoundError:
            return None

    def save(self, key, data):
        if self.directory is None:
            self.runs[key] = data
        else:
            path = self.directory / key
            path.parent.mkdir(parents=True, exist_ok=True)
            save_run_archive(path, **data)

    def write_table(self, filename, rows):
        if self.directory is not None and rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / filename).open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)


def as_results(out):
    """Accept the results directory used by existing callers or a notebook's RunResults."""
    return out if isinstance(out, RunResults) else RunResults(out)


def mean_and_sd(values):
    """Summarize available values, including groups with missing reference runs."""
    values = np.asarray(values, dtype=float)
    available = values[~np.isnan(values)]
    return (
        (np.mean(available), np.std(available)) if available.size else (np.nan, np.nan)
    )
