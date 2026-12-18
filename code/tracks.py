"""Common per-frame tracking result + CSV I/O, shared by the Pose and Hands trackers.

Every tracker returns a TrackObs with the same fields, so motion analysis, the
recorder and the plots do not care which tracker produced the numbers."""
import csv
from dataclasses import dataclass, field
import numpy as np

FIELDS = ["t", "yL", "yR", "xL", "xR", "scale", "visL", "visR"]


@dataclass
class TrackObs:
    t: float                 # frame time (s)
    yL: float = np.nan       # screen-left hand/wrist height, frame heights, up positive
    yR: float = np.nan       # screen-right
    xL: float = np.nan       # x positions, frame widths
    xR: float = np.nan
    scale: float = np.nan    # amplitude scale: shoulder width (Pose) or palm size (Hands), frame heights
    visL: float = np.nan     # visibility / confidence 0..1 (NaN = not found)
    visR: float = np.nan
    raw: object = field(default=None, repr=False)  # tracker-specific landmarks for drawing

    @property
    def both(self) -> bool:
        return not (np.isnan(self.yL) or np.isnan(self.yR))

    def row(self, t_offset=0.0):
        return [self.t - t_offset] + [getattr(self, f) for f in FIELDS[1:]]


def write_csv(path, rows):
    """rows: lists in FIELDS order."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)


def read_csv(path):
    """Returns a structured numpy array with the FIELDS columns."""
    return np.genfromtxt(path, delimiter=",", names=True)
