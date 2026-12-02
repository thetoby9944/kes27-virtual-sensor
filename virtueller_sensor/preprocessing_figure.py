"""Draw how one recording becomes the five-channel STFT model input.

The example is LK000 at 2,250 rpm and 275 N·m. It reads Test_LK_000.zip and the prepared cache, and normalizes
with the statistics of the LK000 → LK750 split, exactly as in training.
"""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from data import SpectrogramCache
from preprocess import (FS, LOAD_POINTS, SENSORS, STFT_FRAMES, STFT_HOP, STFT_SAMPLES, load_recording,
                        log_power_stft, read_record, recorder_pairs)
from protocol import DATA_WINDOWS, SPLITS


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_LOAD_POINT = (2250, 275)
WIDTH, TOP, BOTTOM, MARGIN = 210 * 72 / 25.4, 27, 610, 21
INK, MUTED, EDGE, GRID = "#192735", "#465766", "#a5b4c0", "#dde5eb"
CHANNEL_COLORS = ("#146285", "#a04e13", "#217657", "#76528d", "#a33f53")
STRAND, STRAND_FILL = "#87531b", "#fbf6ee"
PALETTE = plt.get_cmap("RdBu_r")
ACCELERATION = Normalize(-0.8, 0.8)
LOG_POWER = Normalize(-20, -5)
Z_SCORE = Normalize(-3, 3)


class Page:
    """A canvas 210 mm wide, in points, with y increasing downward."""

    def __init__(self):
        self.right = WIDTH - MARGIN
        self.center = WIDTH / 2
        self.fig = plt.figure(figsize=(WIDTH / 72, (BOTTOM - TOP) / 72), facecolor="white")
        self.canvas = self.fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(BOTTOM, TOP))
        self.canvas.set_axis_off()

    def text(self, x, y, value, size=7.6, *, color=INK, bold=False, align="left", rotation=0):
        self.canvas.text(x, y, value, ha=align, va="center", fontsize=size, color=color, rotation=rotation,
                         fontweight="bold" if bold else "normal")

    def line(self, x0, y0, x1, y1, color=EDGE, lw=0.65):
        self.canvas.plot((x0, x1), (y0, y1), color=color, linewidth=lw, solid_capstyle="round")

    def arrow(self, x0, y0, x1, y1, color=MUTED):
        """A straight vertical (downward) or horizontal (rightward) arrow."""
        length, half_width = 5.5, 3.05
        if x0 == x1:
            head = ((x1, y1), (x1 - half_width, y1 - length), (x1 + half_width, y1 - length))
            self.line(x0, y0, x1, y1 - length + 0.8, color, 1.55)
        else:
            head = ((x1, y1), (x1 - length, y1 - half_width), (x1 - length, y1 + half_width))
            self.line(x0, y0, x1 - length + 0.8, y1, color, 1.55)
        self.canvas.add_patch(Polygon(head, closed=True, facecolor=color, linewidth=0, zorder=4))

    def card(self, x, y, w, h, edge=EDGE, fill="#f5f8fa"):
        self.canvas.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                                             facecolor=fill, edgecolor=edge, linewidth=0.7))

    def block(self, x, y, w, h, fill, edge="none", lw=0):
        self.canvas.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw))

    def axes(self, x, y, w, h):
        height = BOTTOM - TOP
        return self.fig.add_axes((x / WIDTH, 1 - (y + h - TOP) / height, w / WIDTH, h / height))


def style(ax, xlim, ylim, xticks, yticks=()):
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    for spine in ax.spines.values():
        spine.set(color=EDGE, linewidth=0.55)
    ax.tick_params(labelsize=6.2, colors=MUTED, length=1.7, width=0.55, pad=1.25)
    ax.set_axisbelow(True)


def envelope(ax, values, rate, color):
    """Plot long signals as min/max bands so every extreme value stays visible."""
    group = max(1, int(np.ceil(len(values) / 820)))
    if group == 1:
        ax.plot(np.arange(len(values)) / rate, values, color=color, linewidth=0.55)
        return
    bands = np.pad(values, (0, -len(values) % group), mode="edge").reshape(-1, group)
    time = np.minimum(np.arange(len(bands)) * group + (group - 1) / 2, len(values) - 1) / rate
    ax.fill_between(time, bands.min(1), bands.max(1), color=color, linewidth=0)


def waveform_rows(page, x, y, w, h, signals, extent, ticks, shades=()):
    """V1-V5 on one time scale and one acceleration scale."""
    gap = 1.6
    row_height = (h - 4 * gap) / 5
    for i, color in enumerate(CHANNEL_COLORS):
        row_top = y + i * (row_height + gap)
        ax = page.axes(x, row_top, w, row_height)
        style(ax, (0, extent), (-0.9, 0.9), ticks if i == 4 else (), (-0.5, 0.5) if i == 0 else ())
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=5.0, pad=1.0, length=1.1)
        for start, stop, fill in shades:
            ax.axvspan(start, stop, color=fill, linewidth=0, zorder=0)
        ax.axhline(0, color=GRID, linewidth=0.45)
        envelope(ax, signals[:, i], FS / 1000, color)
        page.text(x - 16.1, row_top + row_height / 2, f"V{i + 1}", 6.4, color=color, bold=True, align="right")
    page.text(x - 36, y + h / 2, "Acceleration [m/s²]", 6.65, color=MUTED, align="center", rotation=90)


def draw_recording(page, recording, windows, first_sample):
    """The central 20 s, its ten 2 s windows and the 77 overlapping STFT frames of one 2 s window."""
    window = windows[0]
    page.text(MARGIN, 50, "From .rec to a 2 s window", 10, bold=True)
    gap = 28
    card_width = (page.right - MARGIN - gap) / 2
    lefts = (MARGIN, MARGIN + card_width + gap)
    for x, title, values in zip(lefts, (("Read vibration .rec files and", "select the central 20 s window"),
                                        ("Split the 20 s window", "into ten 2 s windows")),
                                (window.shape[0] * len(windows), window.shape[0])):
        page.card(x, 61, card_width, 153)
        page.text(x + card_width / 2, 71, title[0], 8.3, bold=True, align="center")
        page.text(x + card_width / 2, 81, title[1], 8.3, bold=True, align="center")
        page.text(x + card_width / 2, 94, f"{values:,} values × {len(SENSORS)} vibration channels per window", 7.0,
                  color=MUTED, align="center")

    full_x, window_x = (x + 45 for x in lefts)
    plot_width = card_width - 60
    page.text(full_x, 109, "Full recording", 8.0, bold=True)
    page.text(full_x + plot_width, 109, "Vibration channels V1–V5 · 5 kHz each", 6.15, color=MUTED, align="right")
    page.text(window_x, 109, "First 2 s window", 8.0, bold=True)
    crop_ms = first_sample * 1000 / FS
    waveform_rows(page, full_x, 118, plot_width, 64, recording, 30000, (0, 10000, 20000, 30000),
                  shades=((crop_ms, crop_ms + 20000, "#d7eaee"), (crop_ms, crop_ms + 2000, "#a4cdd6")))
    waveform_rows(page, window_x, 118, plot_width, 64, window, 2000, (0, 1000, 2000))
    page.arrow(lefts[0] + card_width + 2, 147, lefts[1] - 2, 147, CHANNEL_COLORS[0])
    for x in (full_x, window_x):
        page.text(x + plot_width / 2, 196, "Time [ms]", 7.0, align="center")
    page.block(full_x, 204, 8, 6, "#d7eaee")
    page.text(full_x + 11, 207, "Central 20 s window", 6.8, color=MUTED)
    page.block(full_x + 91, 204, 8, 6, "#a4cdd6")
    page.text(full_x + 102, 207, "First 2 s window", 6.8, color=MUTED)

    frame_ms, hop_ms = STFT_SAMPLES * 1000 / FS, STFT_HOP * 1000 / FS
    split_x = window_x + plot_width / 2
    page.arrow(split_x, 215, split_x, 223, INK)
    page.card(MARGIN, 225, page.right - MARGIN, 69, EDGE, "#fbfcfd")
    page.text(page.center, 236, f"Split the 2 s window into {STFT_FRAMES} overlapping windows "
              f"({STFT_SAMPLES} values per window)", 9.5, bold=True, align="center")
    for left, end, span, heading, ticks in ((42, 194, 2000, "Full 2 s window", (0, 500, 1000, 1500, 2000)),
                                            (219, 373, 200, "First 200 ms", (0, 50, 100, 150, 200))):
        page.text(left, 251, heading, 7.8, bold=True)
        page.text(end, 251, "Time [ms]", 6.65, color=MUTED, align="right")
        scale = (end - left) / span
        overview = span == 2000
        for t in ticks:
            page.line(left + t * scale, 259, left + t * scale, 280.5, GRID, 0.55)
            page.text(left + t * scale, 286.25, f"{t:,}", 6.05, color=MUTED, align="center")
        for i in range(STFT_FRAMES):
            start = i * hop_ms
            if start >= span:
                break
            x, w, y = left + scale * start, scale * (min(start + frame_ms, span) - start), 262.5 + (i % 2) * 8.5
            page.block(x, y, w, 8.1, ("#b9d3e0", "#8eb2c9")[i % 2], "white", 0.35)
            page.text(x + w / 2, y + 4.05, str(i + 1), 4.5 if overview else 6.8, align="center",
                      rotation=90 if overview else 0)
        page.line(left, 280.5, end, 280.5, EDGE, 0.55)
    page.text(402, 251, "Window 1 from V1", 7.8, bold=True)
    page.text(552, 251, "Time [ms]", 6.65, color=MUTED, align="right")
    chart = page.axes(413, 259, 139, 21.5)
    style(chart, (0, frame_ms), (-0.8, 0.8), (0, frame_ms / 2, frame_ms), (-0.5, 0.5))
    chart.set_xticklabels(("0", f"{frame_ms / 2:g}", f"{frame_ms:g}"))
    chart.tick_params(axis="both", labelsize=5.65)
    chart.set_ylabel("m/s²", color=MUTED, fontsize=5.2, labelpad=1.6)
    chart.plot(np.arange(STFT_SAMPLES) * 1000 / FS, window[:STFT_SAMPLES, 0], color=CHANNEL_COLORS[0], linewidth=0.72)


def example_axis(page, x, y, w, h, count, limits):
    chart = page.axes(x, y, w, h)
    chart.set(xlim=(0.5, count + 0.5), ylim=limits, xticks=(), yticks=())
    for spine in chart.spines.values():
        spine.set(color=EDGE, linewidth=0.5)
    return chart


def x_ticks(page, chart, ticks, indices_per_unit, x, y, label):
    """Label sample or bin indices with their physical coordinates."""
    chart.set_xticks(1 + np.asarray(ticks) * indices_per_unit, [f"{t:g}" for t in ticks])
    chart.tick_params(axis="x", labelsize=5.65, length=1.4, pad=0.9, colors=MUTED)
    page.text(x, y, label, 6.05, color=MUTED, align="center")


def vertical_scale(page, x, y, height, limits, scale, ticks, label, label_x, *, ticks_right=False):
    lo, hi = limits
    colors = PALETTE(scale(np.linspace(lo, hi, 256)), bytes=True)[:, None, :3]
    ax = page.axes(x, y, 4.8, height)
    ax.imshow(colors, extent=(0, 1, lo, hi), origin="lower", interpolation="nearest", aspect="auto")
    ax.set(xticks=(), yticks=ticks, ylim=limits)
    if ticks_right:
        ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelsize=5.7, length=1.3, pad=0.8, colors=MUTED)
    for spine in ax.spines.values():
        spine.set(color=EDGE, linewidth=0.45)
    page.text(label_x, y + height / 2, label, 6.0, color=MUTED, align="center", rotation=90)


def colored_trace(chart, values, colors):
    """Color the line above each strip cell with that cell's RGB value."""
    positions = np.arange(1, len(values) + 1)
    points = np.column_stack((positions, values))
    boundaries = np.empty((len(values) + 1, 2))
    boundaries[0], boundaries[-1] = (0.5, values[0]), (len(values) + 0.5, values[-1])
    boundaries[1:-1] = (points[:-1] + points[1:]) / 2
    pieces = np.stack((boundaries[:-1], points, boundaries[1:]), axis=1)
    # A thin neutral underlay keeps the lightest colors legible on white.
    chart.plot(np.r_[0.5, positions, len(values) + 0.5], np.r_[values[0], values, values[-1]],
               color="#8996a1", linewidth=1.55)
    chart.add_collection(LineCollection(pieces, colors=colors / 255, linewidths=1.03, capstyle="butt",
                                        joinstyle="round"))


def draw_frame(page, samples, log_power, strip):
    """One STFT frame of V1: Hann taper, real FFT, log power and the resulting matrix row."""
    y, plot_y, plot_h = 345, 373, 30
    page.card(MARGIN, y, page.right - MARGIN, 100, STRAND, STRAND_FILL)
    page.text(page.center, y + 10, "V1 · window 1", 7.65, bold=True, align="center")
    weighted = samples * np.hanning(STFT_SAMPLES).astype(np.float32)
    time_ticks = (0, 10, 20, 30, 40, 50)
    vertical_scale(page, 55, plot_y, plot_h, (-0.8, 0.8), ACCELERATION, (-0.8, 0, 0.8), "Acceleration [m/s²]",
                   MARGIN + 8.5)
    for left, title, values in ((65, "Original series", samples), (221, "Hann-weighted", weighted)):
        page.text(left + 55, 366, title, 6.25, align="center")
        chart = example_axis(page, left, plot_y, 110, plot_h, STFT_SAMPLES, (-0.8, 0.8))
        colored_trace(chart, values, PALETTE(ACCELERATION(values), bytes=True)[..., :3])
        x_ticks(page, chart, time_ticks, FS / 1000, left + 55, 416, "Time [ms]")
    page.text(198, 380, "× Hann", 6.4, color=STRAND, align="center")
    page.arrow(181, 388, 215, 388, STRAND)
    page.text(371, 374, "Real FFT", 6.4, color=STRAND, align="center")
    page.text(371, 381.5, "→ power → ln", 6.4, color=STRAND, align="center")
    page.arrow(337, 388, 406, 388, STRAND)

    left, width = 412, 115
    page.text(left + width / 2, 366, "Log-power spectrum", 6.25, align="center")
    chart = example_axis(page, left, plot_y, width, plot_h, len(log_power), (-28, -4))
    colored_trace(chart, log_power, strip)
    x_ticks(page, chart, (0, 0.5, 1, 1.5, 2, 2.5), 1000 * STFT_SAMPLES / FS, left + width / 2, 416,
            "Frequency [kHz]")
    vertical_scale(page, left + width + 6, plot_y, plot_h, (-28, -4), LOG_POWER, (-20, -5), "Log power [1]",
                   left + width + 37, ticks_right=True)
    row = example_axis(page, left, 422, width, 8.5, len(strip), (0, 1))
    row.imshow(strip[None], extent=(0.5, len(strip) + 0.5, 0, 1), aspect="auto", interpolation="none")
    page.text(left + width / 2, 438, "Window index 1", 6.5, bold=True, align="center")


def channel_stack(page, x, y, width, images, title):
    """V1 in front, V2-V5 behind it: frames as rows, frequency bins as columns."""
    left, height, step_x, step_y = x + 35, 39, 4.1, 5.35
    page.text(left + width / 2 + 2 * step_x, y - 8, title, 7.4, bold=True, align="center")
    for i in range(4, -1, -1):
        sheet_left, sheet_top = left + i * step_x, y + (4 - i) * step_y
        ax = page.axes(sheet_left, sheet_top, width, height)
        rows, columns = images[i].shape[:2]
        style(ax, (0.5, columns + 0.5), (rows + 0.5, 0.5), (1, columns) if i == 0 else (),
              (1, rows) if i == 0 else ())
        ax.imshow(images[i], aspect="auto", origin="upper", interpolation="none",
                  extent=(0.5, columns + 0.5, rows + 0.5, 0.5))
        ax.tick_params(axis="y", pad=12, labelsize=5.85)
        page.text(sheet_left - 4.0, sheet_top + (height / 2 if i == 0 else step_y / 2), f"V{i + 1}", 6.6,
                  color=CHANNEL_COLORS[i], bold=True, align="right")
    front_bottom = y + 4 * step_y + height
    page.text(x + 7, front_bottom - height / 2, "Window index", 6.45, color=MUTED, align="center", rotation=90)
    page.text(left + width / 2, front_bottom + 14.5, "Frequency bin index", 6.65, align="center")
    return left + width / 2, front_bottom - height / 2


def color_bar(page, x, y, scale, labels, caption):
    lo, hi = scale.vmin, scale.vmax
    ax = page.axes(x, y, 63, 4.4)
    ax.imshow(PALETTE(scale(np.linspace(lo, hi, 256)), bytes=True)[None, :, :3], aspect="auto",
              interpolation="nearest")
    ax.set_axis_off()
    for i, label in enumerate(labels):
        page.text(x + 63 * i / (len(labels) - 1), y + 9.5, label, 5.65, color=MUTED, align="center")
    page.text(x + 68, y + 2, caption, 6.25, color=MUTED)


def draw_normalization(page, before, after):
    """Every frame and channel of the 2 s window, before and after the training-set z-score."""
    stack_y, width = 486, 166
    before_x, after_x = MARGIN, page.right - 2 - 35 - width - 4 * 4.1
    before_center, arrow_y = channel_stack(page, before_x, stack_y, width, before, "Before normalization")
    after_center, _ = channel_stack(page, after_x, stack_y, width, after, "After normalization")

    page.line(before_center, 446, before_center, 452, STRAND, 1.55)
    page.text(before_center, 457, "Repeat for all windows and channels", 6.75, color=STRAND, align="center")
    page.arrow(before_center, 462, before_center, 470, STRAND)

    box_left, box_width = 264, 70
    page.arrow(before_x + 35 + width + 4 * 4.1 + 5, arrow_y, box_left - 2, arrow_y, STRAND)
    page.card(box_left, arrow_y - 14, box_width, 28, STRAND, STRAND_FILL)
    page.text(box_left + box_width / 2, arrow_y - 5, "Z-score", 7.9, bold=True, align="center")
    page.text(box_left + box_width / 2, arrow_y + 5, "normalization", 7.9, bold=True, align="center")
    page.arrow(box_left + box_width + 2, arrow_y, after_x + 1, arrow_y, STRAND)
    for offset, note in ((22, "per channel and frequency bin,"), (29.5, "fitted on the training windows")):
        page.text(box_left + box_width / 2, arrow_y + offset, note, 5.8, color=MUTED, align="center")

    color_bar(page, before_center - 50, 571, LOG_POWER, ("−20", "−12.5", "−5"), "Log power [1]")
    color_bar(page, after_center - 60, 571, Z_SCORE, ("−3", "0", "+3"), "Standardized value z")
    channels, frames, bins = after.shape[:3]
    page.text(after_center, 597, f"Model input: {channels} × {frames} × {bins}", 8.2, color=STRAND, bold=True,
              align="center")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT, help="folder containing Test_LK_000.zip and prepared/")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"), default=["pdf"])
    args = parser.parse_args()

    point = next(index for index, label in LOAD_POINTS.items() if label == EXAMPLE_LOAD_POINT)
    with ZipFile(args.data / "Test_LK_000.zip") as archive:
        control, vibration = recorder_pairs(archive)[point]
        windows, metadata = load_recording(archive, control, vibration)
        recording = read_record(archive, vibration, SENSORS).loc[:, list(SENSORS)].to_numpy()
    cache = SpectrogramCache(args.data / "prepared")
    index = cache.locations.index(("000", list(LOAD_POINTS).index(point)))
    spectrogram = cache.read(index, [0])[0]
    if not np.array_equal(log_power_stft(windows[:1])[0].astype(np.float16).astype(np.float32), spectrogram):
        raise ValueError("The prepared cache does not match the recorder archive.")
    split = next(split for split in SPLITS if split.fold == "000-to-750")
    mean, std = cache.statistics(split.recordings(cache)[0], DATA_WINDOWS["spectrogram"]["train"])
    before = PALETTE(LOG_POWER(spectrogram), bytes=True)[..., :3]
    after = PALETTE(Z_SCORE((spectrogram - mean) / std), bytes=True)[..., :3]

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
    page = Page()
    draw_recording(page, recording, windows, metadata["first_sample_used"])
    page.arrow(page.center, 295, page.center, 308, INK)
    page.text(page.center, 317, "Log-power spectrogram", 9.1, color=STRAND, bold=True, align="center")
    page.arrow(page.center, 324, page.center, 344, STRAND)
    draw_frame(page, windows[0][:STFT_SAMPLES, 0], spectrogram[0, 0], before[0, 0])
    draw_normalization(page, before, after)

    args.output.mkdir(parents=True, exist_ok=True)
    for extension in args.formats:
        path = args.output / f"KES27_Preprocessing.{extension}"
        page.fig.savefig(path, dpi=600, metadata=None if extension == "png" else
                         {"Title": "KES 27 preprocessing: recording to five-channel STFT input"})
        print(path)


if __name__ == "__main__":
    main()
