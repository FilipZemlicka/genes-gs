"""Show upper-body joint feedback in a live window during evaluation."""
from __future__ import annotations

import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


class JointPositionTable:
    """Draw actual positions and target markers on each joint's own range."""

    _WIDTH = 384
    _BAR_LEFT = 166
    _BAR_RIGHT = 365
    _ROW_HEIGHT = 20
    _BACKGROUND = (21, 28, 38)
    _TEXT = (223, 231, 240)
    _ACTUAL = (51, 196, 128)
    _TARGET = (255, 91, 91)

    def __init__(self, names: tuple[str, ...], lower: np.ndarray, upper: np.ndarray):
        self._lower = lower
        self._span = upper - lower
        self._row_tops = range(64, 64 + self._ROW_HEIGHT * len(names), self._ROW_HEIGHT)
        height = self._row_tops.stop + 12
        self._template = Image.new("RGB", (self._WIDTH, height), self._BACKGROUND)
        draw = ImageDraw.Draw(self._template)
        try:
            title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
            label_font = ImageFont.truetype("DejaVuSans.ttf", 13)
        except OSError:
            title_font = label_font = ImageFont.load_default()

        draw.text((16, 11), "Upper-body joints", fill=self._TEXT, font=title_font)
        draw.rectangle((16, 43, 29, 49), fill=self._ACTUAL)
        draw.text((36, 38), "Actual position", fill=self._TEXT, font=label_font)
        draw.line((169, 40, 169, 52), fill=self._TARGET, width=3)
        draw.text((179, 38), "Target position", fill=self._TEXT, font=label_font)
        for index, (name, y) in enumerate(zip(names, self._row_tops)):
            if index % 2 == 0:
                draw.rectangle((8, y, self._WIDTH - 9, y + self._ROW_HEIGHT - 1), fill=(27, 35, 46))
            label = name.removesuffix("_joint").replace("left_", "L ", 1).replace("right_", "R ", 1)
            draw.text((16, y + 2), label.replace("_", " "), fill=self._TEXT, font=label_font)
            draw.rectangle((self._BAR_LEFT, y + 6, self._BAR_RIGHT, y + 13), fill=(54, 67, 83))

    def render(self, actual: np.ndarray, target: np.ndarray) -> Image.Image:
        span_px = self._BAR_RIGHT - self._BAR_LEFT
        fractions = np.clip((np.stack((actual, target)) - self._lower) / self._span, 0, 1)
        actual_x, target_x = self._BAR_LEFT + span_px * fractions
        panel = self._template.copy()
        draw = ImageDraw.Draw(panel)
        for y, current, goal in zip(self._row_tops, actual_x, target_x):
            if current > self._BAR_LEFT:
                draw.rectangle((self._BAR_LEFT, y + 6, round(float(current)), y + 13), fill=self._ACTUAL)
            if np.isfinite(goal):
                marker = round(float(goal))
                draw.line((marker, y + 3, marker, y + 16), fill=self._TARGET, width=3)

        return panel


class JointPositionWindow:
    """Pump the Tk window on the evaluation thread without blocking the rollout."""

    def __init__(self, names: tuple[str, ...], feedback_names: tuple[str, ...],
                 lower: torch.Tensor, upper: torch.Tensor):
        self._indices = torch.tensor([feedback_names.index(name) for name in names], device=lower.device)
        self._table = JointPositionTable(names, lower.cpu().numpy(), upper.cpu().numpy())
        self._root = None
        self._photo = None

    def __enter__(self):
        try:
            from tkinter import Label, TclError, Tk
            from PIL import ImageTk
        except ImportError:
            warnings.warn("video.table requires Tkinter. Continuing the video without the joint window.",
                          RuntimeWarning, stacklevel=2)
            return self

        try:
            root = Tk()
        except TclError as exc:
            warnings.warn(f"Cannot open the video.table window: {exc}. Continuing the video.",
                          RuntimeWarning, stacklevel=2)
            return self

        self._root = root
        try:
            root.title("Chairman | Upper-body joints")
            root.resizable(False, False)
            root.protocol("WM_DELETE_WINDOW", self.close)
            self._photo = ImageTk.PhotoImage(self._table._template, master=root)
            Label(root, image=self._photo, borderwidth=0, highlightthickness=0).pack()
        except BaseException:
            self.close()
            raise
        return self

    def update(self, actual: torch.Tensor, target: torch.Tensor) -> None:
        if self._root is None:
            return
        angles = torch.stack((actual.index_select(0, self._indices),
                              target.index_select(0, self._indices))).cpu().numpy()
        self._photo.paste(self._table.render(*angles))
        self._root.update()

    def close(self) -> None:
        if self._root is not None:
            root, self._root = self._root, None
            self._photo = None
            root.destroy()

    def __exit__(self, *_):
        self.close()
