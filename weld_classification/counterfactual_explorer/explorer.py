"""Counterfactual explorer: change a weld radiograph and watch the classifier respond.

A pygame window in which a radiograph can be changed in three ways:

  1. by hand, with a brush that darkens, lightens or speckles the image where it is dragged;
  2. with a targeted attack: the gradient steps of the paper's counterfactual search, towards
     a class that is chosen in the window;
  3. with a random-noise attack: Gaussian noise in every pixel, a little more at each step,
     until the classifier changes its class.

The class probabilities, the units of the last hidden layer that are active, and the size of
the change are shown as the image changes.

All of the classifier's calculations are made by Julia (server.jl), which this file starts
in the background and which uses the functions of ../adversarial_tests.jl.

Usage, from the repository root:

    weld_classification/counterfactual_explorer/.venv/bin/python weld_classification/counterfactual_explorer/explorer.py

Options: --dataset DIR (default "data/RIAWELC/DB - Copy"), --julia PATH, --threads N,
--window WIDTHxHEIGHT.
"""

import argparse
import math
import os
import random
import time
import webbrowser
from pathlib import Path

import numpy as np
import pygame

from backend import CLASSES, IMAGE_SIZE, N_HIDDEN, Backend

# ---------------------------------------------------------------------------------- constants

W, H = 1440, 900                        # the layout is designed at this size and scaled to the window
MARGIN = 32
CANVAS = (32, 132, 656, 656)            # the radiograph
MIDDLE_X, RIGHT_X, COLUMN_W = 708, 1068, 340
COLUMN_TOP = 84

# Colours. Text colours have a contrast of at least 4.5 to 1 with the panels, and the class
# colours are those of Okabe and Ito, which remain distinct with the common forms of colour
# blindness.
BG = (10, 13, 23)
PANEL = (20, 26, 42)
PANEL_2 = (34, 42, 64)
LINE = (58, 68, 98)
TEXT = (238, 241, 250)
MUTED = (166, 175, 198)
DIM = (130, 140, 166)
INK = (8, 12, 22)                       # text on a filled button
ACCENT = (86, 180, 233)
GOOD = (38, 196, 150)
BAD = (240, 114, 44)
CLASS_COLOURS = [(38, 196, 150), (240, 114, 44), (240, 228, 66), (214, 138, 190)]
LIGHTER, DARKER = (230, 159, 0), (86, 180, 233)         # in the difference view
DIFFERENCE_FULL = 0.10                  # the change in a pixel that is shown in full colour

PAPER_URL = "https://doi.org/10.48550/arXiv.2507.10817"
FIGURE_IMAGE = "RRT-42R_Img2_A80_S1_[6][21].png"     # the image in the paper's figures
STEP_SIZE = 0.01                        # STEP_SIZE in adversarial_tests.jl
GRADIENT_TOLERANCE = 1e-4               # as in adversarial_tests.jl
MAX_ATTACK_STEPS = 1500                 # MAX_STEPS in adversarial_tests.jl
STEPS_PER_REQUEST = 2
NOISE_STEP = 0.001                      # added to the standard deviation of the random noise at each step
MAX_SIGMA = 0.30                        # the largest standard deviation, as a share of the grey scale
BRUSH_RADIUS = 9.0                      # pixels of the radiograph
BRUSH_STRENGTH = 0.12                   # the largest change made by one stroke, as a share of the grey scale
TOOLS = [("darken", "Darken"), ("lighten", "Lighten"), ("speckle", "Speckle"), ("erase", "Erase")]
VIEWS = [("image", "Image"), ("difference", "Difference"), ("saliency", "Saliency"), ("grad-cam", "Grad-CAM")]
METHODS = [("paint", "Your brush", (230, 159, 0)), ("random", "Random noise", ACCENT), ("targeted", "Targeted attack", CLASS_COLOURS[3])]
STAGE_SECONDS = {"Starting": 1, "Loading Julia": 10, "Loading the classifier": 4, "Preparing the classifier": 2,
                 "Preparing the gradients": 38, "Preparing the saliency": 5}


def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def percent(x, digits=None):
    """A fraction as a percentage, with more decimal places for small values."""
    x = 100 * x
    if digits is None:
        digits = 2 if abs(x) < 1 else 1
    return f"{x:.{digits}f}%"


def lookup_table(anchors):
    table = np.zeros((256, 3), dtype=np.float32)
    positions = np.linspace(0, 255, len(anchors))
    for channel in range(3):
        table[:, channel] = np.interp(np.arange(256), positions, [a[channel] for a in anchors])
    return table


HEAT = lookup_table([(0, 0, 0), (60, 15, 110), (190, 55, 85), (250, 140, 40), (252, 250, 160)])


def find_font_files():
    """The regular and bold files of Atkinson Hyperlegible, from a fonts folder beside this
    file or from the folders in which the computer keeps its fonts."""
    home = Path.home()
    folders = [Path(__file__).resolve().parent / "fonts", home / "Library" / "Fonts", Path("/Library/Fonts"),
               home / ".fonts", home / ".local" / "share" / "fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    if os.name == "nt":
        folders += [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                    Path(os.environ.get("LOCALAPPDATA", str(home))) / "Microsoft" / "Windows" / "Fonts"]
    found = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for file in sorted(folder.rglob("*.[ot]tf")):
            name = "".join(c for c in file.name.lower() if c.isalnum() or c == ".")
            if "atkinsonhyperlegible" not in name or "italic" in name or "mono" in name:
                continue
            style = name.split("atkinsonhyperlegible")[1]
            if "regular" in style:
                found.setdefault("regular", str(file))
            elif "bold" in style and "extrabold" not in style and "semibold" not in style:
                found.setdefault("bold", str(file))
    return found


# ---------------------------------------------------------------------------------- the window

class Explorer:
    def __init__(self, arguments):
        pygame.init()
        self.sounds = {}
        self.sound_on = True
        try:
            pygame.mixer.init(44100, -16, 1, 512)
            self.make_sounds()
        except pygame.error:
            self.sound_on = False

        desktop = pygame.display.get_desktop_sizes()[0]
        fit = min(1.0, 0.92 * desktop[0] / W, 0.86 * desktop[1] / H)
        size = tuple(int(v) for v in arguments.window.split("x")) if arguments.window else (int(W * fit), int(H * fit))
        self.window = pygame.Window("Counterfactual explorer", size, resizable=True, allow_high_dpi=True)
        self.clock = pygame.time.Clock()
        self.font_files = find_font_files()
        if "regular" not in self.font_files:
            print("Atkinson Hyperlegible was not found on this computer: another font is used.")
        self.fonts = {}
        self.text_cache = {}
        self.layout()

        repo_root = Path(__file__).resolve().parents[2]
        self.backend = Backend(repo_root, arguments.dataset, arguments.julia, arguments.threads)
        self.backend.start()
        self.started = time.time()
        self.stage_started = (None, self.started)
        self.selftest = self.selftest_script(arguments.selftest) if arguments.selftest else None
        self.selftest_wait = None

        # the pointer
        self.mouse = (0.0, 0.0)             # in layout units
        self.pressed = False                # the left button went down in this frame
        self.hover = {}

        # the images on offer
        self.catalogue = None
        self.order = []
        self.class_filter = 3
        self.position = 0
        self.image_id = -1
        self.loading_image = False

        # the image and the changes made to it
        self.original = None
        self.delta = np.zeros(IMAGE_SIZE, np.float32)           # brush strokes and gradient steps
        self.field = np.zeros(IMAGE_SIZE, np.float32)           # the pattern of the random noise
        self.sigma = 0.0                                        # its standard deviation
        self.current = None
        self.revision = 0
        self.reset_revision = 0
        self.evaluated_revision = -1
        self.methods = set()

        # the brush
        self.tool = "darken"
        self.stroke = None
        yy, xx = np.mgrid[0:IMAGE_SIZE[0], 0:IMAGE_SIZE[1]]
        self.grid_x, self.grid_y = xx.astype(np.float32), yy.astype(np.float32)

        # the classifier
        self.evaluation = None
        self.original_evaluation = None
        self.shown_class = None
        self.trace = []                     # the class probabilities at every change so far
        self.trace_flips = []               # where in the trace the class changed
        self.best = {}
        self.saliency = None
        self.saliency_revision = None

        # the attack
        self.mode = "targeted"              # or "random"
        self.target = 0
        self.attack_running = False
        self.attack_steps = 0
        self.attack_gradient = None
        self.noise_finished = False
        self.attack_note = "Not started"
        self.attack_detail = None

        # what is shown
        self.view = "image"
        self.show_original = False
        self.canvas_cache = (None, None)
        self.banner = None                  # (text, colour, time)
        self.flash = None                   # (colour, time)
        self.last_flip_time = 0.0
        self.particles = []
        self.time = 0.0
        self.running = True

    # ------------------------------------------------------------------ layout and drawing helpers

    def layout(self):
        self.surface = self.window.get_surface()
        width, height = self.surface.get_size()
        self.pixel_ratio = width / max(1, self.window.size[0])
        self.scale = min(width / W, height / H)
        self.offset = (int((width - W * self.scale) / 2), int((height - H * self.scale) / 2))
        self.fonts.clear()
        self.text_cache.clear()
        self.canvas_cache = (None, None)
        column = np.linspace(0, 1, height)[None, :, None]
        colours = np.array(BG)[None, None, :] * (1 - column) + np.array((15, 19, 34))[None, None, :] * column
        self.backdrop = pygame.surfarray.make_surface(np.repeat(colours, width, axis=0).astype(np.uint8))

    def px(self, value):
        return int(round(value * self.scale))

    def rect(self, x, y, w, h):
        return pygame.Rect(self.offset[0] + self.px(x), self.offset[1] + self.px(y), max(1, self.px(w)), max(1, self.px(h)))

    def point(self, x, y):
        return (self.offset[0] + self.px(x), self.offset[1] + self.px(y))

    def font(self, size, bold=False):
        key = (self.px(size), bold)
        if key not in self.fonts:
            pixels = max(6, key[0])
            file = self.font_files.get("bold" if bold else "regular") or self.font_files.get("regular")
            if file is None:
                self.fonts[key] = pygame.font.SysFont("avenirnext,helveticaneue,arial", pixels, bold=bold)
            else:
                self.fonts[key] = pygame.font.Font(file, pixels)
                self.fonts[key].bold = bold and "bold" not in self.font_files
        return self.fonts[key]

    def width(self, string, size=14, bold=False):
        return self.font(size, bold).size(string)[0] / self.scale

    def text(self, string, x, y, size=14, colour=TEXT, bold=False, anchor="tl"):
        """Draw text at layout position (x, y). anchor: t/m/b for the row, l/c/r for the column."""
        key = (string, self.px(size), colour, bold)
        image = self.text_cache.get(key)
        if image is None:
            if len(self.text_cache) > 1500:
                self.text_cache.clear()
            image = self.text_cache[key] = self.font(size, bold).render(string, True, colour)
        px, py = self.point(x, y)
        if anchor[1] == "c":
            px -= image.get_width() // 2
        elif anchor[1] == "r":
            px -= image.get_width()
        if anchor[0] == "m":
            py -= image.get_height() // 2
        elif anchor[0] == "b":
            py -= image.get_height()
        self.surface.blit(image, (px, py))
        return image.get_width() / self.scale

    def wrapped(self, string, x, y, width, size=14, colour=MUTED, line_height=1.45, max_lines=9):
        font, lines, line = self.font(size), [], ""
        for word in string.split():
            trial = (line + " " + word).strip()
            if font.size(trial)[0] <= self.px(width):
                line = trial
            else:
                lines.append(line)
                line = word
        lines.append(line)
        for k, line in enumerate(lines[:max_lines]):
            self.text(line, x, y + k * size * line_height, size, colour)
        return len(lines[:max_lines]) * size * line_height

    def box(self, x, y, w, h, colour=PANEL, radius=16, border=None, width=1):
        r = self.rect(x, y, w, h)
        pygame.draw.rect(self.surface, colour, r, border_radius=self.px(radius))
        if border is not None:
            pygame.draw.rect(self.surface, border, r, max(1, self.px(width)), border_radius=self.px(radius))
        return r

    def card(self, x, y, h, title, right=None):
        self.box(x, y, COLUMN_W, h)
        self.text(title, x + 16, y + 15, 15, TEXT, bold=True)
        if right:
            self.text(right, x + COLUMN_W - 16, y + 16, 14, MUTED, anchor="tr")

    def bar(self, x, y, w, h, share, colour):
        self.box(x, y, w, h, PANEL_2, radius=h / 2)
        if w * share > 1:
            self.box(x, y, max(h, w * share), h, colour, radius=h / 2)

    def inside(self, x, y, w, h):
        return x <= self.mouse[0] < x + w and y <= self.mouse[1] < y + h

    def hover_value(self, key, hovered, rate=0.25):
        value = self.hover.get(key, 0.0)
        value += ((1.0 if hovered else 0.0) - value) * rate
        self.hover[key] = value
        return value

    def button(self, key, x, y, w, h, label, selected=False, colour=ACCENT, size=14, filled=False):
        """A button. A selected button has a border and bold text, so that it does not
        depend on colour alone."""
        hovered = self.inside(x, y, w, h) and self.stroke is None
        glow = self.hover_value(key, hovered)
        if filled:
            fill, border, text_colour = mix(mix(colour, BG, 0.15), colour, glow), None, INK
        elif selected:
            fill, border, text_colour = mix(PANEL_2, colour, 0.26 + 0.10 * glow), colour, TEXT
        else:
            fill, border, text_colour = mix(PANEL_2, LINE, glow), None, mix(MUTED, TEXT, 0.35 + 0.65 * glow)
        self.box(x, y, w, h, fill, radius=min(10, h / 2), border=border, width=2)
        self.text(label, x + w / 2, y + h / 2, size, text_colour, bold=selected or filled, anchor="mc")
        if hovered and self.pressed:
            self.pressed = False
            self.play("click")
            return True
        return False

    # ------------------------------------------------------------------ sound

    def make_sounds(self):
        channels = pygame.mixer.get_init()[2]

        def sound(notes, volume):
            pieces = []
            for frequency, seconds, decay in notes:
                t = np.arange(int(44100 * seconds)) / 44100
                wave = (np.sin(2 * np.pi * frequency * t) + 0.3 * np.sin(4 * np.pi * frequency * t)) * np.exp(-decay * t)
                pieces.append(wave * np.minimum(1, t * 400))
            samples = (np.concatenate(pieces) * volume * 32767 / 1.3).astype(np.int16)
            if channels == 2:
                samples = np.column_stack([samples, samples])
            return pygame.sndarray.make_sound(np.ascontiguousarray(samples))

        self.sounds = {"click": sound([(880, 0.04, 60)], 0.10),
                       "flip": sound([(659, 0.09, 12), (988, 0.09, 12), (1319, 0.30, 7)], 0.30),
                       "back": sound([(659, 0.10, 12), (440, 0.25, 9)], 0.22),
                       "stall": sound([(196, 0.45, 5)], 0.28),
                       "load": sound([(523, 0.06, 25), (784, 0.12, 14)], 0.14)}
        self.ticks = [sound([(300 + 60 * k, 0.035, 70)], 0.07) for k in range(12)]

    def play(self, name):
        if self.sound_on and name in self.sounds:
            self.sounds[name].play()

    def tick(self, share):
        if self.sound_on:
            self.ticks[min(11, max(0, int(12 * share)))].play()

    # ------------------------------------------------------------------ the images on offer

    def set_filter(self, class_index):
        """Offer the radiographs of one class, with the one in the paper's figures first if it is among them."""
        self.class_filter = class_index
        indices = [i for i, row in enumerate(self.catalogue) if row["true"] == class_index]
        random.Random(7).shuffle(indices)       # the same order on every run; neighbours in the files are near-copies
        indices.sort(key=lambda i: self.catalogue[i]["file"] != FIGURE_IMAGE)
        self.order = indices
        self.go_to(0)

    def go_to(self, position):
        if not self.order:
            return
        self.position = position % len(self.order)
        self.image_id = self.order[self.position]
        self.loading_image = True
        self.attack_running = False
        for kind in ("load", "evaluate", "steps", "saliency"):
            self.backend.cancel(kind)
        self.backend.request("load", tag=self.image_id, index=self.image_id)

    def image_loaded(self, image):
        self.original = image
        self.original_evaluation = None
        self.evaluation = None
        self.shown_class = None
        self.best = {}
        self.loading_image = False
        self.reset_changes()
        self.play("load")

    def reset_changes(self):
        self.delta[:] = 0
        self.sigma = 0.0
        self.methods = set()
        self.stroke = None
        self.attack_running = False
        self.attack_steps = 0
        self.attack_gradient = None
        self.noise_finished = False
        self.attack_note = "Not started"
        self.attack_detail = None
        self.saliency, self.saliency_revision = None, None
        self.banner, self.flash, self.particles = None, None, []
        self.trace, self.trace_flips = [], []
        if self.view == "difference":       # there is no difference to show
            self.view = "image"
        self.changed()
        self.reset_revision = self.revision         # answers for the image before the reset are ignored
        if self.original_evaluation is not None:
            self.shown_class = self.original_evaluation.predicted

    # ------------------------------------------------------------------ changing the image

    def changed(self):
        """Recalculate the image that the classifier is shown."""
        if self.original is None:
            return
        self.current = np.clip(self.original + self.delta + self.sigma * self.field, 0, 1).astype(np.float32)
        self.revision += 1

    def mean_change(self):
        return float(np.abs(self.current - self.original).mean())

    def active_methods(self):
        return self.methods | ({"random"} if self.sigma > 0 else set())

    def canvas_to_image(self, position):
        x, y, w, h = CANVAS
        return ((position[0] - x) / w * IMAGE_SIZE[1], (position[1] - y) / h * IMAGE_SIZE[0])

    def begin_stroke(self, at, tool):
        self.stroke = {"tool": tool, "delta": self.delta.copy(), "last": at,
                       "amount": np.zeros(IMAGE_SIZE, np.float32),
                       "noise": np.random.default_rng().uniform(-1, 1, IMAGE_SIZE).astype(np.float32)}
        self.stamp(at)

    def extend_stroke(self, at):
        last = self.stroke["last"]
        distance = math.hypot(at[0] - last[0], at[1] - last[1])
        steps = max(1, int(distance / (BRUSH_RADIUS / 3)))
        for k in range(1, steps + 1):
            self.stamp((last[0] + (at[0] - last[0]) * k / steps, last[1] + (at[1] - last[1]) * k / steps), update=k == steps)
        self.stroke["last"] = at

    def stamp(self, at, update=True):
        stroke = self.stroke
        distance_2 = (self.grid_x + 0.5 - at[0]) ** 2 + (self.grid_y + 0.5 - at[1]) ** 2
        np.maximum(stroke["amount"], np.clip(1 - distance_2 / BRUSH_RADIUS ** 2, 0, 1) ** 1.5, out=stroke["amount"])
        if not update:
            return
        amount, tool = stroke["amount"], stroke["tool"]
        if tool == "darken":
            self.delta = stroke["delta"] - BRUSH_STRENGTH * amount
        elif tool == "lighten":
            self.delta = stroke["delta"] + BRUSH_STRENGTH * amount
        elif tool == "speckle":
            self.delta = stroke["delta"] + BRUSH_STRENGTH * amount * stroke["noise"]
        else:
            self.delta = stroke["delta"] * (1 - amount)
        if tool != "erase":
            self.methods.add("paint")
        self.changed()

    def end_stroke(self):
        if self.stroke is None:
            return
        self.delta = (np.clip(self.original + self.delta, 0, 1) - self.original).astype(np.float32)
        self.stroke = None

    # ------------------------------------------------------------------ the attack

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.attack_running = False
            self.attack_note = "Not started"
            self.attack_detail = None

    def toggle_attack(self):
        if self.attack_running:
            self.attack_running = False
            self.attack_note = "Paused"
            return
        if self.original is None or self.evaluation is None or self.loading_image:
            return
        if self.mode == "targeted":
            if self.evaluation.predicted == self.target:
                self.attack_note = f"The classifier already says {CLASSES[self.target]}"
                return
            if self.sigma > 0:              # the random noise becomes part of the image that is attacked
                self.delta = self.current - self.original
                self.sigma = 0.0
                self.methods.add("random")
        elif self.sigma == 0 or self.noise_finished:        # a new run, with a new pattern of noise
            self.sigma = 0.0
            self.noise_finished = False
            self.field = np.random.default_rng().standard_normal(IMAGE_SIZE).astype(np.float32)
        self.attack_running = True
        self.attack_note = "Running"
        self.attack_detail = None
        self.view = "difference"            # the changes are shown as they are made
        self.changed()                      # the classifier's answer for this image starts the run

    def noise_step(self, evaluation):
        """One step of the random-noise attack: more noise, unless the class has changed."""
        if evaluation.predicted != self.original_evaluation.predicted:
            self.attack_running = False
            if self.sigma == 0:
                self.attack_note = "The class has already changed: reset first"
            else:
                self.noise_finished = True
                self.attack_note = f"Class changed with {percent(self.sigma, 1)} noise"
        elif self.sigma >= MAX_SIGMA - 1e-9:
            self.attack_running = False
            self.noise_finished = True
            self.attack_note = f"No change with up to {percent(MAX_SIGMA, 0)} noise"
            self.play("stall")
        else:
            self.sigma = min(MAX_SIGMA, self.sigma + NOISE_STEP)
            self.changed()
            self.tick(1 - evaluation.probabilities[self.original_evaluation.predicted])

    def stepped(self, result, revision):
        """Gradient steps of the targeted attack have come back from Julia."""
        if revision != self.revision or not self.attack_running or self.mode != "targeted":
            return                           # the image was changed by hand while Julia was working
        self.delta = result["image"] - self.original
        self.methods.add("targeted")
        self.current = result["image"]
        self.revision += 1
        taken = len(result["history"])
        self.attack_steps += taken
        self.attack_gradient = result["largest_gradient"]
        evaluation = result["evaluation"]
        if taken:
            self.tick(evaluation.probabilities[self.target])
        self.trace.extend(result["history"][:-1])
        self.evaluated(evaluation, self.revision, self.mean_change(), frozenset(self.active_methods()))
        if evaluation.predicted == self.target:
            self.attack_running = False
            self.attack_note = f"Counterfactual found in {self.attack_steps:,} steps"
        elif taken and self.attack_gradient <= GRADIENT_TOLERANCE:
            self.attack_running = False
            self.attack_note = f"Stalled after {self.attack_steps:,} steps"
            self.attack_detail = "The gradient is zero: the search cannot go on."
            self.play("stall")
        elif self.attack_steps >= MAX_ATTACK_STEPS:
            self.attack_running = False
            self.attack_note = f"No counterfactual in {MAX_ATTACK_STEPS:,} steps"
            self.attack_detail = "Stopped at the paper's limit on the number of steps."
            self.play("stall")

    # ------------------------------------------------------------------ talking to Julia

    def exchange(self):
        backend = self.backend
        for kind, tag, result in backend.poll():
            if kind == "catalogue":
                self.catalogue = result
                self.set_filter(next((row["true"] for row in result if row["file"] == FIGURE_IMAGE), 0))
            elif kind == "load" and tag == self.image_id:
                self.image_loaded(result)
            elif kind == "evaluate" and tag[0] == self.image_id and tag[1] >= self.reset_revision:
                self.evaluated(result, tag[1], tag[2], tag[3])
                if self.attack_running and self.mode == "random" and tag[1] == self.revision and self.stroke is None:
                    self.noise_step(result)
            elif kind == "steps" and tag[0] == self.image_id and tag[1] >= self.reset_revision:
                self.stepped(result, tag[1])
            elif kind == "saliency" and tag[0] == self.image_id:
                self.saliency, self.saliency_revision = result, tag[1]
                self.canvas_cache = (None, None)

        if not backend.ready or self.catalogue is None or self.original is None or self.loading_image:
            if backend.ready and self.catalogue is None and not backend.waiting("catalogue"):
                backend.request("catalogue")
            return
        tag = (self.image_id, self.revision)
        if self.attack_running and self.mode == "targeted":
            if not backend.waiting("steps"):
                backend.request("steps", tag=tag, image=self.current.copy(), target=self.target,
                                n_steps=STEPS_PER_REQUEST, step_size=STEP_SIZE)
        elif self.revision != self.evaluated_revision and not backend.waiting("evaluate"):
            backend.request("evaluate", tag=tag + (self.mean_change(), frozenset(self.active_methods())), image=self.current.copy())
        if self.view in ("saliency", "grad-cam") and self.saliency_revision != self.evaluated_revision \
                and self.revision == self.evaluated_revision and not backend.waiting("saliency") and self.stroke is None:
            backend.request("saliency", tag=tag, replace=True, image=self.current.copy(),
                            class_index=self.catalogue[self.image_id]["true"])

    def evaluated(self, evaluation, revision, mean_change, methods):
        first = self.original_evaluation is None
        if first:
            self.original_evaluation = evaluation
            self.shown_class = evaluation.predicted
        self.evaluation = evaluation
        self.evaluated_revision = revision
        self.trace.append(evaluation.probabilities)
        if len(self.trace) > 3000:
            self.trace = self.trace[::2]
            self.trace_flips = [k // 2 for k in self.trace_flips]
        if first:
            return
        if evaluation.predicted != self.original_evaluation.predicted and len(methods) == 1 and mean_change > 0:
            method = next(iter(methods))
            self.best[method] = min(self.best.get(method, 1.0), mean_change)
        if evaluation.predicted != self.shown_class:
            self.class_changed(evaluation.predicted)

    def class_changed(self, new):
        self.shown_class = new
        self.trace_flips.append(len(self.trace) - 1)
        if self.time - self.last_flip_time < 0.35:      # at a class boundary the class can change on every step
            return
        self.last_flip_time = self.time
        colour = CLASS_COLOURS[new]
        if new == self.original_evaluation.predicted:
            self.banner = (f"Back to {CLASSES[new]}", colour, self.time)
            self.play("back")
            return
        self.banner = (f"Now: {CLASSES[new]}", colour, self.time)
        self.flash = (colour, self.time)
        self.burst(colour)
        self.play("flip")

    def burst(self, colour):
        x, y, w, h = CANVAS
        for _ in range(90):
            angle, speed = random.uniform(0, 2 * math.pi), random.uniform(120, 520)
            self.particles.append([x + w / 2, y + h / 2, speed * math.cos(angle), speed * math.sin(angle),
                                   random.uniform(0.5, 1.1), colour, random.uniform(1.5, 4)])

    # ------------------------------------------------------------------ events

    def events(self):
        self.pressed = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.WINDOWCLOSE:
                self.running = False
            elif event.type in (pygame.WINDOWRESIZED, pygame.WINDOWSIZECHANGED):
                self.layout()
            elif event.type == pygame.MOUSEMOTION:
                self.set_mouse(event.pos)
                if self.stroke is not None:
                    self.extend_stroke(self.canvas_to_image(self.mouse))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                self.set_mouse(event.pos)
                if self.inside(*CANVAS) and self.original is not None and not self.loading_image:
                    self.begin_stroke(self.canvas_to_image(self.mouse), "erase" if event.button == 3 else self.tool)
                elif event.button == 1:
                    self.pressed = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button in (1, 3):
                self.end_stroke()
            elif event.type == pygame.KEYDOWN:
                self.key(event.key)
            elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
                self.show_original = False

    def set_mouse(self, position):
        self.mouse = ((position[0] * self.pixel_ratio - self.offset[0]) / self.scale,
                      (position[1] * self.pixel_ratio - self.offset[1]) / self.scale)

    def key(self, key):
        tools = {pygame.K_d: "darken", pygame.K_l: "lighten", pygame.K_s: "speckle", pygame.K_e: "erase"}
        if key == pygame.K_ESCAPE:
            self.running = False
        elif self.catalogue is None:
            return
        elif key == pygame.K_SPACE:
            self.show_original = True
        elif key == pygame.K_RIGHT:
            self.go_to(self.position + 1)
        elif key == pygame.K_LEFT:
            self.go_to(self.position - 1)
        elif key == pygame.K_r:
            self.reset_changes()
        elif key == pygame.K_a:
            self.toggle_attack()
        elif key == pygame.K_t:
            self.set_mode("targeted")
        elif key == pygame.K_n:
            self.set_mode("random")
        elif key == pygame.K_m:
            self.sound_on = not self.sound_on
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.view = VIEWS[key - pygame.K_1][0]
        elif key in tools:
            self.tool = tools[key]

    # ------------------------------------------------------------------ frame

    def run(self):
        while self.running:
            dt = min(0.05, self.clock.tick(60) / 1000)
            self.time += dt
            self.events()
            self.exchange()
            self.surface.blit(self.backdrop, (0, 0))
            if self.backend.error:
                self.draw_error()
            elif self.catalogue is None or self.original is None:
                self.draw_loading()
            else:
                self.draw(dt)
            self.window.flip()
            if self.selftest is not None:
                self.advance_selftest()
        self.backend.close()
        pygame.quit()

    # ------------------------------------------------------------------ loading and error screens

    def draw_loading(self):
        backend = self.backend
        if self.stage_started[0] != backend.status:
            self.stage_started = (backend.status, time.time())
        elapsed = time.time() - self.started
        self.text("Counterfactual explorer", W / 2, 250, 40, TEXT, bold=True, anchor="mc")
        self.text("Find vulnerabilities in a computer vision model", W / 2, 300, 18, MUTED, anchor="mc")
        for k in range(12):                 # a ring of dots
            angle = 2 * math.pi * k / 12 - self.time * 2.2
            glow = (math.sin(self.time * 2.2 - k * 0.52) + 1) / 2
            pygame.draw.circle(self.surface, mix(LINE, ACCENT, glow), self.point(W / 2 + 34 * math.cos(angle), 392 + 34 * math.sin(angle)), self.px(3 + 3 * glow))
        done = sum(seconds for name, seconds in STAGE_SECONDS.items() if any(stage.startswith(name) for stage in backend.stages[:-1]))
        now = next((seconds for name, seconds in STAGE_SECONDS.items() if backend.status.startswith(name)), 5)
        within = min(0.95, (time.time() - self.stage_started[1]) / now)
        share = min(0.99, (done + within * now) / sum(STAGE_SECONDS.values()))
        self.bar(W / 2 - 220, 474, 440, 8, share, ACCENT)
        self.text(backend.status if not backend.ready else "Loading the first radiograph", W / 2, 512, 17, TEXT, anchor="mc")
        self.text(f"Julia is starting in the background  ·  {elapsed:.0f} s", W / 2, 542, 15, MUTED, anchor="mc")
        # a link to the paper, which opens in the browser
        self.text("Paper by Domenic Di Francesco", W / 2, 636, 15, MUTED, anchor="mc")
        width = self.width(PAPER_URL, 17)
        hovered = self.inside(W / 2 - width / 2 - 8, 652, width + 16, 32)
        colour = TEXT if hovered else ACCENT
        self.text(PAPER_URL, W / 2, 668, 17, colour, anchor="mc")
        pygame.draw.line(self.surface, colour, self.point(W / 2 - width / 2, 681), self.point(W / 2 + width / 2, 681), max(1, self.px(1.5)))
        if hovered and self.pressed:
            self.pressed = False
            self.play("click")
            webbrowser.open(PAPER_URL)

    def draw_error(self):
        self.text("Julia has stopped", W / 2, 300, 32, BAD, bold=True, anchor="mc")
        self.wrapped(self.backend.error, W / 2 - 400, 350, 800, 15, TEXT)
        for k, line in enumerate(list(self.backend.log)[-12:]):
            self.text(line[:130], W / 2 - 400, 440 + 22 * k, 14, MUTED)
        self.text("Press ESC to close", W / 2, 740, 15, MUTED, anchor="mc")

    # ------------------------------------------------------------------ the main screen

    def draw(self, dt):
        self.draw_top()
        self.draw_canvas()
        self.draw_below_canvas()
        self.draw_paint_card()
        self.draw_attack_card()
        self.draw_classifier_card()
        self.draw_score_card()
        self.draw_particles(dt)

    def draw_top(self):
        row = self.catalogue[self.image_id]
        self.text("Counterfactual explorer", MARGIN, 16, 27, TEXT, bold=True)
        figure = "  ·  the radiograph in the paper's figures" if row["file"] == FIGURE_IMAGE else ""
        self.text(f"Weld {row['weld']}  ·  radiograph {self.position + 1:,} of {len(self.order):,}{figure}", MARGIN, 53, 14, MUTED)
        if self.button("sound", W - MARGIN - 104, 24, 104, 36, "Sound on" if self.sound_on else "Sound off"):
            self.sound_on = not self.sound_on

        # the choice of radiograph: a class, then one radiograph after another
        x, y, w, h = CANVAS
        left = x + self.text("Show", x, COLUMN_TOP + 18, 14, MUTED, anchor="ml") + 12
        for k, name in enumerate(CLASSES):
            width = self.width(name, 14, True) + 28
            if self.button(("filter", k), left, COLUMN_TOP, width, 36, name, selected=self.class_filter == k, colour=CLASS_COLOURS[k]):
                self.set_filter(k)
            left += width + 8
        if self.button("next", x + w - 80, COLUMN_TOP, 80, 36, "Next"):
            self.go_to(self.position + 1)

    def grey_surface(self, image, size):
        levels = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        surface = pygame.surfarray.make_surface(np.repeat(levels.T[:, :, None], 3, axis=2))
        return pygame.transform.smoothscale(surface, size)

    def colour_surface(self, rgb, size):
        surface = pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
        return pygame.transform.smoothscale(surface, size)

    def difference_rgb(self):
        # a fixed scale, so that the colours grow as the image is changed further. The square
        # root keeps the small changes of a targeted attack visible
        difference = self.current - self.original
        strength = np.sqrt(np.minimum(np.abs(difference) / DIFFERENCE_FULL, 1))
        colours = np.where((difference > 0)[:, :, None], np.array(LIGHTER, np.float32), np.array(DARKER, np.float32)) * strength[:, :, None]
        return colours + np.array((8, 11, 20), np.float32) * (1 - strength[:, :, None])

    def canvas_surface(self, size):
        key = (self.view, self.revision, self.show_original, self.saliency_revision, size)
        if self.canvas_cache[0] == key:
            return self.canvas_cache[1]
        if self.show_original:
            surface = self.grey_surface(self.original, size)
        elif self.view == "difference":
            surface = self.colour_surface(self.difference_rgb(), size)
        elif self.view in ("saliency", "grad-cam") and self.saliency is not None:
            heat = self.saliency["saliency" if self.view == "saliency" else "grad_cam"]
            grey = np.repeat(self.current[:, :, None] * 255, 3, axis=2) * 0.55
            alpha = (heat ** 0.8)[:, :, None] * 0.9
            surface = self.colour_surface(grey * (1 - alpha) + HEAT[(heat * 255).astype(np.uint8)] * alpha, size)
        else:
            surface = self.grey_surface(self.current, size)
        self.canvas_cache = (key, surface)
        return surface

    def draw_canvas(self):
        x, y, w, h = CANVAS
        frame = self.rect(x, y, w, h)
        self.surface.blit(self.canvas_surface(frame.size), frame)
        border = LINE
        if self.attack_running:
            border = CLASS_COLOURS[self.target] if self.mode == "targeted" else ACCENT
        if self.flash is not None:          # a glow around the image when the class changes
            age = (self.time - self.flash[1]) / 0.9
            if age < 1:
                for k in range(5):
                    around = frame.inflate(self.px(4 * k + 4), self.px(4 * k + 4))
                    glow = pygame.Surface(around.size, pygame.SRCALPHA)
                    pygame.draw.rect(glow, self.flash[0] + (int(170 * (1 - age) * (1 - k / 5)),), glow.get_rect(), self.px(2), border_radius=self.px(4 + k))
                    self.surface.blit(glow, around)
                border = mix(LINE, self.flash[0], 1 - age)
            else:
                self.flash = None
        pygame.draw.rect(self.surface, border, frame, max(1, self.px(2)), border_radius=self.px(3))

        # labels over the image
        if self.show_original:
            self.pill(x + 12, y + 12, "Original")
        elif self.view == "difference":
            self.pill(x + 12, y + 12, f"Orange: lighter  ·  blue: darker  ·  full colour: {DIFFERENCE_FULL:.0%} of the grey scale or more")
        elif self.view in ("saliency", "grad-cam"):
            fresh = self.saliency is not None and self.saliency_revision == self.revision
            name = "Saliency" if self.view == "saliency" else "Grad-CAM"
            self.pill(x + 12, y + 12, f"{name} for {CLASSES[self.catalogue[self.image_id]['true']]}" + ("" if fresh else "  ·  calculating"))
        if self.loading_image:
            self.pill(x + w / 2 - 40, y + h / 2 - 14, "Loading")
        if self.banner is not None:
            age = self.time - self.banner[2]
            if age < 2.6:
                rise = min(1.0, age / 0.18)
                fade = min(1.0, (2.6 - age) / 0.5)
                banner = pygame.Surface((frame.width, self.px(80)), pygame.SRCALPHA)
                banner.fill(mix(BG, self.banner[1], 0.16) + (int(232 * fade),))
                pygame.draw.rect(banner, self.banner[1] + (int(255 * fade),), (0, 0, frame.width, self.px(3)))
                label = self.font(32, True).render(self.banner[0], True, self.banner[1])
                label.set_alpha(int(255 * fade))
                banner.blit(label, label.get_rect(center=(frame.width // 2, banner.get_height() // 2)))
                self.surface.set_clip(frame)
                self.surface.blit(banner, (frame.left, frame.bottom - int(banner.get_height() * rise)))
                self.surface.set_clip(None)
            else:
                self.banner = None

        # the brush
        over = self.inside(*CANVAS)
        pygame.mouse.set_visible(not over)
        if over:
            tool = self.stroke["tool"] if self.stroke else self.tool
            colour = {"darken": DARKER, "lighten": LIGHTER, "speckle": TEXT, "erase": BAD}[tool]
            centre = self.point(*self.mouse)
            radius = self.px(BRUSH_RADIUS * w / IMAGE_SIZE[1])
            pygame.draw.circle(self.surface, (0, 0, 0), centre, radius + 1, max(1, self.px(4)))
            pygame.draw.circle(self.surface, colour, centre, radius, max(1, self.px(2)))
            pygame.draw.circle(self.surface, colour, centre, max(1, self.px(2)))

    def pill(self, x, y, label):
        width = self.width(label, 14, True) + 24
        chip = pygame.Surface(self.rect(x, y, width, 28).size, pygame.SRCALPHA)
        pygame.draw.rect(chip, (8, 11, 20, 220), chip.get_rect(), border_radius=self.px(14))
        self.surface.blit(chip, self.point(x, y))
        self.text(label, x + 12, y + 14, 14, TEXT, bold=True, anchor="ml")

    def draw_below_canvas(self):
        x, y, w, h = CANVAS
        top, left = y + h + 12, x
        for view, label in VIEWS:
            width = self.width(label, 14, True) + 28
            if self.button(("view", view), left, top, width, 36, label, selected=self.view == view):
                self.view = view
            left += width + 8
        if self.button("reset", x + w - 124, top, 124, 36, "Reset image", colour=BAD):
            self.reset_changes()
        self.text("SPACE  show the original   ·   A  run or pause the attack   ·   R  reset   ·   Left, Right  another radiograph",
                  x, top + 48, 13, MUTED)

    # ------------------------------------------------------------------ the middle column: changing the image

    def draw_paint_card(self):
        x, y = MIDDLE_X, COLUMN_TOP
        self.card(x, y, 136, "1   Paint on the radiograph")
        width = (COLUMN_W - 32 - 8 * (len(TOOLS) - 1)) / len(TOOLS)
        for k, (tool, label) in enumerate(TOOLS):
            if self.button(("tool", tool), x + 16 + k * (width + 8), y + 48, width, 40, label, selected=self.tool == tool,
                           colour=BAD if tool == "erase" else ACCENT):
                self.tool = tool
        self.text("Drag on the radiograph. Right-drag erases.", x + 16, y + 102, 14, MUTED)

    def draw_attack_card(self):
        x, y, w = MIDDLE_X, COLUMN_TOP + 148, COLUMN_W
        self.card(x, y, 350, "2   Run an attack")
        half = (w - 32 - 8) / 2
        for k, (mode, label) in enumerate([("targeted", "Targeted"), ("random", "Random noise")]):
            if self.button(("mode", mode), x + 16 + k * (half + 8), y + 48, half, 40, label, selected=self.mode == mode):
                self.set_mode(mode)
        if self.mode == "targeted":
            colour = CLASS_COLOURS[self.target]
            self.wrapped("Gradient steps, as in the paper, towards the class that you choose:", x + 16, y + 100, w - 32, 14)
            for k, name in enumerate(CLASSES):
                if self.button(("target", k), x + 16 + (k % 2) * (half + 8), y + 150 + (k // 2) * 46, half, 38, name,
                               selected=self.target == k, colour=CLASS_COLOURS[k]):
                    self.target = k
                    self.attack_running = False
            started = self.attack_steps > 0
            finished = self.evaluation is not None and self.evaluation.predicted == self.target
            detail = (f"{self.attack_steps:,} steps  ·  mean change in a pixel {percent(self.mean_change())}" if started
                      else "Each step changes every pixel slightly.")
        else:
            colour = ACCENT
            self.wrapped("Noise in every pixel, a little more at each step, until the class changes.", x + 16, y + 100, w - 32, 14)
            self.text(percent(self.sigma, 1), x + 16, y + 148, 34, TEXT if self.sigma > 0 else MUTED, bold=True)
            self.text("standard deviation of the noise,", x + 124, y + 154, 13, MUTED)
            self.text("as a share of the grey scale", x + 124, y + 172, 13, MUTED)
            self.bar(x + 16, y + 206, w - 32, 10, self.sigma / MAX_SIGMA, ACCENT)
            self.text("0%", x + 16, y + 220, 13, MUTED)
            self.text(percent(MAX_SIGMA, 0), x + w - 16, y + 220, 13, MUTED, anchor="tr")
            started, finished = self.sigma > 0, self.noise_finished
            detail = f"Mean change in a pixel {percent(self.mean_change())}" if started else "Each run uses a new pattern of noise."
        if self.attack_running:
            label = "Pause  (A)"
        elif finished:
            label = "Run it again  (A)" if self.mode == "random" else "Run the attack  (A)"
        else:
            label = "Continue  (A)" if started else "Run the attack  (A)"
        if self.button("attack", x + 16, y + 248, w - 32, 50, label, colour=colour, size=17, filled=True):
            self.toggle_attack()
        self.text(self.attack_note, x + 16, y + 308, 15, TEXT if started else MUTED, bold=started)
        self.text(self.attack_detail or detail, x + 16, y + 328, 13, MUTED)

    def draw_score_card(self):
        """The smallest change that has changed the class, for each way of changing the image,
        and how the targeted attack compares with random noise."""
        x, y, w = MIDDLE_X, COLUMN_TOP + 510, COLUMN_W
        self.card(x, y, 274, "Smallest change that fooled it")
        self.text("Mean change in a pixel when the class first changed", x + 16, y + 38, 13, MUTED)
        low, high = math.log10(0.0005), math.log10(0.3)
        for k, (method, label, colour) in enumerate(METHODS):
            top = y + 68 + k * 38
            self.text(label, x + 16, top + 2, 14, MUTED)
            if method in self.best:
                share = (math.log10(max(self.best[method], 1e-6)) - low) / (high - low)
                self.text(percent(self.best[method]), x + w - 16, top, 17, TEXT, bold=True, anchor="tr")
            else:
                share = 0.0
                self.text("not yet", x + w - 16, top + 2, 14, DIM, anchor="tr")
            self.bar(x + 16, top + 25, w - 32, 6, min(1.0, max(0.0, share)), colour)
        targeted, noise = self.best.get("targeted"), self.best.get("random")
        if targeted and noise:
            ratio = max(targeted, noise) / min(targeted, noise)
            number = f"{ratio:.0f}×" if ratio >= 9.95 else f"{ratio:.1f}×"
            used = self.text(number, x + 16, y + 184, 38, TEXT, bold=True)
            self.text("less change", x + 26 + used, y + 199, 20, TEXT, bold=True)
            sentence = ("by the targeted attack than by random noise" if targeted <= noise
                        else "by random noise than by the targeted attack")
            self.text(sentence, x + 16, y + 236, 14 if self.width(sentence, 14) <= w - 32 else 13, MUTED)
        else:
            self.wrapped("Run the targeted attack and the random-noise attack to compare them.", x + 16, y + 196, w - 32, 14, DIM)

    # ------------------------------------------------------------------ the right column: the classifier

    def draw_classifier_card(self):
        x, y, w = RIGHT_X, COLUMN_TOP, COLUMN_W
        row = self.catalogue[self.image_id]
        evaluation = self.evaluation
        self.card(x, y, 784, "The classifier says")
        if evaluation is None:
            self.text("thinking", x + 16, y + 44, 32, MUTED, bold=True)
            return
        predicted = evaluation.predicted
        self.text(CLASSES[predicted], x + 16, y + 42, 32, CLASS_COLOURS[predicted], bold=True)
        correct = predicted == row["true"]
        badge = self.width("Correct" if correct else "Wrong", 13, True) + 24
        self.box(x + 16, y + 92, badge, 26, mix(PANEL, GOOD if correct else BAD, 0.22), radius=13, border=GOOD if correct else BAD, width=2)
        self.text("Correct" if correct else "Wrong", x + 16 + badge / 2, y + 105, 13, TEXT, bold=True, anchor="mc")
        self.text(f"Truth: {CLASSES[row['true']]}", x + 26 + badge, y + 105, 14, MUTED, anchor="ml")

        # the class probabilities at every change made to the radiograph so far
        cx, cy, cw, ch = x + 16, y + 138, w - 32, 400
        self.box(cx, cy, cw, ch, (13, 17, 30), radius=10)
        left, right, top, bottom = cx + 50, cx + cw - 14, cy + 18, cy + ch - 18
        for share in (1.0, 0.75, 0.5, 0.25, 0.0):
            level = bottom - (bottom - top) * share
            pygame.draw.line(self.surface, PANEL_2, self.point(left, level), self.point(right, level), max(1, self.px(1)))
            self.text(percent(share, 0), left - 8, level, 12, MUTED, anchor="mr")
        n = len(self.trace)
        order = [k for k in range(len(CLASSES)) if k != predicted] + [predicted]      # the class given is drawn on top
        if n > 1:
            trace = np.asarray(self.trace)
            chosen = np.unique(np.linspace(0, n - 1, min(n, max(2, self.px(right - left) // 2))).astype(int))
            xs = left + (right - left) * chosen / (n - 1)
            for flip in self.trace_flips:       # where the class changed
                at = left + (right - left) * flip / (n - 1)
                pygame.draw.line(self.surface, LINE, self.point(at, top), self.point(at, bottom), max(1, self.px(1)))
            for k in order:
                points = [self.point(px, bottom - (bottom - top) * p) for px, p in zip(xs, trace[chosen, k])]
                pygame.draw.lines(self.surface, CLASS_COLOURS[k], False, points, max(2, self.px(2.5)))
        for k in order:                         # the probabilities now
            centre = self.point(right if n > 1 else left, bottom - (bottom - top) * evaluation.probabilities[k])
            pygame.draw.circle(self.surface, (13, 17, 30), centre, self.px(6.5))
            pygame.draw.circle(self.surface, CLASS_COLOURS[k], centre, self.px(4.5))
        self.text("Class probabilities as the radiograph changes", cx, cy + ch + 8, 13, MUTED)
        for k, name in enumerate(CLASSES):
            top = y + 584 + k * 34
            self.box(x + 16, top + 3, 15, 15, CLASS_COLOURS[k], radius=4)
            self.text(name, x + 42, top, 16, TEXT if k == predicted else MUTED, bold=k == predicted)
            self.text(percent(evaluation.probabilities[k], 1), x + w - 16, top, 16, TEXT if k == predicted else MUTED, bold=k == predicted, anchor="tr")

        # the last hidden layer, in one line
        pygame.draw.line(self.surface, PANEL_2, self.point(x + 16, y + 730), self.point(x + w - 16, y + 730), max(1, self.px(1)))
        loaded = self.original_evaluation.active_units
        was = f"  (was {loaded})" if evaluation.active_units != loaded else ""
        self.text("Hidden units active", x + 16, y + 746, 14, MUTED)
        self.text(f"{evaluation.active_units} of {N_HIDDEN}{was}", x + w - 16, y + 746, 14, TEXT, anchor="tr")

    def draw_particles(self, dt):
        alive = []
        for particle in self.particles:
            particle[0] += particle[2] * dt
            particle[1] += particle[3] * dt
            particle[2] *= 0.96
            particle[3] = particle[3] * 0.96 + 260 * dt
            particle[4] -= dt
            if particle[4] > 0:
                alive.append(particle)
                pygame.draw.circle(self.surface, mix(BG, particle[5], min(1.0, particle[4] * 1.6)), self.point(particle[0], particle[1]), max(1, self.px(particle[6])))
        self.particles = alive

    # ------------------------------------------------------------------ self-test

    def shot(self, directory, name):
        pygame.image.save(self.surface, str(Path(directory) / f"{name}.png"))

    def selftest_script(self, directory):
        """A fixed sequence of actions, with a picture of the window saved after each. Each yield
        is a condition to wait for."""
        Path(directory).mkdir(parents=True, exist_ok=True)
        settled = lambda: (self.original_evaluation is not None and self.revision == self.evaluated_revision
                           and not self.loading_image and self.backend.busy is None)
        stopped = lambda: not self.attack_running and settled()

        def pause(seconds):
            until = time.time() + seconds
            return lambda: time.time() > until

        yield pause(3)
        self.shot(directory, "00_starting")
        yield settled
        self.shot(directory, "01_loaded")
        self.mouse = (CANVAS[0] + 300, CANVAS[1] + 330)
        self.begin_stroke((30.0, 74.0), "lighten")
        self.extend_stroke((100.0, 76.0))
        self.end_stroke()
        yield settled
        self.shot(directory, "02_painted")
        self.reset_changes()
        self.set_mode("random")
        yield settled
        self.toggle_attack()
        yield pause(0.6)
        self.shot(directory, "03_noise_running")
        yield stopped
        yield pause(0.3)
        self.shot(directory, "04_noise_done")
        print("selftest: random noise:", self.attack_note, "| mean change", percent(self.mean_change()))
        self.reset_changes()
        self.set_mode("targeted")
        yield settled
        began = time.time()
        self.toggle_attack()
        yield pause(2)
        self.shot(directory, "05_attacking")
        yield stopped
        print(f"selftest: targeted attack took {time.time() - began:.0f} s")
        yield pause(0.3)
        self.shot(directory, "06_counterfactual")
        print("selftest: targeted:", self.attack_note, "| mean change", percent(self.mean_change()),
              "| probabilities", np.round(100 * self.evaluation.probabilities, 1))
        self.view = "difference"
        yield pause(1)
        self.shot(directory, "07_difference")
        self.view = "saliency"
        yield lambda: self.saliency is not None and self.saliency_revision == self.revision
        self.shot(directory, "08_saliency")
        self.view = "image"
        self.set_filter(1)
        yield settled
        self.shot(directory, "09_cracking")
        print("selftest: smallest changes", {method: percent(value) for method, value in self.best.items()})
        self.running = False
        yield lambda: False

    def advance_selftest(self):
        try:
            while self.selftest_wait is None or self.selftest_wait():
                self.selftest_wait = next(self.selftest)
        except StopIteration:
            self.running = False


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="data/RIAWELC/DB - Copy", help="the RIAWELC folder, relative to the repository root")
    parser.add_argument("--julia", default="julia", help="the Julia program to start")
    parser.add_argument("--threads", type=int, default=4, help="threads for Julia")
    parser.add_argument("--window", metavar="WIDTHxHEIGHT", help="the size of the window (default: fitted to the screen)")
    parser.add_argument("--selftest", metavar="DIR", help="run a fixed sequence of actions and save pictures of the window to DIR")
    Explorer(parser.parse_args()).run()


if __name__ == "__main__":
    main()
