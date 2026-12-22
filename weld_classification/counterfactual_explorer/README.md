# Counterfactual explorer

A window for changing a weld radiograph and watching the classifier respond. It is a
companion to the counterfactual analysis in the paper (`../adversarial_tests.jl`), and uses
the same classifier, the same gradient and the same step.

## Running it

From the repository root, once (creates a Python environment in this folder):

```bash
uv venv weld_classification/counterfactual_explorer/.venv
```

```bash
uv pip install --python weld_classification/counterfactual_explorer/.venv/bin/python -r weld_classification/counterfactual_explorer/requirements.txt
```

Then, each time:

```bash
weld_classification/counterfactual_explorer/.venv/bin/python weld_classification/counterfactual_explorer/explorer.py
```

The window starts Julia in the background, which takes about a minute (most of it is
Enzyme compiling the gradient). While it starts, the window shows a link to the paper
(https://doi.org/10.48550/arXiv.2507.10817), which opens in the browser when clicked. It needs what `adversarial_tests.jl` needs: the Julia
packages of `../Project.toml`, the saved classifier in `../classifier/grouped_fold1/`, and
the RIAWELC dataset in `data/RIAWELC/DB - Copy` (or the folder given with `--dataset`).

## What it does

The images offered are the 4,943 test images of the run `grouped_fold1`, which the
classifier was not trained on. A class is chosen with the buttons above the radiograph, and
Next (or the Left and Right keys) moves through the radiographs of that class, in an order
that is the same on every run. The first image shown is the one in the paper's figures, which
is also the first radiograph of its class (lack of penetration).
An image can be changed in three ways:

| Way | What it does |
|---|---|
| Paint | A brush darkens, lightens or speckles the image where it is dragged. One stroke changes a pixel by up to 12% of the grey scale |
| Targeted attack | The gradient steps of the paper's counterfactual search, towards the class that is chosen |
| Random-noise attack | Gaussian noise is added to every pixel. Its standard deviation grows by 0.1% of the grey scale at each step, until the class changes or it reaches 30% |

While an attack runs, the radiograph is replaced by the difference view, which shows the
changes as they are made (orange where the image has been made lighter, blue where darker).
The colours are on a fixed scale, so they become brighter as an image is changed further and
can be compared between images and attacks: a pixel is shown in full colour when it has
changed by 10% of the grey scale or more, and the brightness follows the square root of the
change, so that the small changes of a targeted attack can still be seen.
The Image button, or the 1 key, shows the changed radiograph again.

The panels beside the radiograph show what the classifier gives for the changed image:

- the class, whether it is correct, and the class probabilities, both now and at every change
  made since the image was loaded or reset;
- how many of the 512 units of the last hidden layer are active;
- the smallest mean change in a pixel that has changed the class, for each of the three ways,
  and how many times less change the targeted attack needed than random noise. The class
  that the image is changed to need not be the target class, so for the targeted attack this
  can be smaller than the change at the end of the search.

## Controls

| Control | Action |
|---|---|
| Drag on the radiograph | Use the selected brush |
| Right-drag | Erase changes under the brush |
| Hold SPACE | Show the original image |
| 1, 2, 3, 4 | Image, difference, saliency, Grad-CAM |
| D, L, S, E | Darken, lighten, speckle, erase |
| T, N | Targeted attack, random-noise attack |
| A | Run or pause the attack |
| R | Reset the image |
| Left, Right | Previous, next image |
| M | Sound on or off |
| ESC | Close |

## Accessibility

The text is set in Atkinson Hyperlegible. The font is looked for in a `fonts` folder beside
`explorer.py` and then in the folders where the computer keeps its fonts; if it is not found,
another font is used and a message is printed. Text has a contrast of at least 4.5 to 1 with
its background. The class colours are those of Okabe and Ito, and a selected button is also
marked by a border and bold text, so that nothing depends on colour alone.

## Differences from the paper's search

- The image is kept within the grey scale (0 to 1) after every step. For the image in the
  paper's figures the search still takes 744 steps, and the class probabilities at the end are
  within 0.1 percentage points of those in the paper.
- The image is passed between the window and Julia every two steps as 32-bit grey levels.

## Files

| File | Purpose |
|---|---|
| `explorer.py` | The window |
| `backend.py` | Starts Julia and passes requests to it from a background thread |
| `server.jl` | The Julia side: loads the classifier and answers the requests |
| `requirements.txt` | The Python packages |

`explorer.py --selftest DIR` runs a fixed sequence of actions and saves pictures of the
window to `DIR`.
