# Real-Time Colour Detection System

This project detects the color of an object shown to a webcam in real time using Python and OpenCV.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python color_detector.py
```

If `python` is not recognized, install Python 3.10+ from python.org and enable **Add Python to PATH** during installation. On many Windows systems, this also works:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python color_detector.py
```

If the wrong camera opens, try:

```powershell
python color_detector.py --camera 1
```

## What It Detects

The detector labels these color groups: black, white, gray, brown, red, orange, yellow, green, cyan, blue, purple, and pink.

The default mode is **focus mode**. Hold the object inside the center square and the app shows one clean result panel with the detected color and RGB value.

There is also an optional **all-scan mode** for demonstrations. It scans the whole camera frame, but only shows a limited number of large color regions so the screen does not become messy.

## Controls

- `q` or `Esc`: quit
- `s`: save a screenshot to `outputs`
- `+`: increase minimum object size to reduce noise
- `-`: decrease minimum object size to detect smaller objects
- `m`: toggle mirrored camera view
- `a`: switch between focus mode and all-scan mode

## Accuracy Tips

- Use bright, even lighting.
- Put the object inside the center square.
- Keep the object closer to the camera than the background.
- Use a plain background with a different color when possible.
- Press `a` only when you want to scan the whole frame.
- Detecting black, white, and gray objects needs a contrasting background because those colors are close to common walls, tables, and paper.

Start directly in all-scan mode:

```powershell
python color_detector.py --mode all
```
