# Offline piece calibration

Run from the workspace root:

```bash
game/.venv/bin/python game/ml/ml.py
```

The image slider selects the first image from each folder in
`game/clear_board_images/`, sorted by folder name. **Refresh folders** picks up new
recordings. Dragging the image slider shows raw images as you move; piece calibration
runs once when you release it. **Previous/Next** step through folders. Zoom to **100%** to inspect
individual pixels, or use **Fit to window** to see the complete board.
**Ctrl++** (or **Ctrl+=**) and **Ctrl+-** zoom in and out by 10%, from 10% to 400%.
Window size/position, sidebar width, zoom mode/scale, and image scroll position are
saved on close and restored on the next launch. Panning is also kept while browsing
images or changing calibration settings.

The color, mask cleanup, symmetry, base-center, and display controls are copied
from piece calibration. Below each color's Mask slider, **Mask groups** selects
1–4 independent color-space, HSV/Lab range, and contour-filter groups. Each
group's checkbox enables or disables it. Enabled groups combine with **OR**;
overlapping detections of the same piece are counted once. Mask cleanup remains
shared in **All piece colors**.

Existing calibration starts as Group 1, with matching copies for additional groups.
Reducing the group count hides those groups without losing their settings;
Save/Reload preserves all groups and their checkboxes.

Each group has a **Copy from…** button below its checkbox. Its menu lists the
other current groups across all colors, including unchecked groups. Choosing one
copies its color space, HSV/Lab ranges and contour filters. The destination's
checkbox stays unchanged. Hidden groups beyond the current group count are
excluded. Copied values are independent; use **Save** to keep them.

The copied board mapping excludes ArUco marker polygons
and provides field centers just as the original calibration tool does. Each image
starts fresh; the tracking disappearance setting has no temporal effect on these
independent still images.

**Save (S)** and **Reload (R)** use only `game/ml/pieces_colors.json`. Display
preferences are saved on close to `game/ml/_game_preview.json`. Both files were
copied from the current calibration settings. `board.yaml` is a local snapshot
of board geometry. Experiments here do not change game calibration settings.

An optional argument selects another image root:

```bash
game/.venv/bin/python game/ml/ml.py /path/to/clear_board_images
```

Python calibration modules and settings are separate copies in this directory.
The native symmetry helper is shared with the game through `game/cpp`; ML has no
duplicate C++ sources or build target. The app uses the existing Python environment
and never connects to cameras or ROS. If the shared helper is not built yet:

```bash
cmake -S game/cpp -B build/piece_symmetry -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/game/.venv/bin/python"
cmake --build build/piece_symmetry --parallel 2
```
