# Offline piece calibration

Run from the workspace root:

```bash
game/.venv/bin/python game/ml/ml.py
```

The image slider selects the first image from each folder in
`game/clear_board_images/`, sorted by folder name. **Refresh folders** picks up new
recordings. Dragging the image slider shows raw images as you move; piece calibration
runs once when you release it. **<** and **>** step through folders. **Set key** marks
the current image with a small red vertical line on the slider. **Delete current
key** removes its marker; **Delete all keys** clears every key. Key editing is
disabled during a bad-count scan. **<<** and **>>**
jump to the previous or next key, skipping the current key; when no key remains
in that direction, they jump to the beginning or end of the sequence. The keyboard's
**Left** and **Right** arrow keys step one image like **<** and **>**;
**B** and **N** jump like **<<** and **>>**. Keys are
saved on close and restored on the next launch, and remain attached to their
images when folders are refreshed. Zoom to **100%** to inspect
individual pixels, or use **Fit to window** to see the complete board.
**Ctrl++** (or **Ctrl+=**) and **Ctrl+-** zoom in and out by 10%, from 10% to 400%.
Window size/position, sidebar width, zoom mode/scale, and image scroll position are
saved on close and restored on the next launch. Panning is also kept while browsing
images or changing calibration settings.

**Set Key on bad counts** clears the current keys and scans every image in the
slider sequence. It adds a key if any color has a nonzero count other than four
(1, 2, 3, or 5+ pieces). The scan uses a snapshot of the current calibration for
all four colors, including mask and cancel groups; Isolate and display visibility
do not affect its counts. It uses the same board mapping and piece detection as
the preview. Unreadable images or images without a valid board mapping are
skipped; the progress summary reports their number, with details in its tooltip.
Keys appear as the background scan progresses. **Cancel scan** stops after the
current image and keeps the keys found so far. The new keys are saved on close.

The color, mask cleanup, symmetry, base-center, and display controls are copied
from piece calibration. Below each color's Mask slider, **Mask groups** selects
1–4 independent color-space and HSV/Lab range groups. **Cancel Groups** directly
below it selects 0–4 subtracting groups per color. Each group's checkbox enables
or disables it. Enabled mask groups combine with **OR**, then mask cleanup runs.
Pixels matching any enabled Cancel Group are subtracted after cleanup, before
contour detection. Each color has one **Contour filters** section below its
groups, so area and circularity limits apply to the final mask. Mask cleanup
remains shared in **All piece colors**.

Existing calibration starts as Group 1, with matching copies for additional groups.
Reducing the group count hides those groups without losing their settings;
Save/Reload preserves all groups and their checkboxes.
Existing files start with zero Cancel Groups, preserving their current masks.
Older files with contour filters inside each group use Group 1's filter values
for that color's combined mask; the next Save writes the new format.

Each mask or cancel group has a **Pick** button. Click it, then click one pixel
in the image to sample its original color. The viewer shows the original image
while picking. Both HSV and Lab limits are set to 90%–110% of each sampled
channel value, rounded outward to integers and clamped to the slider bounds.
The group's color space and checkbox stay as selected. Picking accounts for
zoom and scrolling; clicks outside the image leave picking active. **Escape**,
right-click, or clicking **Pick** again cancels.

Each group also has a checkable **Isolate** button. It previews that group alone
across all colors, ignoring the other mask and cancel groups. An isolated Cancel
Group acts as a positive mask, showing everything it matches. Isolation can also
inspect unchecked groups or disabled colors; cleanup, contour filters and display
preferences still apply. Only one group can be isolated at a time. Toggle its
button off to restore the normal preview. Hiding that group or reloading settings
also clears isolation. Isolation is temporary and does not change saved calibration.

Each group also has a **Copy from…** button below its checkbox. Its menu lists
the other current mask and cancel groups across all colors, including unchecked
groups. Choosing one copies its color space and HSV/Lab ranges. The destination's
checkbox stays unchanged. Hidden groups beyond the current group count are
excluded. Copied values are independent; use **Save** to keep them.

The copied board mapping excludes ArUco marker polygons
and provides field centers just as the original calibration tool does. Each image
starts fresh; the tracking disappearance setting has no temporal effect on these
independent still images.

Under **All piece colors → Base center**, **Base center position (%)** directly
sets the position along the symmetry line: **0%** is the midpoint, **50%** is
halfway towards the base-side endpoint, and **100%** is that endpoint. Height/width
ratio does not scale this percentage. When the base side is ambiguous, the piece
uses the midpoint and remains detected. Saved percentages use this direct scale.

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
