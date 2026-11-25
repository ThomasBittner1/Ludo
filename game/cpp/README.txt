Native piece symmetry
=====================

The camera game uses a C++ extension for the symmetry-axis search, pawn profile
score and aligned rectangle calculation. Color thresholds, mask cleanup, base
measurement, preview drawing and calibration controls remain in Python/OpenCV.
The extension is independent of ROS and uses the same calibration settings.

Build once from the workspace root (also after changing piece_symmetry.cpp):

  sudo apt install build-essential cmake python3-dev libopencv-dev
  game/.venv/bin/python -m pip install 'pybind11>=2.12'
  cmake -S game/cpp -B build/piece_symmetry -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/game/.venv/bin/python"
  cmake --build build/piece_symmetry --parallel 2

The compiled _piece_symmetry module is written beside this file and imported
automatically by setup/calibrate_pieces.py. Start game.py as usual afterward.
Generated binaries are ignored by Git. Rebuild on each computer: an x86 binary
cannot be used on a Raspberry Pi, and Python versions must match.

To choose the interpreter explicitly, add this option to the configure command:

  -DPython_EXECUTABLE=/absolute/path/to/your/venv/bin/python

Use pybind11 2.12 or later for compatibility with both NumPy 1 and NumPy 2.
The Python OpenCV package and native extension may use different OpenCV builds;
they exchange plain NumPy contours, never OpenCV C++ objects.
An automatic sampling probe preserves the Python build's affine-warp rounding,
including OpenCV 5's floating-point nearest-neighbor behavior.

The code accepts OpenCV contours as NumPy arrays and releases Python's GIL while
searching. Missing builds produce an import error with build instructions; there
is no silent switch back to the slower Python implementation.
