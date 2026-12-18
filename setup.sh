#!/usr/bin/env bash
# Build the game and its ROS package without starting cameras or robot hardware.
set -euo pipefail

workspace_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
install_system_packages=false
check_only=false
build_jobs=2

usage() {
    cat <<'HELP'
Usage: ./setup.sh [--install-system] [--check] [--jobs N]

  --install-system  Install Ubuntu/ROS dependencies using sudo apt and rosdep.
  --check           Check versions and imports without installing or building.
  --jobs N          Parallel compiler jobs (default: 2).

Requires Ubuntu 24.04 and ROS 2 Jazzy installed from the official apt repository.
Source any external ROS overlay before running this script.
HELP
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-system) install_system_packages=true; shift ;;
        --check) check_only=true; shift ;;
        --jobs)
            if [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]]; then
                build_jobs="$2"
                shift 2
            else # Compiler parallelism must be a positive integer.
                echo '--jobs requires a positive integer.' >&2
                exit 2
            fi ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if $check_only && $install_system_packages; then
    echo '--check cannot be combined with --install-system.' >&2
    exit 2
fi

cd "$workspace_directory"
if [[ ! -f /etc/os-release ]] || ! /usr/bin/python3 -c \
    'import platform; raise SystemExit(platform.freedesktop_os_release().get("ID") != "ubuntu" or platform.freedesktop_os_release().get("VERSION_ID") != "24.04" or platform.machine() != "x86_64")'; then
    echo 'This setup supports Ubuntu 24.04 on x86_64 with ROS 2 Jazzy.' >&2
    exit 1
fi
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo 'Install ROS 2 Jazzy first: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html' >&2
    exit 1
fi
if [[ -n "${ROS_DISTRO:-}" && "${ROS_DISTRO:-}" != jazzy ]]; then
    echo 'Start a clean terminal; do not mix another ROS distribution with Jazzy.' >&2
    exit 1
fi
# ROS setup scripts may read optional shell variables.
set +u
source /opt/ros/jazzy/setup.bash
set -u
if [[ "${ROS_DISTRO:-}" != jazzy ]]; then
    echo 'Use a ROS 2 Jazzy environment.' >&2
    exit 1
fi

if $install_system_packages; then
    ros_apt_packages=()
    while IFS='=' read -r package_name package_version; do
        if [[ -n "$package_name" && "$package_name" != \#* ]]; then
            ros_apt_packages+=("ros-jazzy-${package_name//_/-}")
        fi
    done < dependencies/ros-jazzy.txt
    sudo apt-get update
    sudo apt-get install -y build-essential cmake pkg-config libopencv-dev \
        libyaml-cpp-dev python3.12-dev python3.12-venv ffmpeg \
        python3-colcon-common-extensions python3-rosdep "${ros_apt_packages[@]}"
    if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
        sudo rosdep init
    fi
    rosdep update --rosdistro jazzy
    rosdep install --from-paths src --ignore-src --rosdistro jazzy -r -y
fi

for tool in /usr/bin/python3.12 cmake c++ pkg-config colcon rosdep ffmpeg; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. Run ./setup.sh --install-system." >&2
        exit 1
    fi
done
if ! pkg-config --exists opencv4 || [[ ! -f /usr/include/python3.12/Python.h ]]; then
    echo 'OpenCV and Python development headers are required. Run ./setup.sh --install-system.' >&2
    exit 1
fi

/usr/bin/python3.12 - "$workspace_directory" <<'PY'
import math
import pathlib
import sys
import xml.etree.ElementTree
import ament_index_python.packages

workspace_directory = pathlib.Path(sys.argv[1])
for line in (workspace_directory / 'dependencies/ros-jazzy.txt').read_text().splitlines():
    if line and not line.startswith('#'):
        package_name, expected_version = line.split('=')
        try:
            package_directory = pathlib.Path(ament_index_python.packages.get_package_share_directory(package_name))
        except ament_index_python.packages.PackageNotFoundError:
            raise SystemExit(f'Missing ROS package {package_name}. Run ./setup.sh --install-system, or source its overlay.')
        installed_version = xml.etree.ElementTree.parse(package_directory / 'package.xml').findtext('version')
        if installed_version == expected_version:
            print(f'{package_name}: {installed_version}')
        else:  # Report updated Jazzy packages without freezing system security/build revisions.
            print(f'{package_name}: {installed_version} (tested baseline: {expected_version})')

description_directory = pathlib.Path(
    ament_index_python.packages.get_package_share_directory('open_manipulator_description'))
robot_definition_path = description_directory / 'urdf/open_manipulator_x/open_manipulator_x_arm.urdf.xacro'
robot_definition = xml.etree.ElementTree.parse(robot_definition_path)
joint_origin = robot_definition.find(".//joint[@name='${prefix}joint1']/origin")
if joint_origin is None:
    raise SystemExit(f'Missing joint1 origin in {robot_definition_path}. See README.md: Robot definition: 17 mm base offset.')
try:
    joint1_origin_m = tuple(float(component) for component in joint_origin.get('xyz', '').split())
except ValueError:
    raise SystemExit(f'Expected a numeric joint1 origin in {robot_definition_path}. Inspect the robot definition before changing it.')
expected_joint1_origin_m = (0.012, 0.0, 0.017)
if len(joint1_origin_m) == 3 and all(
        math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9)
        for actual, expected in zip(joint1_origin_m, expected_joint1_origin_m)):
    print('Robot definition: joint1 17 mm base offset verified.')
else:  # Stop before building with a missing or unexpected base-height correction.
    raise SystemExit(
        f'Incorrect joint1 origin {joint1_origin_m} in {robot_definition_path}. '
        'Expected (0.012, 0.0, 0.017) metres. See README.md: Robot definition: 17 mm base offset, '
        'then rerun ./setup.sh.')
PY
if ! rosdep check --from-paths src --ignore-src --rosdistro jazzy; then
    echo 'Some ROS dependencies are missing. Run ./setup.sh --install-system.' >&2
    exit 1
fi

if ! $check_only; then
    if [[ ! -x game/.venv/bin/python ]]; then
        /usr/bin/python3.12 -m venv game/.venv
    fi
    game/.venv/bin/python -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'
    PYTHONPATH= game/.venv/bin/python -m pip install -r game/requirements.txt
    /usr/bin/python3.12 - "$workspace_directory" <<'PY'
import pathlib
import sys

workspace_directory = pathlib.Path(sys.argv[1])
for build_directory, source_directory in (('build/piece_symmetry', 'game/cpp'), ('build/ludo_player', 'src/ludo_player')):
    cache_path = workspace_directory / build_directory / 'CMakeCache.txt'
    if cache_path.exists():
        cache_values = dict(line.split('=', 1) for line in cache_path.read_text().splitlines()
                            if '=' in line and not line.startswith(('#', '//')))
        cached_source = cache_values.get('CMAKE_HOME_DIRECTORY:INTERNAL')
        if cached_source and pathlib.Path(cached_source).resolve() != (workspace_directory / source_directory).resolve():
            raise SystemExit(f'{build_directory} belongs to another checkout. Move that build directory aside and rerun setup.')
        cached_python = next((value for key, value in cache_values.items() if key.startswith('Python_EXECUTABLE:')), None)
        if source_directory == 'game/cpp' and cached_python and pathlib.Path(cached_python).absolute() != workspace_directory / 'game/.venv/bin/python':
            raise SystemExit(f'{build_directory} uses a different Python environment. Move it aside and rerun setup.')
PY
    cmake -S game/cpp -B build/piece_symmetry -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$workspace_directory/game/.venv/bin/python"
    cmake --build build/piece_symmetry --parallel "$build_jobs"
    CMAKE_BUILD_PARALLEL_LEVEL="$build_jobs" colcon build --symlink-install \
        --packages-select ludo_player --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
fi

if [[ ! -x game/.venv/bin/python || ! -f install/setup.bash ]]; then
    echo 'Build the project first with ./setup.sh.' >&2
    exit 1
fi
set +u
source install/setup.bash
set -u
# Check the pip environment separately; apt-managed ROS distributions use their
# own system Python dependencies and are verified by the sourced imports below.
PYTHONPATH= game/.venv/bin/python -m pip check
PYTHONPATH="$workspace_directory/game${PYTHONPATH:+:$PYTHONPATH}" game/.venv/bin/python - "$workspace_directory" <<'PY'
import importlib
import importlib.metadata
import pathlib
import sys

workspace_directory = pathlib.Path(sys.argv[1])
for line in (workspace_directory / 'game/requirements.txt').read_text().splitlines():
    if line and not line.startswith('#'):
        package_name, expected_version = line.split('==')
        installed_version = importlib.metadata.version(package_name)
        if installed_version != expected_version:
            raise SystemExit(f'{package_name}: expected {expected_version}, found {installed_version}. Rerun ./setup.sh.')
for module_name in ('cv2', 'numpy', 'scipy', 'PyQt5.QtWidgets', 'av', 'pyqtgraph',
                    'yaml', 'serial', 'rclpy', 'ludo_player.srv', 'cpp._piece_symmetry'):
    importlib.import_module(module_name)
import cv2
import numpy
import cpp._piece_symmetry

if not hasattr(cv2.aruco, 'ArucoDetector'):
    raise SystemExit('OpenCV ArUco support is missing.')
contour_px = numpy.array([[0, 0], [10, 0], [10, 20], [0, 20]], dtype=numpy.int32)
rectangle_px = cpp._piece_symmetry.fit_symmetry_rectangle(contour_px, (5, 0), (5, 20))
if numpy.shape(rectangle_px) != (4, 2) or not numpy.isfinite(rectangle_px).all():
    raise SystemExit('Native piece geometry verification failed.')
print('Python pins, ROS interfaces, ArUco, and native NumPy geometry checks passed.')
PY

echo 'Setup checks passed. No cameras or robot controllers were started.'
echo 'Next: source install/setup.bash'
echo 'Mock robot: ros2 launch ludo_player simulation.launch.py'
echo 'Game (another sourced terminal): game/.venv/bin/python game/game.py'
