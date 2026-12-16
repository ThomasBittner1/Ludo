"""Discover DJI USB capture devices and query their advertised V4L2 modes.

Only USB devices identified as DJI are opened. All ioctls below query metadata;
this module never starts capture or changes camera/gimbal controls.
"""

import ctypes
import errno
import fcntl
import os
import pathlib


DJI_VENDOR_ID = "2ca3"
USB_DEVICES_PATH = pathlib.Path("/sys/bus/usb/devices")
VIDEO_DEVICES_PATH = pathlib.Path("/sys/class/video4linux")

_VIDEO_CAPTURE = 1
_VIDEO_CAPTURE_MULTIPLANE = 9
_CAP_VIDEO_CAPTURE = 0x00000001
_CAP_VIDEO_CAPTURE_MULTIPLANE = 0x00001000
_CAP_DEVICE_CAPABILITIES = 0x80000000
_CONTROL_DISABLED = 0x0001
_CONTROL_READ_ONLY = 0x0004
_CONTROL_INACTIVE = 0x0010
_NEXT_CONTROL = 0x80000000
_CAMERA_CONTROL_BASE = 0x009A0900
_PAN_CONTROL_IDS = {_CAMERA_CONTROL_BASE + offset for offset in (4, 6, 8, 32)}
_TILT_CONTROL_IDS = {_CAMERA_CONTROL_BASE + offset for offset in (5, 7, 9, 33)}
_ENUMERATION_FINISHED_ERRORS = {errno.EINVAL, errno.ENOTTY, errno.ENODATA}


class _Capability(ctypes.Structure):
    _fields_ = [
        ("driver", ctypes.c_char * 16), ("card", ctypes.c_char * 32), ("bus_info", ctypes.c_char * 32),
        ("version", ctypes.c_uint32), ("capabilities", ctypes.c_uint32),
        ("device_capabilities", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 3),
    ]


class _FormatDescription(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32), ("capture_type", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("description", ctypes.c_char * 32), ("pixel_format", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class _DiscreteFrameSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_uint32), ("height", ctypes.c_uint32)]


class _StepwiseFrameSize(ctypes.Structure):
    _fields_ = [
        ("minimum_width", ctypes.c_uint32), ("maximum_width", ctypes.c_uint32), ("width_step", ctypes.c_uint32),
        ("minimum_height", ctypes.c_uint32), ("maximum_height", ctypes.c_uint32), ("height_step", ctypes.c_uint32),
    ]


class _FrameSizeUnion(ctypes.Union):
    _fields_ = [("discrete", _DiscreteFrameSize), ("stepwise", _StepwiseFrameSize)]


class _FrameSize(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32), ("pixel_format", ctypes.c_uint32), ("size_type", ctypes.c_uint32),
        ("size", _FrameSizeUnion), ("reserved", ctypes.c_uint32 * 2),
    ]


class _FrameIntervalFraction(ctypes.Structure):
    _fields_ = [("numerator", ctypes.c_uint32), ("denominator", ctypes.c_uint32)]


class _StepwiseFrameInterval(ctypes.Structure):
    _fields_ = [
        ("minimum", _FrameIntervalFraction), ("maximum", _FrameIntervalFraction),
        ("step", _FrameIntervalFraction),
    ]


class _FrameIntervalUnion(ctypes.Union):
    _fields_ = [("discrete", _FrameIntervalFraction), ("stepwise", _StepwiseFrameInterval)]


class _FrameInterval(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32), ("pixel_format", ctypes.c_uint32),
        ("width", ctypes.c_uint32), ("height", ctypes.c_uint32), ("interval_type", ctypes.c_uint32),
        ("interval", _FrameIntervalUnion), ("reserved", ctypes.c_uint32 * 2),
    ]


class _QueryControl(ctypes.Structure):
    _fields_ = [
        ("control_id", ctypes.c_uint32), ("control_type", ctypes.c_uint32), ("name", ctypes.c_char * 32),
        ("minimum", ctypes.c_int32), ("maximum", ctypes.c_int32), ("step", ctypes.c_int32),
        ("default_value", ctypes.c_int32), ("flags", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 2),
    ]


def _ioctl_request(direction, request_number, structure_type):
    """Use the native Linux asm-generic ioctl encoding and native structure layout."""
    return (direction << 30) | (ctypes.sizeof(structure_type) << 16) | (ord("V") << 8) | request_number


_QUERY_CAPABILITIES = _ioctl_request(2, 0, _Capability)
_ENUMERATE_FORMATS = _ioctl_request(3, 2, _FormatDescription)
_QUERY_CONTROL = _ioctl_request(3, 36, _QueryControl)
_ENUMERATE_FRAME_SIZES = _ioctl_request(3, 74, _FrameSize)
_ENUMERATE_FRAME_INTERVALS = _ioctl_request(3, 75, _FrameInterval)


def _query_ioctl(device_descriptor, request, query):
    query_buffer = bytearray(ctypes.string_at(ctypes.addressof(query), ctypes.sizeof(query)))
    fcntl.ioctl(device_descriptor, request, query_buffer, True)
    return type(query).from_buffer_copy(query_buffer)


def _enumeration_query(device_descriptor, request, query):
    result = None
    try:
        result = _query_ioctl(device_descriptor, request, query)
    except OSError as error:
        if error.errno not in _ENUMERATION_FINISHED_ERRORS:
            raise
    return result


def _sysfs_text(path):
    try:
        result = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        result = ""
    return result


def _usb_record(usb_path):
    interfaces = []
    for interface_path in sorted(usb_path.glob(usb_path.name + ":*")):
        driver_path = interface_path / "driver"
        interfaces.append({
            "interface_path": str(interface_path),
            "interface_class": _sysfs_text(interface_path / "bInterfaceClass").lower(),
            "interface_subclass": _sysfs_text(interface_path / "bInterfaceSubClass").lower(),
            "interface_protocol": _sysfs_text(interface_path / "bInterfaceProtocol").lower(),
            "driver_name": driver_path.resolve().name if driver_path.exists() else "",
        })
    return {
        "usb_path": str(usb_path),
        "vendor_id": _sysfs_text(usb_path / "idVendor").lower(),
        "product_id": _sysfs_text(usb_path / "idProduct").lower(),
        "manufacturer": _sysfs_text(usb_path / "manufacturer"),
        "product": _sysfs_text(usb_path / "product"),
        "serial": _sysfs_text(usb_path / "serial"),
        "interfaces": interfaces,
        "has_video_interface": any(interface["interface_class"] == "0e" for interface in interfaces),
    }


def _is_dji_usb_device(usb_device, video_name=""):
    usb_names = " ".join((usb_device["manufacturer"], usb_device["product"], video_name)).casefold()
    return usb_device["vendor_id"] == DJI_VENDOR_ID or "dji" in usb_names


def _parent_usb_path(video_path):
    usb_path = None
    resolved_video_path = video_path.resolve()
    for parent_path in (resolved_video_path, *resolved_video_path.parents):
        if (parent_path / "idVendor").is_file():
            usb_path = parent_path
            break
    return usb_path


def _fourcc_name(pixel_format):
    return bytes((pixel_format >> (8 * byte_index)) & 0xFF for byte_index in range(4)).decode("ascii", errors="replace")


def _frame_sizes(device_descriptor, pixel_format):
    frame_sizes = []
    for size_index in range(256):
        query = _FrameSize(index=size_index, pixel_format=pixel_format)
        frame_size = _enumeration_query(device_descriptor, _ENUMERATE_FRAME_SIZES, query)
        if frame_size is None:
            break
        if frame_size.size_type == 1:
            frame_sizes.append((int(frame_size.size.discrete.width), int(frame_size.size.discrete.height)))
        elif frame_size.size_type in (2, 3):
            stepwise_size = frame_size.size.stepwise
            width_step = max(1, int(stepwise_size.width_step))
            height_step = max(1, int(stepwise_size.height_step))
            maximum_width = int(stepwise_size.minimum_width) + (
                (int(stepwise_size.maximum_width) - int(stepwise_size.minimum_width)) // width_step) * width_step
            maximum_height = int(stepwise_size.minimum_height) + (
                (int(stepwise_size.maximum_height) - int(stepwise_size.minimum_height)) // height_step) * height_step
            frame_sizes.extend(((maximum_width, maximum_height),
                                (int(stepwise_size.minimum_width), int(stepwise_size.minimum_height))))
            break
    return sorted({frame_size for frame_size in frame_sizes if frame_size[0] > 0 and frame_size[1] > 0}, reverse=True)


def _fastest_frame_interval(device_descriptor, pixel_format, width_px, height_px):
    fastest_numerator = 0
    fastest_denominator = 0
    maximum_fps = 0.0
    for interval_index in range(256):
        query = _FrameInterval(index=interval_index, pixel_format=pixel_format, width=width_px, height=height_px)
        frame_interval = _enumeration_query(device_descriptor, _ENUMERATE_FRAME_INTERVALS, query)
        if frame_interval is None:
            break
        interval = None
        if frame_interval.interval_type == 1:
            interval = frame_interval.interval.discrete
        elif frame_interval.interval_type in (2, 3):
            interval = frame_interval.interval.stepwise.minimum
        if interval is not None and interval.numerator > 0 and interval.denominator > 0:
            fps = interval.denominator / interval.numerator
            if fps > maximum_fps:
                fastest_numerator = int(interval.numerator)
                fastest_denominator = int(interval.denominator)
                maximum_fps = fps
        if frame_interval.interval_type in (2, 3):
            break
    return fastest_numerator, fastest_denominator, maximum_fps


def _capture_modes(device_descriptor, capture_type):
    modes = []
    for format_index in range(128):
        query = _FormatDescription(index=format_index, capture_type=capture_type)
        format_description = _enumeration_query(device_descriptor, _ENUMERATE_FORMATS, query)
        if format_description is None:
            break
        pixel_format = int(format_description.pixel_format)
        for width_px, height_px in _frame_sizes(device_descriptor, pixel_format):
            numerator, denominator, maximum_fps = _fastest_frame_interval(
                device_descriptor, pixel_format, width_px, height_px)
            modes.append({
                "width_px": width_px, "height_px": height_px,
                "pixel_format": _fourcc_name(pixel_format),
                "description": bytes(format_description.description).decode("utf-8", errors="replace"),
                "max_fps": maximum_fps,
                "frame_interval_numerator": numerator, "frame_interval_denominator": denominator,
            })
    modes.sort(key=lambda mode: (
        mode["width_px"] * mode["height_px"], mode["max_fps"], mode["pixel_format"] in ("MJPG", "JPEG")), reverse=True)
    return modes


def _control_descriptor(query):
    return {
        "control_id": int(query.control_id),
        "name": bytes(query.name).decode("utf-8", errors="replace"),
        "control_type": int(query.control_type),
        "minimum": int(query.minimum), "maximum": int(query.maximum), "step": int(query.step),
        "default_value": int(query.default_value), "flags": int(query.flags),
        "read_only": bool(query.flags & _CONTROL_READ_ONLY),
        "inactive": bool(query.flags & _CONTROL_INACTIVE),
    }


def _camera_controls(device_descriptor):
    controls_by_id = {}
    previous_control_id = 0
    for _control_index in range(512):
        query = _QueryControl(control_id=previous_control_id | _NEXT_CONTROL)
        control = _enumeration_query(device_descriptor, _QUERY_CONTROL, query)
        if control is None or control.control_id <= previous_control_id:
            break
        previous_control_id = int(control.control_id)
        if not control.flags & _CONTROL_DISABLED:
            controls_by_id[int(control.control_id)] = _control_descriptor(control)
    # Older drivers may not implement NEXT_CTRL; ask about these known axes explicitly.
    for control_id in sorted(_PAN_CONTROL_IDS | _TILT_CONTROL_IDS):
        if control_id not in controls_by_id:
            control = _enumeration_query(device_descriptor, _QUERY_CONTROL, _QueryControl(control_id=control_id))
            if control is not None and not control.flags & _CONTROL_DISABLED:
                controls_by_id[control_id] = _control_descriptor(control)
    return [controls_by_id[control_id] for control_id in sorted(controls_by_id)]


def _inspect_video_device(device_path, usb_device):
    video_device = None
    device_descriptor = os.open(device_path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        capabilities = _query_ioctl(device_descriptor, _QUERY_CAPABILITIES, _Capability())
        device_capabilities = (capabilities.device_capabilities if capabilities.capabilities & _CAP_DEVICE_CAPABILITIES
                               else capabilities.capabilities)
        capture_type = None
        if device_capabilities & _CAP_VIDEO_CAPTURE:
            capture_type = _VIDEO_CAPTURE
        elif device_capabilities & _CAP_VIDEO_CAPTURE_MULTIPLANE:
            capture_type = _VIDEO_CAPTURE_MULTIPLANE
        if capture_type is not None:
            controls = _camera_controls(device_descriptor)
            usable_control_ids = {control["control_id"] for control in controls
                                  if not control["read_only"] and not control["inactive"]}
            video_device = {
                "device_path": str(device_path),
                "card_name": bytes(capabilities.card).decode("utf-8", errors="replace"),
                "driver_name": bytes(capabilities.driver).decode("utf-8", errors="replace"),
                "bus_info": bytes(capabilities.bus_info).decode("utf-8", errors="replace"),
                "capture_type": "single_plane" if capture_type == _VIDEO_CAPTURE else "multi_plane",
                "usb_device": usb_device,
                "modes": _capture_modes(device_descriptor, capture_type),
                "controls": controls,
                "pan_tilt_controls": [control for control in controls
                                      if control["control_id"] in _PAN_CONTROL_IDS | _TILT_CONTROL_IDS],
                "supports_pan": bool(usable_control_ids & _PAN_CONTROL_IDS),
                "supports_tilt": bool(usable_control_ids & _TILT_CONTROL_IDS),
                "supports_pan_tilt": bool(usable_control_ids & _PAN_CONTROL_IDS) and bool(usable_control_ids & _TILT_CONTROL_IDS),
            }
    finally:
        os.close(device_descriptor)
    return video_device


def discover_dji_cameras():
    """Return USB identity, capture modes and queryable controls for DJI devices.

    ``video_devices[*]['modes']`` is sorted by pixel area, maximum FPS, then JPEG
    preference. An empty video list with a DJI USB entry usually means the camera
    still needs to be switched to its Webcam USB mode on the camera itself.
    """
    inventory = {"usb_devices": [], "video_devices": [], "errors": []}
    usb_devices_by_path = {}
    if USB_DEVICES_PATH.exists():
        for usb_entry in sorted(USB_DEVICES_PATH.iterdir()):
            usb_path = usb_entry.resolve()
            if (usb_path / "idVendor").is_file():
                usb_device = _usb_record(usb_path)
                if _is_dji_usb_device(usb_device):
                    usb_devices_by_path[str(usb_path)] = usb_device
    if VIDEO_DEVICES_PATH.exists():
        for video_entry in sorted(VIDEO_DEVICES_PATH.glob("video*")):
            usb_path = _parent_usb_path(video_entry)
            if usb_path is not None:
                usb_device = usb_devices_by_path.get(str(usb_path)) or _usb_record(usb_path)
                if _is_dji_usb_device(usb_device, _sysfs_text(video_entry / "name")):
                    usb_devices_by_path[str(usb_path)] = usb_device
                    device_path = pathlib.Path("/dev") / video_entry.name
                    try:
                        video_device = _inspect_video_device(device_path, usb_device)
                    except OSError as error:
                        inventory["errors"].append(f"{device_path}: {error}")
                    else:  # Only image-capture nodes are returned; metadata-only nodes are skipped.
                        if video_device is not None:
                            inventory["video_devices"].append(video_device)
    inventory["usb_devices"] = list(usb_devices_by_path.values())
    return inventory
