"""Short-lived PortAudio process. Each launch discovers the current Windows devices."""
import ctypes
import json
import sys

import sounddevice as sd


def defaults():
    wasapi = next((host["default_input_device"] for host in sd.query_hostapis()
                   if host["name"] == "Windows WASAPI"), -1)
    return list(dict.fromkeys(i for i in (wasapi, sd.default.device[0]) if i >= 0))


def endpoint_id(index):
    # IMMDevice::GetId returns an ID that survives changes to PortAudio's list order.
    library = ctypes.CDLL(sd._libname)
    device = ctypes.c_void_p()
    if library.PaWasapi_GetIMMDevice(index, ctypes.byref(device)) or not device:
        return None
    vtable = ctypes.cast(device, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    get_id = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vtable[5])
    value = ctypes.c_void_p()
    if get_id(device, ctypes.byref(value)) or not value:
        return None
    try:
        return ctypes.wstring_at(value).lower()
    finally:
        ctypes.windll.ole32.CoTaskMemFree(value)


def inventory():
    hosts = sd.query_hostapis()
    inputs = [(i, info, hosts[info["hostapi"]]["name"]) for i, info in enumerate(sd.query_devices())
              if info["max_input_channels"]]
    native = [entry for entry in inputs if entry[2] == "Windows WASAPI"]
    devices = []
    preferred = defaults()[:1]
    for index, info, host in native or inputs:
        key = endpoint_id(index) if host == "Windows WASAPI" else None
        devices.append(dict(index=index, key=key or str(index), name=info["name"], host=host,
                            channels=info["max_input_channels"], sample_rate=int(info["default_samplerate"]),
                            is_default=preferred == [index]))
    return devices


def write_header(data):
    sys.stdout.buffer.write(json.dumps(data).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def capture(index):
    if isinstance(index, str):
        selected = next((d for d in inventory() if d["key"] == index), None)
        if not selected:
            write_header({"error": "所选麦克风已断开。请连接该设备或重新选择输入设备。"})
            return
        candidates = [selected["index"]]
    else:
        candidates = defaults() if index is None else [index]
    errors = []
    for device in candidates:
        try:
            info = sd.query_devices(device, kind="input")
            rate = int(info["default_samplerate"])
            block = max(1, rate // 20)
            stream = sd.RawInputStream(device=device, samplerate=rate, channels=1, dtype="float32")
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
        except Exception as exc:
            errors.append(str(exc))
            continue
        try:
            host = sd.query_hostapis(info["hostapi"])["name"]
            key = endpoint_id(device) if host == "Windows WASAPI" else None
            write_header({"device": {"index": device, "name": info["name"], "host": host,
                                     "key": key or str(device), "sample_rate": rate},
                          "sample_rate": rate, "block": block})
            while True:
                samples, _ = stream.read(block)
                sys.stdout.buffer.write(samples)
                sys.stdout.buffer.flush()
        finally:
            stream.close()
    write_header({"error": " / ".join(errors) or "Windows 没有可用的默认输入设备。"})


if __name__ == "__main__":
    if sys.argv[1] == "list":
        write_header(inventory())
    else:
        key = sys.argv[2] if len(sys.argv) == 3 else None
        capture(int(key) if key and key.isdecimal() else key)
