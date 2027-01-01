"""Dense device peaks per accelerator. Rates use decimal GB/s and TFLOP/s."""

from presets import load_presets


DEVICES = load_presets("devices.json")
ALIASES = {"nvidia_A100": "nvidia_A100_40G", "nvidia_H100": "nvidia_H100_SXM"}


def resolve(value):
    if isinstance(value, str):
        key = ALIASES.get(value, value)
        if key in DEVICES:
            return DEVICES[key]
    if not isinstance(value, dict):
        raise ValueError("Unknown hardware profile")
    fields = {}
    for key in ("memory_gb", "bandwidth_gbps", "fp16_tflops", "fp8_tflops", "link_gbps", "int8_tops"):
        number = value.get(key, 0)
        optional = key in ("fp8_tflops", "link_gbps", "int8_tops")
        if type(number) not in (int, float) or not 0 <= number <= 1e9 or (not optional and number < 1e-6):
            raise ValueError(f"Invalid hardware value: {key}")
        fields[key] = number
    return fields
