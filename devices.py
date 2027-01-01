"""Dense device peaks per accelerator. Rates use decimal GB/s and TFLOP/s."""

from hardwares.hardware_params import hardware_params


def device(key, name, capacity, bandwidth, fp16, fp8=0, link=0, int8=0, source=""):
    return dict(id=key, name=name, memory_gb=capacity, bandwidth_gbps=bandwidth,
                fp16_tflops=fp16, fp8_tflops=fp8, link_gbps=link, int8_tops=int8, source=source)


NVIDIA = "https://www.nvidia.com/en-us/data-center/"
AMD = "https://www.amd.com/en/products/accelerators/instinct/"
DEVICES = {}


def register(key, name, capacity, bandwidth, fp16, fp8=0, link=0, source=""):
    DEVICES[key] = device(key, name, capacity, bandwidth, fp16, fp8, link, source=source)


# Link figures are one-way peak rates. Use measured rates for a specific topology.
register("nvidia_H100_SXM", "NVIDIA H100 SXM", 80, 3350, 989, 1979, 450, NVIDIA + "h100/")
register("nvidia_H200", "NVIDIA H200 SXM", 141, 4800, 989, 1979, 450, NVIDIA + "h200/")
register("nvidia_B200", "NVIDIA HGX B200", 180, 8000, 2250, 4500, 900, NVIDIA + "hgx/")
register("nvidia_B300", "NVIDIA HGX B300", 270, 7700, 2250, 4500, 900, NVIDIA + "hgx/")
register("nvidia_GB200", "GB200 NVL72 · per GPU", 186, 8000, 2500, 5000, 900, NVIDIA + "gb200-nvl72/")
register("nvidia_GB300", "GB300 NVL72 · per GPU", 279, 8000, 2500, 5000, 900, NVIDIA + "gb300-nvl72/")
register("amd_MI250", "AMD Instinct MI250", 128, 3200, 362.1, source=AMD + "mi200/mi250.html")
register("amd_MI300X", "AMD Instinct MI300X", 192, 5300, 1307.4, 2614.9, source=AMD + "mi300/mi300x.html")
register("amd_MI325X", "AMD Instinct MI325X", 256, 6000, 1307.4, 2614.9, source=AMD + "mi300/mi325x.html")
register("amd_MI350X", "AMD Instinct MI350X", 288, 8000, 2300, 4600, source=AMD + "mi350/mi350x.html")
GEFORCE = "https://www.nvidia.com/en-us/geforce/graphics-cards/"
register("nvidia_RTX3090", "GeForce RTX 3090", 24, 936, 142, source=GEFORCE + "30-series/rtx-3090-3090ti/")
register("nvidia_RTX4090", "GeForce RTX 4090", 24, 1008, 330.3, 660.6, source=GEFORCE + "40-series/rtx-4090/")
register("nvidia_RTX5090", "GeForce RTX 5090", 32, 1792, 419, 838, source=GEFORCE + "50-series/rtx-5090/")
register("atlas_A2", "Atlas 800T A2 · 2.5 PF · per NPU", 64, 1600, 312.5,
         source="https://www.hiascend.com/cn/hardware/ai-server/900a2")
register("jetson_agx_orin", "Jetson AGX Orin 64 GB", 64, 204.8, 42.5,
         source="https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/")
register("jetson_thor", "Jetson AGX Thor T5000", 128, 273, 258.5, 517,
         source="https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai")

# Keep legacy identifiers addressable in saved experiments.
CAPACITIES = dict(V100=32, A6000=48, A6000_Ada=48, A100=40, A100_40G=40, A100_80G=80,
                  A800_80G_SXM=80, A40=48, H100=80, H100_SXM=80, H100_PCIe=80, L40=48)
for key, hw in hardware_params.items():
    if key not in DEVICES and key.startswith("nvidia_"):
        DEVICES[key] = device(key, key.replace("_", " "), CAPACITIES[key[7:]],
                              hw["bandwidth"] / 1e9, hw["FP16"] / 1e12,
                              int8=hw.get("INT8", 0) / 1e12, source=NVIDIA)
DEVICES["nvidia_H100"] = dict(DEVICES["nvidia_H100_SXM"], id="nvidia_H100")


def resolve(value):
    if isinstance(value, str) and value in DEVICES:
        return DEVICES[value]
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
