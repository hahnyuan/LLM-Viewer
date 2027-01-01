[LLM Viewer](../README.md) / Hardware

# Reading a hardware profile

The [hardware catalog](https://llm-viewer.com/#hardware) has 99 profiles in 89 rows. Select a version, then open **Sources** to see its specifications, release date and the basis for any estimates. Use the exact ID from `python3 -m llm_viewer hardware` to reproduce the selection offline.

## Same name, different hardware

The two RTX PRO 6000 Blackwell workstation cards share a row, not a compute rate. [NVIDIA’s architecture white paper, Table 4](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf#page=46) lists both versions.

| Version | Memory | Bandwidth | Dense FP16 | Dense FP8 | Graphics power |
| --- | ---: | ---: | ---: | ---: | ---: |
| Workstation | 96 GB | 1,792 GB/s | 503.8 TFLOP/s | 1,007.6 TFLOP/s | 600 W |
| Max-Q | 96 GB | 1,792 GB/s | 438.9 TFLOP/s | 877.9 TFLOP/s | 300 W |

The other grouped series are A100, A800, H100, H200, H800, V100 and Arc A770. Filtering a series by capacity or form factor narrows the available versions. You can compare two versions of the same series.

## What counts as one device?

- **NVIDIA:** HGX and NVL system specifications are converted to per-GPU values. Each A16 board contains [four separate 16 GB GPUs](https://images.nvidia.com/content/Solutions/data-center/vgpu-a16-datasheet.pdf).
- **AMD:** [ROCm exposes two logical GPUs per MI250 or MI250X module](https://rocm.docs.amd.com/en/docs-6.2.2/conceptual/gpu-arch/mi250.html). Each rank has 64 GB and 1,600 GB/s. Use two ranks to represent both dies.
- **Intel:** each GPU on a [Flex 140](https://cdrdv2-public.intel.com/784470/784470_Accelerate%20Media%20Processing%20with%20%E2%80%8B%20Intel%C2%AE%20Xeon%C2%AE%20Processor%20and%20%E2%80%8B%20Intel%C2%AE%20Data%20Center%20GPU%20Flex%20Series%E2%80%8B.pdf#page=9) has a separate memory pool. Gaudi 3 uses the signed FP16 rate rather than BF16.
- **Unified memory:** Apple silicon, Jetson and MI300A share memory with the CPU. For a particular system, enter the usable capacity under **Custom device** after reserving space for the OS and other processes.

## How to check the numbers

| Field | Convention |
| --- | --- |
| Memory and bandwidth | Decimal GB and GB/s. A named configuration may have less memory than the largest option in its family. |
| Compute | Dense throughput. When the manufacturer explicitly lists sparse throughput as twice dense, the profile uses half the sparse value. Accumulator precision matters: see [NVIDIA’s GeForce tables](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47). |
| Interconnect | One-way bandwidth per rank. This can be an aggregate across links. Set **Link (GB/s)** separately for the effective rate on your topology. |
| Missing values | A dash means that no rate is specified. The estimator uses the [precision fallback rules](estimates.md#settings-and-limits). |

As of January 2027, 96 of 99 profiles link to a chip manufacturer as their primary source. The other three use Lenovo product guides for the [two A800 variants](https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-pcie-gpu) and [H800 PCIe](https://lenovopress.lenovo.com/lp1814-thinksystem-nvidia-h800-pcie-gen5-gpu). A manufacturer link does not mean the vendor publishes every field.

Apple publishes GPU configurations and memory specifications, but the FP16 vector rates are third-party estimates. The first M1 bandwidth is also an estimate. For H20, [NVIDIA confirms the 96 GB model](https://docs.nvidia.com/ai-enterprise/release-8/latest/infra-software/vgpu/features/nvswitch.html); the performance fields rely on secondary sources. The [offline data](../devices.json) keeps these references separate.
