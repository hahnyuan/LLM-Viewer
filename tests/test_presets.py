"""Check the public ordering, legacy references and usable device profiles."""
from itertools import groupby

import pytest

from devices import resolve
from inference import analyze, catalog


@pytest.mark.parametrize("field", ["models", "hardware"])
def test_vendor_and_release_order(field):
    entries = catalog()[field]
    vendors = []
    for vendor, items in groupby(entries, lambda row: row["vendor"]):
        vendors.append(vendor)
        group = list(items)
        releases = [item["released"] for item in group]
        assert releases == sorted(releases, reverse=True)
        assert all(item.get("release_source", item["source"]).startswith("https://") for item in group)
    assert vendors == sorted(set(vendors), key=str.casefold)


def test_canonical_hardware_and_bookmarks():
    devices = catalog()["hardware"]
    ids = {d["id"] for d in devices}
    assert len(ids) == len(devices)
    assert {"intel_Gaudi3", "amd_MI355X", "nvidia_RTX5080", "nvidia_L4", "apple_M4_Max_40GPU", "intel_Arc_B580", "amd_RX9070XT"} <= ids
    assert resolve("nvidia_A100")["id"] == "nvidia_A100_40G"
    assert resolve("nvidia_H100")["id"] == "nvidia_H100_SXM"
    for alias, target in catalog()["hardware_aliases"].items():
        assert alias not in ids and target in ids
        assert resolve(alias) == resolve(target)
    for device in devices:
        profile = resolve(device)
        estimate = analyze(dict(model="facebook/opt-125m", hardware=device["id"]))
        assert estimate["summary"]["latency"] > 0
        assert estimate["summary"]["capacity"] == profile["memory_gb"] * 1e9


def test_device_categories_and_shared_memory():
    hardware = catalog()["hardware"]
    assert {d["vendor"] for d in hardware} == {"AMD", "Apple", "Intel", "NVIDIA"}
    assert {d["segment"] for d in hardware} == {"Consumer", "Server", "Workstation", "Edge"}
    assert resolve("intel_Arc_B580")["segment"] == "Consumer"
    assert resolve("intel_Max_1550")["segment"] == "Server"
    mac = resolve("apple_M4_Max_40GPU")
    assert mac["unified"] and mac["memory_gb"] == 128
    estimate = analyze(dict(model="facebook/opt-125m", hardware=mac["id"]))
    assert any("Unified memory" in message for message in estimate["warnings"])
