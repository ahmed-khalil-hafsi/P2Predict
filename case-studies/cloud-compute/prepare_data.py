"""Turn the three provider files into one spec-and-price table.

One row = one server type, in one city, at the on-demand Linux list price
(US$ per hour). The point of the table is a fair comparison, so it keeps
only what all three providers sell on the same terms:

* **Matched cities.** Nine metros where AWS, Azure and Google Cloud each run
  a region (table ``METROS``), so "provider" and "city" are not confused.
* **Current generation.** AWS ``generation == "current"``; Azure sizes at
  version v5 or newer; Google Cloud minus the 2014-era N1 family.
* **CPU servers only.** GPU, FPGA and AI-accelerator servers are dropped:
  their price is mostly the accelerator model, which the Azure file does not
  name, so a cross-provider comparison would not be fair.

Specs kept (the same meaning for every provider):

``vcpus``, ``memory_gib``, ``cpu_vendor`` (Intel / AMD / ARM, or "x86 (any)"
for Google's E2, where Google picks), ``workload`` (general, compute,
memory, storage, burstable, hpc), ``local_ssd``, ``bare_metal``,
``provider`` and ``metro``.

Usage::

    python prepare_data.py [--data data/]

Writes ``data/cloud_compute.csv``.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

# metro -> (AWS region, Azure region, Google Cloud region)
METROS = {
    "Virginia": ("us-east-1", "us-east", "us-east4"),
    "Oregon / Washington": ("us-west-2", "us-west-2", "us-west1"),
    "Frankfurt": ("eu-central-1", "germany-west-central", "europe-west3"),
    "London": ("eu-west-2", "united-kingdom-south", "europe-west2"),
    "Singapore": ("ap-southeast-1", "asia-pacific-southeast", "asia-southeast1"),
    "Tokyo": ("ap-northeast-1", "japan-east", "asia-northeast1"),
    "Mumbai / Pune": ("ap-south-1", "central-india", "asia-south1"),
    "Sao Paulo": ("sa-east-1", "brazil-south", "southamerica-east1"),
    "Sydney": ("ap-southeast-2", "australia-east", "australia-southeast1"),
}


def _num(value) -> float:
    """Spec fields are numbers in some records and strings in others."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _price(pricing: dict, region: str) -> float | None:
    try:
        value = float(pricing[region]["linux"]["ondemand"])
    except (KeyError, TypeError, ValueError):
        return None
    return value if value > 0 else None


def _rows(provider: str, spec: dict, pricing: dict, region_index: int):
    for metro, regions in METROS.items():
        price = _price(pricing, regions[region_index])
        if price is not None:
            yield {**spec, "provider": provider, "metro": metro, "price_per_hour": price}


# ---------------------------------------------------------------- AWS
AWS_ACCELERATED = {"GPU instance", "Machine Learning ASIC Instances",
                   "FPGA Instances", "Media Accelerator Instances"}
AWS_WORKLOAD = {"General purpose": "general", "Compute optimized": "compute",
                "Memory optimized": "memory", "Storage optimized": "storage",
                "Micro instances": "burstable"}


def aws_rows(items):
    for x in items:
        if x.get("generation") != "current" or x["family"] in AWS_ACCELERATED:
            continue
        if _num(x.get("GPU")) > 0 or _num(x.get("FPGA")) > 0:
            continue
        name = x["instance_type"]
        proc = (x.get("physical_processor") or "").lower()
        if "apple" in proc or name.startswith("mac"):
            continue  # Mac minis are dedicated hosts, not comparable
        if "graviton" in proc or "arm64" in (x.get("arch") or []):
            vendor = "ARM"
        elif "amd" in proc:
            vendor = "AMD"
        elif "intel" in proc:
            vendor = "Intel"
        else:
            continue
        workload = AWS_WORKLOAD.get(x["family"])
        if workload == "general" and re.match(r"t\d", name):
            workload = "burstable"
        if workload is None:
            continue
        spec = {
            "instance_type": name,
            "vcpus": int(_num(x["vCPU"])),
            "memory_gib": _num(x["memory"]),
            "cpu_vendor": vendor,
            "workload": workload,
            "local_ssd": bool(x.get("storage")),
            "bare_metal": bool(x.get("is_bare_metal")) or name.endswith(".metal")
                          or ".metal-" in name,
        }
        yield from _rows("AWS", spec, x["pricing"], 0)


# ---------------------------------------------------------------- Azure
# Azure size names: <family><vcpus><feature letters>v<version>, e.g.
# d8asv5 = D family, 8 vCPU, a=AMD, s=premium storage, version 5.
AZ_NAME = re.compile(r"^([a-z]+?)(\d+)([a-z\-]*?)v(\d+)$")
AZ_WORKLOAD = {"generalpurpose": "general", "computeoptimized": "compute",
               "memoryoptimized": "memory", "storageoptimized": "storage",
               "highperformancecompute": "hpc"}


def azure_rows(items):
    for x in items:
        m = AZ_NAME.match(x["instance_type"])
        if not m or int(m.group(4)) < 5:
            continue
        if _num(x.get("GPU")) > 0 or x["category"] == "gpu":
            continue
        family, _, letters, _ = m.groups()
        letters = letters.replace("-", "")
        if family.startswith("n"):  # N-series are GPU families
            continue
        if "p" in letters:
            vendor = "ARM"
        elif "a" in letters:
            vendor = "AMD"
        else:
            vendor = "Intel"
        workload = AZ_WORKLOAD.get(x["category"])
        if family.startswith("b"):
            workload = "burstable"
        if workload is None:
            continue
        storage = x.get("storage") or {}
        spec = {
            "instance_type": x["instance_type"],
            "vcpus": int(_num(x["vcpu"])),
            "memory_gib": _num(x["memory"]),
            "cpu_vendor": vendor,
            "workload": workload,
            "local_ssd": "d" in letters or bool(storage.get("nvme_ssd")),
            "bare_metal": False,
        }
        yield from _rows("Azure", spec, x["pricing"], 1)


# ---------------------------------------------------------------- Google Cloud
GCP_AMD = {"n2d", "c2d", "t2d", "c3d", "c4d", "n4d", "h4d"}
GCP_ARM = {"t2a", "c4a", "n4a"}
# Workload class by machine series, as Google classifies them
# (cloud.google.com/compute/docs/machine-resource). The source file files
# C3/C4 under "Compute optimized", but Google sells them as general purpose;
# using Google's own classes keeps "workload" comparable across providers.
GCP_SERIES_WORKLOAD = {
    **{s: "general" for s in ("c3", "c3d", "c4", "c4a", "c4d", "c4n", "n2", "n2d",
                              "n4", "n4a", "n4d", "e2", "t2d", "t2a")},
    **{s: "compute" for s in ("c2", "c2d")},
    **{s: "hpc" for s in ("h3", "h4d")},
    **{s: "memory" for s in ("m1", "m2", "m3", "m4", "m4n", "x4")},
    **{s: "storage" for s in ("z3",)},
}


def gcp_rows(items):
    for x in items:
        name = x["instance_type"]
        series = name.split("-")[0]
        if series == "n1" or x["family"] == "Accelerator optimized":
            continue
        if _num(x.get("GPU")) > 0 or series in {"a2", "a3", "a4", "g2", "g4"}:
            continue
        if series in GCP_ARM:
            vendor = "ARM"
        elif series in GCP_AMD:
            vendor = "AMD"
        elif series == "e2":
            vendor = "x86 (any)"
        else:
            vendor = "Intel"
        if x.get("shared_cpu"):
            workload = "burstable"
        else:
            workload = GCP_SERIES_WORKLOAD.get(series)
        if workload is None:
            print(f"  skipping unclassified Google Cloud series {series!r} ({name})")
            continue
        spec = {
            "instance_type": name,
            "vcpus": int(_num(x["vCPU"])),
            "memory_gib": _num(x["memory"]),
            "cpu_vendor": vendor,
            "workload": workload,
            "local_ssd": bool(x.get("local_ssd")) or name.endswith("-lssd"),
            "bare_metal": name.endswith("-metal"),
        }
        yield from _rows("Google Cloud", spec, x["pricing"], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(Path(__file__).parent / "data"))
    args = parser.parse_args()
    data = Path(args.data)

    rows = []
    rows += aws_rows(json.load(open(data / "aws.json")))
    rows += azure_rows(json.load(open(data / "azure.json")))
    rows += gcp_rows(json.load(open(data / "gcp.json")))
    df = pd.DataFrame(rows)
    df = df[(df.vcpus > 0) & (df.memory_gib > 0)]
    # "General", "compute" and "memory optimized" are each provider's own
    # marketing classes and do not line up (Google sells high-memory shapes as
    # general purpose; AWS sells them as a memory-optimized family). The spec
    # underneath is memory per vCPU, so that is what the model gets. The
    # workload label keeps only real capability differences.
    df["memory_per_vcpu"] = (df.memory_gib / df.vcpus).round(3)
    df["workload"] = df.workload.replace(
        {"general": "standard", "compute": "standard", "memory": "standard",
         "storage": "storage-dense"})
    df = df.drop_duplicates(subset=["provider", "instance_type", "metro"])
    df = df.sort_values(["provider", "instance_type", "metro"]).reset_index(drop=True)

    out = data / "cloud_compute.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows, {df.instance_type.nunique():,} server types")
    print(df.groupby("provider").agg(rows=("price_per_hour", "size"),
                                     types=("instance_type", "nunique"),
                                     median_price=("price_per_hour", "median")))
    print(df.groupby(["provider", "cpu_vendor"]).size().unstack(fill_value=0))
    print(df.groupby(["provider", "workload"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
