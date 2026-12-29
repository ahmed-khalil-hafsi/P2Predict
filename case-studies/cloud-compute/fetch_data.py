"""Fetch cloud server specs and list prices for AWS, Azure and Google Cloud.

Data provenance
---------------
The three files come from the open-source ec2instances.info project
(https://github.com/vantage-sh/ec2instances.info, MIT license), which
rebuilds them from each provider's own public price lists (the AWS Price
List API, the Azure Retail Prices API and the Google Cloud Billing Catalog)
and joins them to the published server specs. The project refreshes them
continuously, so a later download will show slightly different prices.

No account or API key is needed.

Usage
-----
::

    python fetch_data.py [--out data/]

Writes ``aws.json`` (~320 MB), ``azure.json`` (~45 MB) and ``gcp.json``
(~6 MB) plus ``fetched_at.txt`` recording when they were downloaded.
"""

import argparse
import datetime as dt
import urllib.request
from pathlib import Path

SOURCES = {
    "aws.json": "https://instances.vantage.sh/instances.json",
    "azure.json": "https://instances.vantage.sh/azure/instances.json",
    "gcp.json": "https://instances.vantage.sh/gcp/instances.json",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(Path(__file__).parent / "data"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        print(f"Downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "p2predict-case-study"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(out / name, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        print(f"  -> {out / name} ({(out / name).stat().st_size / 1e6:.0f} MB)")

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (out / "fetched_at.txt").write_text(stamp + "\n")
    print(f"Fetched at {stamp}")


if __name__ == "__main__":
    main()
