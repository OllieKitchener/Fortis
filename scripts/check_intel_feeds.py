#!/usr/bin/env python3
"""Check that Fortis can download and parse the live threat-intel feeds.

    python scripts/check_intel_feeds.py            # CISA KEV
    python scripts/check_intel_feeds.py --nvd      # also one NVD lookup (sends a CVE ID to nvd.nist.gov)

Run this once on a machine with internet access (the unit tests use recorded
fixtures and never touch the network). Exit code 0 = feeds usable.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import settings  # noqa: E402
from core.intel import kev, nvd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvd", action="store_true", help="also test one NVD lookup")
    args = ap.parse_args()
    settings.intel_online = True

    print(f"Downloading {settings.kev_url} ...")
    cat = kev.load(force_refresh=True)
    print(" ->", cat.describe())
    if cat.source != "live":
        print("FAIL: could not download the live KEV feed (offline, blocked, or the format changed).")
        return 1
    seed = kev._seed()
    missing = [c for c in seed.entries if c not in cat.entries]
    sample = next(iter(cat.entries.items()))
    print(f" -> sample entry: {sample[0]} = {sample[1]}")
    print(f" -> bundled seed entries present in the live catalogue: {len(seed.entries) - len(missing)}/{len(seed.entries)}")
    if missing:
        print("    not in live catalogue (check the seed):", ", ".join(missing))
    ok = len(cat.entries) > 500 and not missing

    if args.nvd:
        settings.nvd_lookup = True
        rec = nvd.lookup(["CVE-2021-44228"]).get("CVE-2021-44228")
        print(" -> NVD CVE-2021-44228:", rec)
        ok = ok and bool(rec and rec.get("cvss"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
