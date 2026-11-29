"""Run the secondary circuit model and write out/secondary1d.json.

Run: secondary/.venv/bin/python secondary/run.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from secondary.model import run_secondary  # noqa: E402


def main():
    result = run_secondary()
    result.pop("_internal", None)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "secondary1d.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    print("headline")
    for k, v in result["headline"].items():
        print(f"  {k:36s} {v}")
    print("segments")
    for i, s in enumerate(result["segments"]):
        print(f"  {i:2d} {s['name']:18s} L {s['length_m']:8.2f} m ({s['length_source']:14s}) t {s['t_enter_s']:9.3f} -> {s['t_exit_s']:9.3f} s "
              f"v {s['v_mean_ms']:8.2f} m/s T {s['t_in_c']:7.1f}->{s['t_out_c']:7.1f} p {s['p_in_pa'] / 1e5:6.2f}->{s['p_out_pa'] / 1e5:6.2f} bar "
              f"x {s['x_in']:.3f}->{s['x_out']:.3f}")
    print("checks")
    for c in result["checks"]:
        print(("  OK   " if c["ok"] else "  FAIL ") + c["name"] + " : " + c["value"])
    return 0 if all(c["ok"] for c in result["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
