"""Run the tertiary circuit model and write out/tertiary1d.json (runs the secondary model first for the condenser duty).

Run: secondary/.venv/bin/python tertiary/run.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from tertiary.model import run_tertiary  # noqa: E402


def main():
    result = run_tertiary()
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "tertiary1d.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    print("headline")
    for k, v in result["headline"].items():
        print(f"  {k:40s} {v}")
    print("segments")
    for i, s in enumerate(result["segments"]):
        print(f"  {i:2d} {s['name']:24s} L {s['length_m']:8.1f} m ({s['length_source']:10s}) t {s['t_enter_s']:8.1f} -> {s['t_exit_s']:8.1f} s "
              f"v {s['v_mean_ms']:7.2f} T {s['t_in_c']:5.1f}->{s['t_out_c']:5.1f} p {s['p_in_pa'] / 1e5:5.2f}->{s['p_out_pa'] / 1e5:5.2f}")
    print("checks")
    for c in result["checks"]:
        print(("  OK   " if c["ok"] else "  FAIL ") + c["name"] + " : " + c["value"])
    return 0 if all(c["ok"] for c in result["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
