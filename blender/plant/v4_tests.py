"""Film v4, section 7 test stills: boiling close-up, core between the rods, SG cutaway over the U-bends.

  python3 blender/plant/v4_tests.py plan                 writes out/video/v4_tests/plan_tests.json (v3 records + the liquid flag, SG test camera)
  PLAN_JSON=out/video/v4_tests/plan_tests.json blender -b --factory-startup -P blender/plant/animate.py -- --frames F --raw out/video/v4_tests/raw
  python3 blender/plant/v4_tests.py compose              overlay (compose.py) + side by side with the v3 frame -> out/video/v4_tests/*.png
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "out", "video", "v4_tests")
V3_PLAN = os.path.join(ROOT, "out", "video", "plan_v3.json")
V3_MP4 = os.path.join(ROOT, "out", "video", "plant-1080x1350.mp4")
TESTS = {                      # name: (v3 frame of the same time, liquid fx key)
    "boil": 2010,              # 67.0 s
    "core": 1095,              # 36.5 s
    "sg": 2150,                # 71.7 s
}


def make_plan():
    plan = json.load(open(V3_PLAN))
    for name, f in TESTS.items():
        rec = plan["frames"][f]
        rec["fx"]["liquid"] = True
    for f in range(1940, 2140):          # the whole boiling shot, to check the bubbles over time
        fx = plan["frames"][f]["fx"]
        if fx.get("kind") == "relay" and fx.get("which") == 3:
            fx["liquid"] = True
    os.makedirs(OUT, exist_ok=True)
    json.dump(plan, open(os.path.join(OUT, "plan_tests.json"), "w"))
    print("plan_tests.json written")


def v3_frame(f):
    """The v3 film frame f (1080x1350, overlay included) cut from the delivered mp4."""
    p = os.path.join(OUT, "v3", f"v3_{f:04d}.png")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", V3_MP4, "-vf", f"select=eq(n\\,{f})", "-frames:v", "1", "-vsync", "0", p], check=True)
    return p


def compose(names, raw=os.path.join(OUT, "raw")):
    from PIL import Image, ImageDraw, ImageFont
    plan = json.load(open(os.path.join(OUT, "plan_tests.json")))
    for n in names:                       # R10: the dots of the leaders sit on the actual steam bubble and the actual liquid molecule of the frame
        ap = os.path.join(raw, f"raw_{TESTS[n]:04d}.anchors.json")
        if os.path.exists(ap):
            a = json.load(open(ap))
            leaders = []                  # the SG keeps the v3 leader (its dot is on the v3 hero)
            if n == "sg":
                continue
            if "steam" in a:
                leaders.append(dict(text="steam", x=a["steam"]["x"], y=a["steam"]["y"], dx=-150, dy=-95, col="secondary", a=1.0))
            if "liquid" in a:
                leaders.append(dict(text="liquid water", x=a["liquid"]["x"], y=a["liquid"]["y"], dx=70, dy=-70, col="secondary", a=1.0))
            plan["frames"][TESTS[n]]["leaders"] = leaders
    json.dump(plan, open(os.path.join(OUT, "plan_final.json"), "w"))
    env = dict(os.environ, PLAN_JSON=os.path.join(OUT, "plan_final.json"), COMPOSE_W="1080")
    cdir = os.path.join(OUT, "comp")
    for n in names:
        f = TESTS[n]
        subprocess.run([sys.executable, os.path.join(HERE, "compose.py"), "--frames", str(f), "--raw", raw, "--out", cdir], check=True, env=env)
        new = Image.open(os.path.join(cdir, f"comp_{f:04d}.png")).convert("RGB")
        if new.size != (1080, 1350):
            new = new.resize((1080, 1350), Image.LANCZOS)
        new.save(os.path.join(OUT, f"{n}_v4.png"))
        old = Image.open(v3_frame(f)).convert("RGB")
        sheet = Image.new("RGB", (2 * 1080 + 24, 1350 + 56), (12, 14, 18))
        sheet.paste(old, (0, 56))
        sheet.paste(new, (1080 + 24, 56))
        d = ImageDraw.Draw(sheet)
        fnt = ImageFont.truetype(os.path.join(ROOT, "assets", "fonts", "Inter-Medium.ttf"), 28)
        d.text((24, 12), f"v3, {f / 30:.1f} s", font=fnt, fill=(190, 198, 210))
        d.text((1080 + 24 + 24, 12), f"v4 test: liquid medium, {f / 30:.1f} s", font=fnt, fill=(190, 198, 210))
        sheet.save(os.path.join(OUT, f"{n}_side_by_side.png"))
        print("wrote", os.path.join(OUT, f"{n}_side_by_side.png"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan":
        make_plan()
    elif cmd == "compose":
        compose(sys.argv[2].split(",") if len(sys.argv) > 2 else list(TESTS))
