"""Film v4 rule 0 (spec/story_plant_v4.md section 0): prepare out/video/raw for the render of the changed frames.

    python3 v4_apply.py prepare      move the raw files of the frames to render (and of the renamed ones) to out/video/raw_replaced_v4/ (never deleted),
                                     copy the v3 raw file (and its _alt) of every renamed frame to its new index, write out/video/v4_render_list.json
    python3 v4_apply.py recopy       redo only the copies of the renamed frames (OLD first)
    python3 v4_apply.py check        every frame index has its raw file (and its _alt where the plan has an alt), exit 1 otherwise

v4_frames.json (written by v4_checks.py) holds [class, v3 index] per frame: same (keep), moved (rename from the v3 index), new (render)."""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "out", "video")
RAW = os.path.join(VID, "raw")
OLD = os.path.join(VID, "raw_replaced_v4")


def names(i):
    return [f"raw_{i:04d}.png", f"raw_{i:04d}_alt.png"]


def prepare():
    cls = json.load(open(os.path.join(VID, "v4_frames.json")))
    os.makedirs(OLD, exist_ok=True)
    marker = os.path.join(VID, "v4_render_list.json")
    if os.path.exists(marker):
        print("already prepared:", marker)
        return
    todo = [i for i, (k, _j) in enumerate(cls) if k != "same"]
    for i in todo:                                         # nothing is deleted: the v3 files go to raw_replaced_v4
        for n in names(i):
            src = os.path.join(RAW, n)
            if os.path.exists(src):
                dst = os.path.join(OLD, n)
                if os.path.exists(dst):
                    raise SystemExit(f"{dst} exists already: refusing to overwrite")
                shutil.move(src, dst)
    moved = copy_moved(cls)
    new = [i for i, (k, _j) in enumerate(cls) if k == "new"]
    json.dump(dict(new=new, moved=moved), open(marker, "w"))
    print("prepared:", len(new), "frames to render,", moved, "renamed")


def copy_moved(cls):
    """Copy the v3 raw file (and its _alt) of every renamed frame to its new index.
    OLD first: a v3 index that is itself re-rendered or renamed has its v3 file in OLD, while RAW may already hold the
    v4 copy written earlier in this loop (bug of 2026-12-05: chains of renamed frames picked v4 copies, wrong shots)."""
    moved = 0
    for i, (k, j) in enumerate(cls):
        if k != "moved":
            continue
        for n_new, n_old in zip(names(i), names(j)):
            for d in (OLD, RAW):
                src = os.path.join(d, n_old)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(RAW, n_new))
                    break
        moved += 1
    return moved


def recopy():
    cls = json.load(open(os.path.join(VID, "v4_frames.json")))
    print("recopied:", copy_moved(cls), "renamed frames")


def check():
    plan = json.load(open(os.path.join(VID, "plan.json")))["frames"]
    miss = [i for i in range(len(plan)) if not os.path.exists(os.path.join(RAW, names(i)[0]))]
    miss_alt = [i for i in range(len(plan)) if plan[i].get("alt") and plan[i].get("xfade", 0.0) > 0.004 and not os.path.exists(os.path.join(RAW, names(i)[1]))]
    print("missing frames:", len(miss), miss[:10], "missing alt:", len(miss_alt), miss_alt[:10])
    return 1 if miss else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["recopy"]:
        recopy()
    elif sys.argv[1:] == ["check"]:
        sys.exit(check())
    else:
        raise SystemExit(__doc__)
