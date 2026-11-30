"""Package the Blender add-on (blender_addon/blinkreactor_live + the server's wire protocol) as a zip for
Edit > Preferences > Add-ons > Install from Disk, or copy it straight into a Blender add-on folder.

    python tools/pack_blender_addon.py                       # -> dist/blinkreactor_live.zip
    python tools/pack_blender_addon.py --install ~/.config/blender/5.0/scripts/addons
"""

import argparse
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON = os.path.join(ROOT, "blender_addon", "blinkreactor_live")
WIRE = os.path.join(ROOT, "src", "blinkreactor", "live", "wire.py")


def files():
    out = [(os.path.join(ADDON, f), f) for f in sorted(os.listdir(ADDON)) if f.endswith(".py")]
    return [*out, (WIRE, "wire.py")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dist", "blinkreactor_live.zip"))
    ap.add_argument("--install", default=None, help="copy the add-on folder into this Blender add-on directory instead")
    a = ap.parse_args()
    if a.install:
        dst = os.path.join(os.path.expanduser(a.install), "blinkreactor_live")
        os.makedirs(dst, exist_ok=True)
        for src, rel in files():
            shutil.copy2(src, os.path.join(dst, rel))
        print(f"installed into {dst}")
        return
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, rel in files():
            z.write(src, os.path.join("blinkreactor_live", rel))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
