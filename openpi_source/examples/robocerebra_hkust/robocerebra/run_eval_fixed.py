
import libero
from pathlib import Path

root = Path(libero.__file__).resolve().parent
cands = [root / "assets", root / "libero" / "assets"]  # 重点就是第二个

print("libero.__file__ =", libero.__file__)
print("root =", root)

assets = None
for c in cands:
    print("check:", c, "exists =", c.exists())
    if c.exists():
        assets = c

if assets is None:
    print("❌ 没找到 assets，可能这个 pip 包没把资源打包进来（只装了代码）。")
else:
    print("✅ assets =", assets)
    xmls = list(assets.rglob("*.xml"))
    print("xml count =", len(xmls))
    for p in xmls[:30]:
        print(" -", p)
