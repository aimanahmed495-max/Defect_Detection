"""Build image-level splits (before tiling) for the AITEX case study.
Writes splits/kfold3.json, splits/holdout.json, splits/lofo.json and prints a summary.
Image id = path relative to archive/. Defective images of unselected classes are excluded.
"""
import glob, json, os, random, re, collections
SEED = 42
CLASSES = {19:"fuzzy_ball", 30:"nep", 10:"broken_pick", 22:"cut_selvage", 2:"broken_end"}
DROP = {"Defect_images/0100_025_08.png", "NODefect_images/2608691-202020u/0018_00_01.png"}  # no mask / malformed duplicate
root = "archive"
items = []
for p in sorted(glob.glob(f"{root}/Defect_images/*.png")) + sorted(glob.glob(f"{root}/NODefect_images/*/*.png")):
    rel = os.path.relpath(p, root)
    if rel in DROP: continue
    m = re.match(r"(\d+)_(\d+)_(\d+)\.png", os.path.basename(p))
    code, fab = int(m[2]), int(m[3])
    if code != 0 and code not in CLASSES: continue
    items.append(dict(id=rel, code=code, fabric=fab, key=f"c{code:03d}" if code else f"nodef_f{fab:02d}"))
print(len(items), "images:", sum(i["code"] > 0 for i in items), "defective,", sum(i["code"] == 0 for i in items), "defect-free")

def deal(subset, n, rng):
    """Stratified round-robin: returns n lists."""
    groups = collections.defaultdict(list)
    for it in subset: groups[it["key"]].append(it)
    out, k = [[] for _ in range(n)], 0
    for key in sorted(groups):
        g = groups[key]; rng.shuffle(g)
        for it in g: out[k % n].append(it); k += 1
    return out

def train_val(subset, rng, frac=0.15):
    v, t = [], []
    groups = collections.defaultdict(list)
    for it in subset: groups[it["key"]].append(it)
    for key in sorted(groups):
        g = groups[key]; rng.shuffle(g)
        nv = max(1, round(len(g) * frac)) if len(g) >= 4 else 0
        v += g[:nv]; t += g[nv:]
    return t, v

ids = lambda L: sorted(i["id"] for i in L)
def summarize(name, tr, va, te):
    c = lambda L: dict(sorted(collections.Counter(i["code"] for i in L).items()))
    print(f"{name:14s} train {len(tr):3d} val {len(va):3d} test {len(te):3d} | test per code {c(te)}")

rng = random.Random(SEED)
# 1) stratified 3-fold
folds = deal(items, 3, rng); out = []
for i in range(3):
    te = folds[i]; rest = [x for j in range(3) if j != i for x in folds[j]]
    tr, va = train_val(rest, rng)
    out.append(dict(fold=i, train=ids(tr), val=ids(va), test=ids(te))); summarize(f"kfold3 fold{i}", tr, va, te)
json.dump(out, open("splits/kfold3.json", "w"), indent=1)

# 2) fixed holdout (~15% test)
hold = deal(items, 7, random.Random(SEED + 1))[0]   # ~1/7
hs = set(i["id"] for i in hold); rest = [i for i in items if i["id"] not in hs]
tr, va = train_val(rest, random.Random(SEED + 2))
json.dump(dict(train=ids(tr), val=ids(va), test=ids(hold)), open("splits/holdout.json", "w"), indent=1)
summarize("holdout", tr, va, hold)

# 3) leave-one-fabric-out (every fabric that has at least one defective image)
lofo = []
for f in sorted({i["fabric"] for i in items if i["code"]}):
    te = [i for i in items if i["fabric"] == f]; rest = [i for i in items if i["fabric"] != f]
    tr, va = train_val(rest, random.Random(SEED + 3))
    seen = sorted({i["code"] for i in tr if i["code"]}); testc = sorted({i["code"] for i in te if i["code"]})
    lofo.append(dict(fabric=f, train=ids(tr), val=ids(va), test=ids(te), train_classes=seen, test_classes=testc,
                     evaluable_classes=sorted(set(seen) & set(testc))))
    print(f"lofo fabric {f:02d}  test {len(te):3d} imgs  test classes {testc}  evaluable {sorted(set(seen)&set(testc))}")
json.dump(lofo, open("splits/lofo.json", "w"), indent=1)
