"""F4 point-cloud renders (Mitsuba 3, PointRefer rend_point.py convention, copied from plausibility/mitsuba_tile.py).

Two steps, two environments:
  1) prep   (plots venv, needs espresso.data):  python render_pc.py prep
     -> _render/items.npz : normalized points + scalar GT for each panel, chosen view
  2) render (Mitsuba venv, PIL only):           OMP_NUM_THREADS=3 python render_pc.py render
     -> _render/<name>.png (cropped, white background)
Composition into the final figure is done in make_figs.py (fig4).

Scene (unchanged from mitsuba_tile.py): path tracer max_depth 4, sphere per point r=0.025, white roughplastic floor at
z=-0.5, rectangular area light at (-4,4,20) radiance 6, camera (3,3,3)->origin fov 25 up z; points normalized to
[-0.5,0.5] with LASO y-up -> z-up. Colour: scalar GT in [0,1] mapped grey(0.80) -> orange -> dark red.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RD = f"{HERE}/_render"; os.makedirs(RD, exist_ok=True)
RES = int(os.environ.get("RES", 400)); SPP = int(os.environ.get("SPP", 16))
# grey -> orange -> dark red (same stops are used for the matplotlib colorbar in make_figs.py)
CSTOPS = np.array([[0.80, 0.80, 0.80], [0.93, 0.56, 0.16], [0.50, 0.04, 0.04]])


def cmap(v):
    v = np.clip(np.asarray(v, float), 0, 1)[:, None]
    lo = CSTOPS[0] + (CSTOPS[1] - CSTOPS[0]) * np.clip(v * 2, 0, 1)
    hi = CSTOPS[1] + (CSTOPS[2] - CSTOPS[1]) * np.clip(v * 2 - 1, 0, 1)
    return np.where(v <= 0.5, lo, hi)


def std(P):
    P = P[:, [2, 0, 1]]; c = (P.max(0) + P.min(0)) / 2; return (P - c) / (P.max(0) - P.min(0)).max()


def prep():
    import pickle
    sys.path.insert(0, "/home/super/capstone/아포던스/src"); from espresso.data import pc_normalize
    ROOT = "/home/super/capstone/아포던스/data/LASO/LASO_dataset"
    anno = pickle.load(open(f"{ROOT}/anno_test.pkl", "rb")); objs = pickle.load(open(f"{ROOT}/objects_test.pkl", "rb"))
    scenes = pickle.load(open("/home/super/capstone/아포던스/runs_multi/test_scenes_intent_v2_s0.pkl", "rb"))
    items, meta = {}, []

    def best_view(P, g):
        # view 0 = camera (3,3,3); view 1 = object rotated 180 deg about z. Pick the side where the GT region faces the camera.
        Q = std(P); d = np.array([1., 1., 1.]) / np.sqrt(3); w = g / max(g.sum(), 1e-6)
        return 0 if (Q @ d * w).sum() >= (Q * np.array([-1, -1, 1]) @ d * w).sum() else 1

    def add(name, a, label, view=None):
        P = pc_normalize(np.asarray(objs[str(a["shape_id"])], np.float32)); g = np.asarray(a["mask"], np.float32)
        v = best_view(P, g) if view is None else view
        items[f"P_{name}"] = P; items[f"G_{name}"] = g
        meta.append(dict(name=name, label=label, cls=a["class"], aff=a["affordance"], shape=str(a["shape_id"]), view=int(v), npts=len(P)))
        return v

    # (a) case idx 2580: target mug-grasp + same-affordance GT of other categories (selection logic of viz_geom.py 3b_geomshare)
    S = scenes[2580]; a = anno[S["anno"]]; aff = a["affordance"]
    add("a_target", a, f"{a['class']} (held-out pair)")
    rng = np.random.default_rng(0); oth = sorted({b["class"] for b in anno if b["affordance"] == aff and b["class"] != a["class"]})
    keep = {"bag", "bottle", "earphone", "faucet", "knife"}       # requested training categories
    for oc in oth:
        L = [b for b in anno if b["affordance"] == aff and b["class"] == oc]; b = L[rng.integers(len(L))]  # same rng sequence as viz_geom
        if oc in keep: add(f"a_{oc}", b, oc)
    # (b) case idx 750 chair: GT support / sit / move of the same object, same view
    S = scenes[750]; a = anno[S["anno"]]; sid = str(a["shape_id"])
    same = {b["affordance"]: b for b in anno if str(b["shape_id"]) == sid}
    v = None
    for af in ["support", "sit", "move"]:
        v = add(f"b_{af}", same[af], af, view=v if v is not None else best_view(pc_normalize(np.asarray(objs[sid], np.float32)), np.asarray(same["support"]["mask"], np.float32)))
    np.savez_compressed(f"{RD}/items.npz", **items); json.dump(dict(meta=meta, all_grasp_classes=oth), open(f"{RD}/items.json", "w"), indent=1)
    print(json.dumps(meta, indent=1)); print("other grasp classes:", oth)


def render():
    import mitsuba as mi
    mi.set_variant(os.environ.get("MI_VAR", "scalar_rgb"))
    if hasattr(mi.Thread, "set_core_count"): mi.Thread.thread().set_core_count(3)
    from PIL import Image
    D = np.load(f"{RD}/items.npz"); M = json.load(open(f"{RD}/items.json"))["meta"]

    def scene(P, col, view):
        P = std(P)
        if view == 1: P = P * np.array([-1, -1, 1])
        P = P - np.array([0, 0, P[:, 2].min() + 0.5])
        d = {"type": "scene", "integrator": {"type": "path", "max_depth": 4},
             "sensor": {"type": "perspective", "fov": 25, "far_clip": 100, "near_clip": 0.1,
                        "to_world": mi.ScalarTransform4f().look_at(origin=[3, 3, 3], target=[0, 0, 0], up=[0, 0, 1]),
                        "sampler": {"type": "independent", "sample_count": SPP},
                        "film": {"type": "hdrfilm", "width": RES, "height": RES, "rfilter": {"type": "gaussian"}}},
             "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([0, 0, -0.5]) @ mi.ScalarTransform4f().scale([10, 10, 1]),
                       "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.05, "int_ior": 1.46,
                                "diffuse_reflectance": {"type": "rgb", "value": [1, 1, 1]}}},
             "light": {"type": "rectangle", "to_world": mi.ScalarTransform4f().look_at(origin=[-4, 4, 20], target=[0, 0, 0], up=[0, 0, 1]) @ mi.ScalarTransform4f().scale([10, 10, 1]),
                       "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [6, 6, 6]}}}}
        for i, (p, c) in enumerate(zip(P, col)):
            d[f"s{i}"] = {"type": "sphere", "center": p.tolist(), "radius": 0.025, "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": c.tolist()}}}
        return mi.load_dict(d)

    only = sys.argv[2:]
    for m in M:
        n = m["name"]
        if only and n not in only: continue
        img = np.asarray(mi.render(scene(D[f"P_{n}"], cmap(D[f"G_{n}"]), m["view"])))[..., :3]
        img = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(np.clip(img, 0, None), 1 / 2.4) - 0.055)
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        a = np.asarray(im).min(2) < 235; ys, xs = np.where(a)
        if len(xs): im = im.crop((max(xs.min() - 12, 0), max(ys.min() - 12, 0), min(xs.max() + 12, RES), min(ys.max() + 12, RES)))
        im.save(f"{RD}/{n}.png"); print(n, im.size, flush=True)


if __name__ == "__main__":
    {"prep": prep, "render": render}[sys.argv[1]]()
