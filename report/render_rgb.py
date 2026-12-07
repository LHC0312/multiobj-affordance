"""render_pc.render와 같은 Mitsuba 장면. items.npz에 RGB_<name>이 있으면 그 색을, 없으면 cmap(G_<name>)을 쓴다. usage: $M render_rgb.py RD"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_pc as RP
RD = sys.argv[1]; RES = int(os.environ.get("RES", 600)); SPP = int(os.environ.get("SPP", 32))
import mitsuba as mi
mi.set_variant("scalar_rgb"); from PIL import Image
D = np.load(f"{RD}/items.npz"); M = json.load(open(f"{RD}/items.json"))["meta"]
def scene(P, col, view):
    P = RP.std(P)
    if view == 1: P = P * np.array([-1, -1, 1])
    P = P - np.array([0, 0, P[:, 2].min() + 0.5])
    d = {"type": "scene", "integrator": {"type": "path", "max_depth": 4},
         "sensor": {"type": "perspective", "fov": 25, "far_clip": 100, "near_clip": 0.1,
                    "to_world": mi.ScalarTransform4f().look_at(origin=[3, 3, 3], target=[0, 0, 0], up=[0, 0, 1]),
                    "sampler": {"type": "independent", "sample_count": SPP},
                    "film": {"type": "hdrfilm", "width": RES, "height": RES, "rfilter": {"type": "gaussian"}}},
         "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f().translate([0, 0, -0.5]) @ mi.ScalarTransform4f().scale([10, 10, 1]),
                   "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.05, "int_ior": 1.46, "diffuse_reflectance": {"type": "rgb", "value": [1, 1, 1]}}},
         "light": {"type": "rectangle", "to_world": mi.ScalarTransform4f().look_at(origin=[-4, 4, 20], target=[0, 0, 0], up=[0, 0, 1]) @ mi.ScalarTransform4f().scale([10, 10, 1]),
                   "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [6, 6, 6]}}}}
    for i, (p, c) in enumerate(zip(P, col)):
        d[f"s{i}"] = {"type": "sphere", "center": p.tolist(), "radius": 0.025, "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": c.tolist()}}}
    return mi.load_dict(d)
for m in M:
    n = m["name"]; col = D[f"RGB_{n}"] if f"RGB_{n}" in D.files else RP.cmap(D[f"G_{n}"])
    img = np.asarray(mi.render(scene(D[f"P_{n}"], col, m["view"])))[..., :3]
    img = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(np.clip(img, 0, None), 1 / 2.4) - 0.055)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)); a = np.asarray(im).min(2) < 235; ys, xs = np.where(a)
    if len(xs): im = im.crop((max(xs.min() - 12, 0), max(ys.min() - 12, 0), min(xs.max() + 12, RES), min(ys.max() + 12, RES)))
    im.save(f"{RD}/{n}.png"); print(n, im.size, flush=True)
