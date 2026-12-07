"""Matplotlib renderings of predicted vs. GT affordance heatmaps (intermediate results)."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def render_samples(xyz_list, gt_list, pred_list, titles, path, max_pts=6000):
    n = len(xyz_list)
    fig = plt.figure(figsize=(6.4, 3.0 * n), dpi=90)
    for i, (xyz, gt, pr, title) in enumerate(zip(xyz_list, gt_list, pred_list, titles)):
        if len(xyz) > max_pts:
            sel = np.random.RandomState(0).choice(len(xyz), max_pts, replace=False)
            xyz, gt, pr = xyz[sel], gt[sel], pr[sel]
        for j, (v, name) in enumerate([(gt, "GT"), (pr, "Pred")]):
            ax = fig.add_subplot(n, 2, 2 * i + j + 1, projection="3d")
            ax.scatter(xyz[:, 0], xyz[:, 2], xyz[:, 1], c=v, cmap="turbo", vmin=0, vmax=1, s=1.5 if len(xyz) > 4000 else 4,
                       linewidths=0)
            ax.view_init(elev=20, azim=-60)
            ax.set_axis_off()
            r = np.abs(xyz).max()
            ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
            if j == 0:
                ax.set_title("\n".join(textwrap.wrap(title, 42)), fontsize=7, loc="left")
            else:
                ax.set_title(name, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
