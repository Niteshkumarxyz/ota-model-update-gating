"""Figure 1: release pipeline (schematic), drawn at the final width of 119 mm (4.685 in) with 8 pt Arial-metric text."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
W = 119 / 25.4
H = 3.75
XU, YU = 100.0, 100.0 * H / W            # one x unit = one y unit on paper
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, XU); ax.set_ylim(0, YU); ax.axis("off")


def box(x, y, w, h, title, body, fc="#F2F2F2", ec="#4D4D4D"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8, fontweight="bold", linespacing=1.15)
    ax.text(x + w / 2, y + h - (8.6 if "\n" in title else 5.4), body, ha="center", va="top", fontsize=8, linespacing=1.25)


def arrow(p, q, color="#333333", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color, linestyle=ls, shrinkA=0, shrinkB=0))


def label(x, y, s, color="#333333", ha="center", va="bottom"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=8, color=color, linespacing=1.15)


# row labels
for y0, lab in ((64, "Cloud"), (37.5, "Fleet"), (11, "Vehicle")):
    ax.text(1.8, y0, lab, rotation=90, ha="center", va="center", fontsize=8, color="#555555", fontweight="bold")

# cloud row
box(5, 51, 16, 27, "Federated\ntraining", "local SGD\non vehicles,\nfederated\naveraging")
box(34, 51, 35, 27, "Release gate", "candidate vs. released\nmodel on gate set V:\nclean, critical, 5 scenarios,\nOOD (AUROC); a check fails\nif drop > δ and p < 0.05",
    fc="#E3EEF8", ec="#2B5C8A")
box(81, 51, 16.5, 27, "Evidence\nand signing", "per-check\ndrop, p, n;\nSHA-256 and\nHMAC")
# fleet row
box(34, 29, 35, 15, "Staged rollout", "1% → 10% → 50% → 100%;\nroll back if disagreement > τ")
# vehicle row
ax.add_patch(FancyBboxPatch((5, 1), 92.5, 20.5, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#EEF5EC", ec="#3C7A3C", lw=0.8))
ax.text(51.25, 20.6, "On-device update agent (ESP32-S3)", ha="center", va="top", fontsize=8, fontweight="bold")
steps = ["verify\nHMAC", "skip if\ngate\nrejected", "anti-\nrollback\ncheck", "A/B\ndownload,\nSHA-256", "accept-\nance test,\n160 images",
         "commit\nor roll\nback"]
w, gap = 13.6, 1.85; x0 = 6.5
for i, s in enumerate(steps):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 2.4), w, 13.0, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec="#3C7A3C", lw=0.7))
    ax.text(x + w / 2, 8.9, s, ha="center", va="center", fontsize=8, linespacing=1.15)
    if i < len(steps) - 1:
        arrow((x + w + 0.25, 8.9), (x + w + gap - 0.25, 8.9))

# flows
arrow((21.4, 66), (33.6, 66)); label(27.5, 67, "candidate\nevery 5\nrounds")
arrow((69.4, 66), (80.6, 66)); label(75, 67, "approved")
arrow((46, 50.6), (30, 41), color="#A33333", ls="--"); label(19.5, 40.5, "rejected:\nnot released", color="#A33333")
arrow((89, 50.6), (69.4, 39)); label(87.5, 38.5, "signed\nrelease")
arrow((52, 28.6), (52, 22.1)); label(53.2, 24.6, "release list", ha="left", va="center")
arrow((11.5, 22.1), (11.5, 50.6)); label(13, 32.5, "local\nupdates", ha="left", va="center")

fig.savefig("figures/Fig1.pdf"); fig.savefig("figures/Fig1.png", dpi=300)
print("saved")
