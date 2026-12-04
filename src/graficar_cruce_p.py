import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("cruce_p.csv")
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))

for p, g in d.groupby("p"):
    g = g.sort_values("N")
    etiqueta = "GPU completa" if p == 0 else f"p = {p}"
    ax[0].loglog(g.N, g.gpu_ms, "o-", label=f"All-Pairs GPU, {etiqueta}")
    ax[1].loglog(g.N, g.bh_ms / g.gpu_ms, "o-", label=etiqueta)

bh = d[d.p == d.p.iloc[0]].sort_values("N")
ax[0].loglog(bh.N, bh.bh_ms, "ks--", label="Barnes–Hut (CPU)")
ax[0].set_xlabel("N (cuerpos)"); ax[0].set_ylabel("tiempo por paso [ms]")
ax[0].set_title("Tiempo por paso"); ax[0].grid(True, which="both", alpha=0.3); ax[0].legend(fontsize=8)

ax[1].axhline(1, color="red", ls="--", label="speedup = 1 (cruce)")
ax[1].set_xlabel("N (cuerpos)"); ax[1].set_ylabel(r"$T_{BH}/T_{AllPairs,GPU}$")
ax[1].set_title("Speedup de All-Pairs (p procesadores) sobre Barnes–Hut")
ax[1].grid(True, which="both", alpha=0.3); ax[1].legend(fontsize=8)

fig.tight_layout()
fig.savefig("cruce_p.png", dpi=150, bbox_inches="tight")
print("Guardado: cruce_p.png")