import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv("cruce.csv")
N = d.N.values.astype(float)
sp = d.bh_ms.values / d.gpu_ms.values  # T_BH(CPU) / T_AllPairs(GPU)

cruce = None
for k in range(1, len(N)):
    if sp[k - 1] >= 1 > sp[k]:
        a, b = np.log(sp[k - 1]), np.log(sp[k])
        cruce = float(np.exp(np.log(N[k - 1]) + a / (a - b) * (np.log(N[k]) - np.log(N[k - 1]))))
        break

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

# (a) tiempo por paso
ax[0].loglog(N, d.gpu_ms, "o-", label="All-Pairs GPU (PRAM)")
ax[0].loglog(N, d.bh_ms, "s-", label="Barnes–Hut CPU")
r = d[d.ram_ms > 0]
ax[0].loglog(r.N, r.ram_ms, "^-", label="All-Pairs CPU (RAM)")
ax[0].loglog(N, d.gpu_ms.iloc[-1] * (N / N[-1]) ** 2, "k:", lw=1, label=r"$\propto N^2$")
ax[0].loglog(N, d.bh_ms.iloc[-1] * (N * np.log(N)) / (N[-1] * np.log(N[-1])), "k--", lw=1,
             label=r"$\propto N\log N$")
ax[0].set_xlabel("N (cuerpos)"); ax[0].set_ylabel("tiempo por paso [ms]")
ax[0].set_title("Tiempo por paso"); ax[0].grid(True, which="both", alpha=0.3); ax[0].legend(fontsize=8)

# (b) speedup
ax[1].semilogx(N, sp, "o-")
ax[1].axhline(1, color="red", ls="--", label="speedup = 1")
if cruce:
    ax[1].axvline(cruce, color="gray", ls=":", label=f"cruce N* ≈ {cruce:,.0f}")
ax[1].set_xlabel("N (cuerpos)"); ax[1].set_ylabel(r"$T_{BH}/T_{AllPairs,GPU}$")
ax[1].set_title("Speedup de la GPU sobre Barnes–Hut (CPU)")
ax[1].grid(True, which="both", alpha=0.3); ax[1].legend()

# (c) error de Barnes-Hut
ax[2].loglog(N, 100 * d.err_rms, "o-", label="error rms")
ax[2].loglog(N, 100 * d.err_max, "s-", label="error máximo")
ax[2].set_xlabel("N (cuerpos)"); ax[2].set_ylabel("error relativo de Δv [%]")
ax[2].set_title(f"Error de Barnes–Hut (θ = {d.theta.iloc[0]:.2f})")
ax[2].grid(True, which="both", alpha=0.3); ax[2].legend()

fig.tight_layout()
fig.savefig("cruce.png", dpi=150, bbox_inches="tight")
print("Guardado: cruce.png" + (f" | cruce estimado N* ≈ {cruce:,.0f}" if cruce else ""))