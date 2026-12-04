import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv("speedup.csv")
ram = d[d.tipo == "RAM"].iloc[0]
g = d[d.tipo == "GPU"].sort_values("p")
N = int(ram.N)

p = g.p.values
s_ram = ram.ms / g.ms.values              # contra CPU secuencial (RAM)
s_self = g.ms.values[0] / g.ms.values     # T_1 / T_p (misma GPU, p = 1)
teorico = np.minimum(p, N)                # Theta(min{p, N})

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(p, s_self, "o-", label="$T_1/T_p$ (GPU, base p=1)")
ax.plot(p, s_ram, "s-", label="$T_{RAM}/T_p$ (CPU secuencial)")
ax.plot(p, teorico, "k--", label="teórico: min(p, N)")
ax.axvline(N, color="gray", ls=":", label=f"p = N = {N}")
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xlabel("procesadores p (hilos concurrentes)")
ax.set_ylabel("speedup")
ax.set_title(f"Speedup hasta la condición de paro (N = {N}, {int(ram.pasos)} pasos)")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig("speedup.png", dpi=150, bbox_inches="tight")
print("Guardado: speedup.png")