# NBody-PRAM-Simulation

[![CI](https://github.com/JuanJoseCastro15/NBody-PRAM-Simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/JuanJoseCastro15/NBody-PRAM-Simulation/actions/workflows/ci.yml)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)

> *N-body gravitational simulation: a CUDA All-Pairs kernel with shared-memory tiling, analyzed with the PRAM model and compared against a CPU Barnes–Hut implementation.*

Simulación gravitacional de N cuerpos (dos masas dominantes y estrellas a su alrededor) con un kernel CUDA de interacción directa **All-Pairs** y teselado en memoria compartida. El proyecto responde a una pregunta de análisis de algoritmos:

> **¿Qué tan bien predice el modelo PRAM (trabajo, profundidad y principio de Brent) el rendimiento real de un kernel All-Pairs en una GPU, y a partir de qué tamaño N conviene un algoritmo de menor orden asintótico ejecutado en CPU?**

Incluye el análisis teórico con demostración de correctitud, la implementación, pruebas automáticas, experimentos reproducibles y un [artículo](paper/) en formato ACM.

## Resultados principales

Medidos en una NVIDIA GeForce RTX 4050 Laptop (20 SM), CUDA 13.3, Ubuntu 26.04 sobre WSL2.

| Resultado | Valor |
|---|---|
| Trabajo y profundidad (teórico) | W = Θ(N²), D = Θ(N), T_p = Θ(N²/p + N) |
| GPU contra All-Pairs secuencial, N = 2048, p = N | **72×** más rápida (el speedup se aplana en p ≈ N, como predice Brent) |
| GPU completa contra Barnes–Hut en CPU | ventaja máxima de **69× a 93×** (según la corrida) en N = 8192; **13.8×** en N = 131 072 |
| Con p procesadores fijos, Barnes–Hut supera al All-Pairs desde | N ≈ 1.3×10³ (p = 32), 1.9×10⁴ (p = 128), 1.4×10⁵ (p = 512, extrapolado) |
| Error de Barnes–Hut (θ = 0.5) | rms ≤ 0.73 % respecto al All-Pairs exacto |
| GPU contra RAM (verificación) | diferencia relativa ≤ 3×10⁻⁷ en 32 bits |

**Lo que el modelo no captura:** con un solo hilo, la GPU es ~70 veces más lenta que un hilo de CPU, y T₁/T_p llega a 3.8·p. Eso supera el máximo teórico min(p, N), porque un hilo aislado no oculta la latencia de memoria y el costo por operación no es unitario.

![Speedup contra el número de procesadores](docs/img/speedup.png)

*Speedup contra p (N = 2048, 190 pasos). Se aplana en p ≈ N.*

![All-Pairs en GPU contra Barnes–Hut en CPU](docs/img/cruce.png)

*Izquierda: tiempo por paso. Centro: ventaja de la GPU sobre Barnes–Hut. Derecha: error de Barnes–Hut.*

![Cruce con p fijo](docs/img/cruce_p.png)

*Con p limitado, Barnes–Hut termina ganando; el cruce se desplaza a la derecha al aumentar p.*

## El algoritmo

Un hilo por cuerpo. Los hilos se agrupan en bloques de B = 128, y cada bloque recorre las ⌈N/B⌉ teselas del arreglo de cuerpos:

1. **Carga:** los B hilos copian cooperativamente B cuerpos a memoria compartida.
2. **Acumulación:** tras una barrera, cada hilo suma la aceleración de esos B cuerpos.
3. **Integración:** al terminar las teselas, cada hilo escribe su nuevo estado en un búfer de **salida** distinto del de entrada (doble búfer).

Dos detalles de diseño que corrigieron errores de una primera versión: todos los hilos del bloque participan en la carga y las barreras, y el doble búfer evita una condición de carrera entre bloques. El análisis completo, con lemas, teorema de correctitud y complejidad, está en el [artículo](paper/).

## Estructura del repositorio

```
.
├── include/        núcleo en CPU (nbody_core.hpp), kernels CUDA (nbody_gpu.cuh), Barnes–Hut y escenarios
├── test/           pruebas automáticas (ctest)
├── benchmarks/     experimentos de rendimiento (speedup, cruce con Barnes–Hut)
├── src/            animación en vivo (stream.cu + visor.py) y scripts de gráficas
├── tools/          generador de datos
├── dataset/        muestra pequeña del escenario (CSV)
├── results/        datos de los experimentos (CSV)
├── docs/img/       figuras
├── paper/          artículo (LaTeX, plantilla ACM TALG)
└── .github/workflows/ci.yml
```

## Requisitos

- CMake ≥ 3.24 y un compilador C++17.
- **Opcional:** CUDA Toolkit y una GPU NVIDIA (para los kernels, los experimentos y la animación). Sin CUDA se compilan y prueban solo las partes de CPU.
- Python 3 con `numpy`, `pandas` y `matplotlib` para las gráficas y la animación: `pip install -r requirements.txt`.
- En Windows se usa WSL2 con el driver NVIDIA de Windows. Probado con Ubuntu 26.04, GCC 15.2 y CUDA 13.3.

## Compilar y probar

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

| Prueba | Qué verifica | Necesita GPU |
|---|---|---|
| `ram_fisica` | ejemplo numérico del artículo en cada eje, conservación del momento, lema del relleno neutro | No |
| `barnes_hut` | θ = 0 coincide con el exacto, error acotado, menor θ implica menor error, cuerpos coincidentes | No |
| `verificacion_gpu` | kernel con teselado y kernel con p procesadores explícitos contra el algoritmo RAM, incluidos tamaños en la frontera de bloque | Sí |

## Ejecutar

```bash
python src/visor.py --n 3000        # animación en vivo 2D (requiere build/stream)
./build/generar_dataset 64 dataset/datos_colision_prueba.csv   # exporta el escenario a CSV
```

La animación muestra los cuerpos, la estela de las dos masas dominantes, el paso de simulación y el tiempo de GPU por paso. El tiempo de GPU es solo el del kernel.

## Reproducir los experimentos

Desde la raíz del repositorio, después de compilar:

| Experimento | Comando | Resultado | Figura |
|---|---|---|---|
| Speedup contra p | `./build/speedup 2048 5 3000 3` | `speedup.csv` | `python src/graficar_speedup.py` |
| GPU, RAM y Barnes–Hut | `./build/cruce 10 0.5 131072 3` | `cruce.csv` | `python src/graficar_cruce.py` |
| Cruce con p fijo | `./build/cruce_p 2 0.5 131072 1` | `cruce_p.csv` | `python src/graficar_cruce_p.py` |

Los programas escriben sus CSV en la carpeta `results/` y los scripts guardan las figuras en `docs/img/`. Las corridas completas tardan varios minutos.

## Limitaciones

- **Mediciones:** corridas con 1 a 3 repeticiones y sin intervalos de variabilidad. Entre dos corridas independientes de la GPU completa hubo diferencias de hasta ≈33 % en el tiempo. No se registró si la laptop estaba conectada a la corriente.
- **Datos:** un único escenario sintético con semilla fija; no se usó un conjunto de datos público.
- **Barnes–Hut:** implementación de un solo hilo de CPU y un único θ; es aproximado, mientras que el All-Pairs es exacto. Una versión paralela movería el cruce hacia N menores.
- **Teselado:** no se implementó una versión sin teselado, así que la reducción de lecturas globales en un factor B es teórica y no está medida.
- **Física:** mecánica newtoniana con suavizado e integrador de Euler semi-implícito; las masas dominantes **no** son agujeros negros reales (no hay relatividad general).
- **CI:** los servidores de GitHub no tienen GPU, así que el CI solo compila y prueba la parte de CPU. Los kernels CUDA se verifican localmente con `ctest`.

## Artículo

Castro Guerrero, J. J. y Flores, A. A. *NBody-PRAM-Simulation: Análisis Teórico y Evaluación Experimental de un Algoritmo All-Pairs con Teselado bajo el Modelo PRAM.* Código fuente en [`paper/`](paper/).

## Autores y licencia

Juan José de Jesús Castro Guerrero y Adrian Abraham Flores, CETYS Universidad, Tijuana. Proyecto de la materia de Análisis de algoritmos. Licencia [MIT](LICENSE).
