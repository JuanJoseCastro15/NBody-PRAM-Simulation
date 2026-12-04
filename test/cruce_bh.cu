#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "barnes_hut.hpp"
#include "escenarios.hpp"
#include "nbody.cuh"

using namespace nbody;
using Reloj = std::chrono::steady_clock;

static double mediana(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double ms_desde(Reloj::time_point t0) {
    return std::chrono::duration<double, std::milli>(Reloj::now() - t0).count();
}

// Error relativo del cambio de velocidad en un paso (BH vs referencia exacta de la GPU)
static void error_bh(const State& s0, const State& ref, const State& bh, double& rms, double& mx) {
    double suma = 0; mx = 0; long cuenta = 0;
    for (int i = 0; i < s0.n; ++i) {
        const double ex = ref.vx[i] - s0.vx[i], ey = ref.vy[i] - s0.vy[i], ez = ref.vz[i] - s0.vz[i];
        const double bx = bh.vx[i] - s0.vx[i],  by = bh.vy[i] - s0.vy[i],  bz = bh.vz[i] - s0.vz[i];
        const double den = std::sqrt(ex*ex + ey*ey + ez*ez);
        if (den < 1e-12) continue;
        const double e = std::sqrt((bx-ex)*(bx-ex) + (by-ey)*(by-ey) + (bz-ez)*(bz-ez)) / den;
        suma += e * e; mx = std::max(mx, e); ++cuenta;
    }
    rms = cuenta ? std::sqrt(suma / cuenta) : 0.0;
}

// uso: cruce [pasos=10] [theta=0.5] [N_max=131072] [repeticiones=3]
int main(int argc, char** argv) {
    const int   pasos = (argc > 1) ? std::atoi(argv[1]) : 10;
    const float theta = (argc > 2) ? (float)std::atof(argv[2]) : 0.5f;
    const int   nmax  = (argc > 3) ? std::atoi(argv[3]) : 131072;
    const int   reps  = (argc > 4) ? std::atoi(argv[4]) : 3;
    const int   ram_max = 8192;  // el All-Pairs en CPU solo se mide hasta aquí
    const Params prm{1.0f, 0.01f, 0.01f};

    CUDA_CHECK(cudaFree(nullptr));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s | SMs=%d | pasos=%d | theta=%.2f | reps=%d\n", prop.name,
                prop.multiProcessorCount, pasos, theta, reps);
    std::printf("Speedup = T_BH(CPU) / T_AllPairs(GPU); >1 gana la GPU, <1 gana Barnes-Hut\n\n");
    std::printf("%8s %11s %11s %11s %9s %9s %9s\n", "N", "GPU[ms/p]", "BH[ms/p]", "RAM[ms/p]",
                "speedup", "err_rms%", "err_max%");

    std::FILE* f = std::fopen("cruce.csv", "w");
    std::fprintf(f, "N,gpu_ms,bh_ms,ram_ms,err_rms,err_max,pasos,theta\n");

    std::vector<double> ns, sp;
    for (int N = 256; N <= nmax; N *= 2) {
        const State s0 = escenario_colision(N - 2);

        // --- GPU All-Pairs (tiempo de kernels, sin copias) ---
        State r; float ms;
        run_gpu(s0, prm, 2, r, ms);  // calentamiento
        std::vector<double> tg;
        for (int k = 0; k < reps; ++k) { run_gpu(s0, prm, pasos, r, ms); tg.push_back(ms); }
        const double gpu_ms = mediana(tg) / pasos;

        // --- Barnes-Hut en CPU (incluye construir el árbol en cada paso) ---
        BarnesHut bh(theta);
        std::vector<double> tb;
        for (int k = 0; k < reps; ++k) {
            State a = s0, b = s0;
            const auto t0 = Reloj::now();
            for (int s = 0; s < pasos; ++s) { bh.step(a, b, prm); std::swap(a, b); }
            tb.push_back(ms_desde(t0));
        }
        const double bh_ms = mediana(tb) / pasos;

        // --- All-Pairs secuencial (RAM), solo para N pequeño ---
        double ram_ms = -1.0;
        if (N <= ram_max) {
            State a = s0, b = s0;
            const auto t0 = Reloj::now();
            for (int s = 0; s < pasos; ++s) { step_ram(a, b, prm); std::swap(a, b); }
            ram_ms = ms_desde(t0) / pasos;
        }

        // --- Error de BH en un paso, contra la GPU como referencia exacta ---
        State ref, a1 = s0, b1 = s0;
        run_gpu(s0, prm, 1, ref, ms);
        bh.step(a1, b1, prm);
        double rms, mx;
        error_bh(s0, ref, b1, rms, mx);

        const double s = bh_ms / gpu_ms;
        ns.push_back(N); sp.push_back(s);
        std::fprintf(f, "%d,%.5f,%.5f,%.5f,%.6e,%.6e,%d,%.3f\n", N, gpu_ms, bh_ms, ram_ms, rms, mx, pasos, theta);
        std::printf("%8d %11.4f %11.4f %11.4f %9.3f %9.4f %9.3f\n", N, gpu_ms, bh_ms, ram_ms, s, 100 * rms, 100 * mx);
        std::fflush(stdout);
    }
    std::fclose(f);

    // Estimación del cruce (interpolación en log N)
    bool cruce = false;
    for (size_t k = 1; k < ns.size(); ++k) {
        if (sp[k - 1] >= 1.0 && sp[k] < 1.0) {
            const double a = std::log(sp[k - 1]), b = std::log(sp[k]);
            const double lnN = std::log(ns[k - 1]) + a / (a - b) * (std::log(ns[k]) - std::log(ns[k - 1]));
            std::printf("\nCruce estimado: N* ~ %.0f (entre N=%.0f y N=%.0f)\n", std::exp(lnN), ns[k - 1], ns[k]);
            cruce = true;
            break;
        }
    }
    if (!cruce) {
        if (sp.front() < 1.0) std::printf("\nBarnes-Hut ya es más rápido desde el primer N probado.\n");
        else std::printf("\nNo hubo cruce hasta N=%d: aumenta N_max.\n", nmax);
    }
    std::printf("Datos guardados en cruce.csv\n");
    return 0;
}