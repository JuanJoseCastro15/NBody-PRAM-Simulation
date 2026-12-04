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

// uso: cruce_p [pasos=2] [theta=0.5] [N_max=131072] [repeticiones=1]
int main(int argc, char** argv) {
    const int   pasos = (argc > 1) ? std::atoi(argv[1]) : 2;
    const float theta = (argc > 2) ? (float)std::atof(argv[2]) : 0.5f;
    const int   nmax  = (argc > 3) ? std::atoi(argv[3]) : 131072;
    const int   reps  = (argc > 4) ? std::atoi(argv[4]) : 1;
    const std::vector<int> cols = {32, 128, 512, 0};  // procesadores p; 0 = GPU completa
    const Params prm{1.0f, 0.01f, 0.01f};

    CUDA_CHECK(cudaFree(nullptr));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s | SMs=%d | pasos=%d | theta=%.2f | reps=%d\n", prop.name,
                prop.multiProcessorCount, pasos, theta, reps);
    std::printf("speedup = T_BH(CPU) / T_AllPairs(GPU con p procesadores); >1 gana la GPU\n\n");
    std::printf("%8s %10s", "N", "BH[ms/p]");
    for (int c : cols) {
        char et[24];
        if (c) std::snprintf(et, sizeof et, "S(p=%d)", c); else std::snprintf(et, sizeof et, "S(full)");
        std::printf(" %9s", et);
    }
    std::printf("\n");

    {   // calentamiento
        const State w = escenario_colision(1022);
        State r; float ms;
        tiempo_gpu_p(w, prm, 128, 2);
        run_gpu(w, prm, 2, r, ms);
    }

    std::FILE* f = std::fopen("cruce_p.csv", "w");
    std::fprintf(f, "p,N,gpu_ms,bh_ms,pasos\n");
    std::vector<double> Ns;
    std::vector<std::vector<double>> sp(cols.size());

    for (int N = 1024; N <= nmax; N *= 2) {
        const State s0 = escenario_colision(N - 2);
        BarnesHut bh(theta);
        std::vector<double> tb;
        for (int k = 0; k < reps; ++k) {
            State a = s0, b = s0;
            const auto t0 = Reloj::now();
            for (int s = 0; s < pasos; ++s) { bh.step(a, b, prm); std::swap(a, b); }
            tb.push_back(std::chrono::duration<double, std::milli>(Reloj::now() - t0).count());
        }
        const double bh_ms = mediana(tb) / pasos;

        Ns.push_back(N);
        std::printf("%8d %10.3f", N, bh_ms);
        for (size_t c = 0; c < cols.size(); ++c) {
            std::vector<double> tg;
            for (int k = 0; k < reps; ++k) {
                if (cols[c] == 0) { State r; float ms; run_gpu(s0, prm, pasos, r, ms); tg.push_back(ms); }
                else tg.push_back(tiempo_gpu_p(s0, prm, cols[c], pasos));
            }
            const double g = mediana(tg) / pasos;
            sp[c].push_back(bh_ms / g);
            std::fprintf(f, "%d,%d,%.5f,%.5f,%d\n", cols[c], N, g, bh_ms, pasos);
            std::printf(" %9.3f", bh_ms / g);
        }
        std::printf("\n");
        std::fflush(f);
        std::fflush(stdout);
    }
    std::fclose(f);

    std::printf("\n");
    for (size_t c = 0; c < cols.size(); ++c) {
        const char* et = cols[c] ? "" : " (GPU completa)";
        if (sp[c].front() < 1.0) {
            std::printf("p=%d%s: Barnes-Hut ya gana desde N=%.0f\n", cols[c], et, Ns.front());
            continue;
        }
        bool hay = false;
        for (size_t k = 1; k < Ns.size() && !hay; ++k) {
            if (sp[c][k - 1] >= 1.0 && sp[c][k] < 1.0) {
                const double a = std::log(sp[c][k - 1]), b = std::log(sp[c][k]);
                const double lnN = std::log(Ns[k - 1]) + a / (a - b) * (std::log(Ns[k]) - std::log(Ns[k - 1]));
                std::printf("p=%d%s: cruce estimado N* ~ %.0f\n", cols[c], et, std::exp(lnN));
                hay = true;
            }
        }
        if (!hay) std::printf("p=%d%s: sin cruce hasta N=%d\n", cols[c], et, nmax);
    }
    std::printf("Datos guardados en cruce_p.csv\n");
    return 0;
}