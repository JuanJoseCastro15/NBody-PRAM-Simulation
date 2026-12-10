#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "escenarios.hpp"
#include "nbody.cuh"

using namespace nbody;

static double mediana(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// uso: speedup [N=1024] [d_stop=5] [max_pasos=3000] [repeticiones=1]
int main(int argc, char** argv) {
    const int   N      = (argc > 1) ? std::atoi(argv[1]) : 1024;
    const float d_stop = (argc > 2) ? (float)std::atof(argv[2]) : 5.0f;
    const int   maxp   = (argc > 3) ? std::atoi(argv[3]) : 3000;
    const int   reps   = (argc > 4) ? std::atoi(argv[4]) : 1;
    const int   check  = 10;
    const Params prm{1.0f, 0.01f, 0.01f};

    CUDA_CHECK(cudaFree(nullptr));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s | SMs=%d | N=%d | paro: distancia entre masas <= %.2f (tope %d pasos)\n\n",
                prop.name, prop.multiProcessorCount, N, d_stop, maxp);

    const State s0 = escenario_colision(N - 2);
    run_gpu_paro(s0, prm, 128, d_stop, check, check);  // calentamiento

    std::vector<double> t;
    Resultado r{};
    for (int k = 0; k < reps; ++k) { r = run_ram_paro(s0, prm, d_stop, maxp, check); t.push_back(r.ms); }
    if (!r.alcanzo) {
        std::fprintf(stderr, "La condición de paro NO se alcanzó en %d pasos. "
                             "Aumenta d_stop o el tope de pasos.\n", maxp);
        return 1;
    }
    const double t_ram = mediana(t);
    const int pasos_ram = r.pasos;
    std::printf("RAM: %d pasos, %.1f ms\n\n", pasos_ram, t_ram);

    std::FILE* f = std::fopen("results/speedup.csv", "w");
    std::fprintf(f, "tipo,N,p,pasos,ms\n");
    std::fprintf(f, "RAM,%d,1,%d,%.3f\n", N, pasos_ram, t_ram);

    std::printf("%8s %8s %12s %12s\n", "p", "pasos", "GPU [ms]", "T_RAM/T_p");
    for (int ph = 1; ph <= 4 * N; ph *= 2) {
        t.clear();
        for (int k = 0; k < reps; ++k) { r = run_gpu_paro(s0, prm, ph, d_stop, maxp, check); t.push_back(r.ms); }
        const double tg = mediana(t);
        std::fprintf(f, "GPU,%d,%d,%d,%.3f\n", N, ph, r.pasos, tg);
        std::printf("%8d %8d %12.2f %12.3f%s\n", ph, r.pasos, tg, t_ram / tg,
                    (r.pasos != pasos_ram) ? "   <-- pasos distintos a RAM" : "");
        std::fflush(stdout);
    }
    std::fclose(f);
    std::printf("\nDatos guardados en speedup.csv\n");
    return 0;
}