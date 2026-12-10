// Verificación del kernel CUDA contra el algoritmo RAM. Requiere una GPU NVIDIA.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "escenarios.hpp"
#include "nbody.cuh"

using namespace nbody;

static float max_diff(const State& a, const State& b, float& escala) {
    float d = 0.f;
    escala = 0.f;
    for (int i = 0; i < a.n; ++i) {
        const float va[6] = {a.x[i], a.y[i], a.z[i], a.vx[i], a.vy[i], a.vz[i]};
        const float vb[6] = {b.x[i], b.y[i], b.z[i], b.vx[i], b.vy[i], b.vz[i]};
        for (int k = 0; k < 6; ++k) {
            d = std::max(d, std::fabs(va[k] - vb[k]));
            escala = std::max(escala, std::fabs(va[k]));
        }
    }
    return d;
}

static State en_ram(const State& init, const Params& p, int pasos) {
    State a = init, b = init;
    for (int s = 0; s < pasos; ++s) {
        step_ram(a, b, p);
        std::swap(a, b);
    }
    return a;
}

// Ejecuta el kernel con p_hilos procesadores explícitos y devuelve el estado final
static void en_gpu_con_p(const State& init, const Params& p, int p_hilos, int pasos, State& res) {
    const int n = init.n;
    DevBuf a = dev_alloc(n), b = dev_alloc(n);
    float* dm;
    CUDA_CHECK(cudaMalloc(&dm, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dm, init.m.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    dev_upload(a, init);

    const int bs = std::min(p_hilos, B);
    const int bloques = (p_hilos + bs - 1) / bs;
    const int P = bloques * bs;
    const int rondas = (n + P - 1) / P;
    for (int s = 0; s < pasos; ++s) {
        kernel_allpairs_p<<<bloques, bs>>>(a, b, dm, n, p, rondas);
        std::swap(a, b);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    res = init;  // copia las masas
    dev_download(a, res);

    CUDA_CHECK(cudaFree(dm));
    dev_free(a);
    dev_free(b);
}

static bool comparar(const char* etiqueta, const State& ref, const State& gpu) {
    float escala;
    const float d = max_diff(ref, gpu, escala);
    const bool pasa = d <= 1e-3f * escala;
    std::printf("  %-22s dif. máx = %.3e (escala %.2f)  %s\n", etiqueta, d, escala, pasa ? "OK" : "FALLA");
    return pasa;
}

int main() {
    CUDA_CHECK(cudaFree(nullptr));
    const Params prm{1.0f, 0.01f, 0.01f};
    bool ok = true;

    std::printf("Kernel con teselado (un hilo por cuerpo) contra RAM, 5 pasos\n");
    for (int n : {2, 5, 127, 128, 129, 1000}) {  // 127-129: frontera de bloque (B = 128)
        const State s0 = escenario_colision(n - 2);
        State gpu;
        float ms;
        run_gpu(s0, prm, 5, gpu, ms);
        char et[32];
        std::snprintf(et, sizeof et, "N = %d", n);
        ok = comparar(et, en_ram(s0, prm, 5), gpu) && ok;
    }

    std::printf("Kernel con p procesadores explícitos contra RAM (N = 300), 3 pasos\n");
    const State s0 = escenario_colision(298);
    const State ref = en_ram(s0, prm, 3);
    for (int p : {1, 32, 100, 128, 1000}) {
        State gpu;
        en_gpu_con_p(s0, prm, p, 3, gpu);
        char et[32];
        std::snprintf(et, sizeof et, "p = %d", p);
        ok = comparar(et, ref, gpu) && ok;
    }

    std::printf(ok ? "test_verificacion_gpu: OK\n" : "test_verificacion_gpu: FALLÓ\n");
    return ok ? 0 : 1;
}
