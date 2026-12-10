#pragma once
// Núcleo en CPU: tipos, algoritmo RAM (Algoritmo 1) y condición de paro.
// No depende de CUDA, así que se puede compilar y probar en cualquier máquina.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

namespace nbody {

constexpr int B = 128;  // tamaño de bloque = tamaño de tesela

struct Params { float G, eps2, dt; };

// Estado en Structure of Arrays (host)
struct State {
    int n = 0;
    std::vector<float> x, y, z, vx, vy, vz, m;
    void resize(int n_) {
        n = n_;
        for (auto* v : {&x, &y, &z, &vx, &vy, &vz, &m}) v->assign(n, 0.0f);
    }
};

// Algoritmo 1 (RAM): un paso. 'out' debe tener las mismas masas que 'in'.
inline void step_ram(const State& in, State& out, const Params& p) {
    const int n = in.n;
    for (int i = 0; i < n; ++i) {
        float ax = 0.f, ay = 0.f, az = 0.f;
        for (int j = 0; j < n; ++j) {
            const float dx = in.x[j] - in.x[i];
            const float dy = in.y[j] - in.y[i];
            const float dz = in.z[j] - in.z[i];
            const float d2 = dx * dx + dy * dy + dz * dz + p.eps2;
            const float s = p.G * in.m[j] / (d2 * std::sqrt(d2));
            ax += s * dx; ay += s * dy; az += s * dz;
        }
        out.vx[i] = in.vx[i] + ax * p.dt;
        out.vy[i] = in.vy[i] + ay * p.dt;
        out.vz[i] = in.vz[i] + az * p.dt;
        out.x[i] = in.x[i] + out.vx[i] * p.dt;
        out.y[i] = in.y[i] + out.vy[i] * p.dt;
        out.z[i] = in.z[i] + out.vz[i] * p.dt;
    }
}

// Condición de paro: las dos masas dominantes (cuerpos 0 y 1) a distancia <= d_stop
inline bool llegaron(float x0, float y0, float z0, float x1, float y1, float z1, float d_stop) {
    const float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    return dx * dx + dy * dy + dz * dz <= d_stop * d_stop;
}

struct Resultado { int pasos; double ms; bool alcanzo; };

// RAM: simula hasta la condición de paro (o max_pasos). Se revisa cada 'check' pasos.
inline Resultado run_ram_paro(const State& init, const Params& p, float d_stop,
                              int max_pasos, int check) {
    State a = init, b = init;
    int paso = 0;
    bool ok = false;
    const auto t0 = std::chrono::steady_clock::now();
    while (paso < max_pasos && !ok) {
        for (int s = 0; s < check; ++s) { step_ram(a, b, p); std::swap(a, b); }
        paso += check;
        ok = llegaron(a.x[0], a.y[0], a.z[0], a.x[1], a.y[1], a.z[1], d_stop);
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    return {paso, ms, ok};
}

}  // namespace nbody
