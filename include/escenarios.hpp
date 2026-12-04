#pragma once
#include <random>

#include "nbody.cuh"

namespace nbody {

// Dos masas dominantes + estrellas en una esfera (escenario de juguete)
inline State escenario_colision(int n_estrellas, unsigned semilla = 42) {
    const int n = n_estrellas + 2;
    State s;
    s.resize(n);
    std::mt19937 rng(semilla);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    s.x[0] = -15.f; s.y[0] = -2.f; s.vx[0] =  0.5f; s.m[0] = 1000.f;
    s.x[1] =  15.f; s.y[1] =  2.f; s.vx[1] = -0.5f; s.m[1] = 1000.f;
    for (int i = 2; i < n; ++i) {
        float px, py, pz;
        do { px = U(rng); py = U(rng); pz = U(rng); } while (px*px + py*py + pz*pz > 1.f);
        s.x[i] = 20.f * px; s.y[i] = 20.f * py; s.z[i] = 20.f * pz;
        s.vx[i] = 0.1f * U(rng); s.vy[i] = 0.1f * U(rng); s.vz[i] = 0.1f * U(rng);
        s.m[i] = 1.f;
    }
    return s;
}

}  // namespace nbody