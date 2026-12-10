// Pruebas de Barnes-Hut (CPU) contra el All-Pairs exacto. No requieren GPU.
#include <cmath>
#include <cstdio>

#include "barnes_hut.hpp"
#include "escenarios.hpp"
#include "nbody_core.hpp"

using namespace nbody;

static int fallos = 0;
#define VERIFICAR(cond, msg)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FALLA (línea %d): %s\n", __LINE__, msg);              \
            ++fallos;                                                          \
        }                                                                      \
    } while (0)

// Error relativo (rms) del cambio de velocidad respecto a la referencia exacta
static double error_rms(const State& s0, const State& ref, const State& bh) {
    double suma = 0;
    long cuenta = 0;
    for (int i = 0; i < s0.n; ++i) {
        const double ex = ref.vx[i] - s0.vx[i], ey = ref.vy[i] - s0.vy[i], ez = ref.vz[i] - s0.vz[i];
        const double bx = bh.vx[i] - s0.vx[i], by = bh.vy[i] - s0.vy[i], bz = bh.vz[i] - s0.vz[i];
        const double den = std::sqrt(ex * ex + ey * ey + ez * ez);
        if (den < 1e-12) continue;
        const double e = std::sqrt((bx - ex) * (bx - ex) + (by - ey) * (by - ey) + (bz - ez) * (bz - ez)) / den;
        suma += e * e;
        ++cuenta;
    }
    return cuenta ? std::sqrt(suma / cuenta) : 0.0;
}

static double error_con_theta(const State& s0, const State& ref, float theta) {
    State out = s0;
    BarnesHut bh(theta);
    bh.step(s0, out, Params{1.f, 0.01f, 0.01f});
    return error_rms(s0, ref, out);
}

int main() {
    const Params p{1.f, 0.01f, 0.01f};
    const State s0 = escenario_colision(1498);  // N = 1500
    State ref = s0;
    step_ram(s0, ref, p);

    // theta = 0 nunca aproxima: debe coincidir con el exacto salvo redondeo
    VERIFICAR(error_con_theta(s0, ref, 0.0f) < 1e-4, "theta = 0 coincide con el All-Pairs");
    // theta = 0.5 (el valor usado en el artículo): error pequeño
    const double e05 = error_con_theta(s0, ref, 0.5f);
    VERIFICAR(e05 < 0.02, "theta = 0.5: error rms menor que 2 %");
    // Un theta menor es más preciso que uno mayor
    VERIFICAR(error_con_theta(s0, ref, 0.3f) < error_con_theta(s0, ref, 1.0f), "menor theta, menor error");

    // Cuerpos coincidentes no deben producir NaN ni infinitos
    State c;
    c.resize(3);
    c.x[2] = 5.f;
    for (int i = 0; i < 3; ++i) c.m[i] = 1.f;
    State o = c;
    BarnesHut(0.5f).step(c, o, p);
    bool finito = true;
    for (int i = 0; i < 3; ++i) finito = finito && std::isfinite(o.x[i]) && std::isfinite(o.vx[i]);
    VERIFICAR(finito, "cuerpos coincidentes: resultados finitos");

    if (fallos == 0) std::printf("test_barnes_hut: OK (error rms con theta=0.5: %.3f %%)\n", 100 * e05);
    return fallos == 0 ? 0 : 1;
}
