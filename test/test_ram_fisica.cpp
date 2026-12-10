// Pruebas de propiedades del algoritmo secuencial (RAM). No requieren GPU.
#include <cmath>
#include <cstdio>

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

static bool cerca(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

// El ejemplo numérico del artículo (N = 2, G = 1, eps^2 = 1, dt = 0.1), repetido sobre cada
// eje: la física debe ser isótropa, así que un error en una sola coordenada no pasa inadvertido.
static void dos_cuerpos_en_cada_eje() {
    const Params p{1.0f, 1.0f, 0.1f};
    for (int eje = 0; eje < 3; ++eje) {
        State s;
        s.resize(2);
        std::vector<float>* pos[3] = {&s.x, &s.y, &s.z};
        (*pos[eje])[1] = 1.f;
        s.m[0] = 1.f;
        s.m[1] = 1.f;
        State out = s;
        step_ram(s, out, p);
        const std::vector<float>* vel[3] = {&out.vx, &out.vy, &out.vz};
        const std::vector<float>* nueva[3] = {&out.x, &out.y, &out.z};
        VERIFICAR(cerca((*vel[eje])[0], 0.035355, 1e-5), "v0' = 0.035355 en el eje de la separación");
        VERIFICAR(cerca((*vel[eje])[1], -0.035355, 1e-5), "v1' = -0.035355 en el eje de la separación");
        VERIFICAR(cerca((*nueva[eje])[0], 0.0035355, 1e-6), "r0' = 0.0035355");
        VERIFICAR(cerca((*nueva[eje])[1], 0.9964645, 1e-6), "r1' = 0.99646");
        for (int otro = 0; otro < 3; ++otro)
            if (otro != eje) VERIFICAR((*vel[otro])[0] == 0.f && (*vel[otro])[1] == 0.f, "sin velocidad en los otros ejes");
    }
}

// Tercera ley de Newton: la suma de m_i * dv_i es cero
static void conserva_momento() {
    const State s = escenario_colision(198);
    State out = s;
    step_ram(s, out, Params{1.f, 0.01f, 0.01f});
    double px = 0, py = 0, pz = 0, escala = 0;
    for (int i = 0; i < s.n; ++i) {
        const double dx = out.vx[i] - s.vx[i], dy = out.vy[i] - s.vy[i], dz = out.vz[i] - s.vz[i];
        px += s.m[i] * dx;
        py += s.m[i] * dy;
        pz += s.m[i] * dz;
        escala += s.m[i] * std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    VERIFICAR(std::sqrt(px * px + py * py + pz * pz) <= 1e-4 * escala, "el momento total se conserva");
}

// Lema del relleno neutro: cuerpos de masa cero no cambian el resultado de los demás
static void relleno_neutro() {
    const Params p{1.f, 0.01f, 0.01f};
    const State s = escenario_colision(48);  // N = 50
    State a = s;
    step_ram(s, a, p);

    State t;
    t.resize(57);
    for (int i = 0; i < 50; ++i) {
        t.x[i] = s.x[i]; t.y[i] = s.y[i]; t.z[i] = s.z[i];
        t.vx[i] = s.vx[i]; t.vy[i] = s.vy[i]; t.vz[i] = s.vz[i];
        t.m[i] = s.m[i];
    }
    for (int i = 50; i < 57; ++i) {  // masa 0 (valor por defecto) en posiciones arbitrarias
        t.x[i] = 3.f * i; t.y[i] = -2.f * i; t.z[i] = 1.f * i;
    }
    State b = t;
    step_ram(t, b, p);
    bool igual = true;
    for (int i = 0; i < 50; ++i)
        igual = igual && a.x[i] == b.x[i] && a.y[i] == b.y[i] && a.z[i] == b.z[i] &&
                a.vx[i] == b.vx[i] && a.vy[i] == b.vy[i] && a.vz[i] == b.vz[i];
    VERIFICAR(igual, "el relleno de masa nula no altera a los demás cuerpos");
}

int main() {
    dos_cuerpos_en_cada_eje();
    conserva_momento();
    relleno_neutro();
    if (fallos == 0) std::printf("test_ram_fisica: OK\n");
    return fallos == 0 ? 0 : 1;
}
