#pragma once
// Barnes-Hut en CPU (un hilo) con octree. Mismo integrador y suavizado que el All-Pairs.
#include <algorithm>
#include <cmath>
#include <vector>

#include "nbody.cuh"  // State, Params

namespace nbody {

class BarnesHut {
    static constexpr int PROF_MAX = 48;
    static constexpr int VACIO = -3, AGREGADO = -2, INTERNO = -1;

    struct Nodo {
        float cx, cy, cz, hs;    // centro y semilado de la celda
        double m, sx, sy, sz;    // masa total y suma m*r
        float gx, gy, gz;        // centro de masa
        int hijo[8];
        int cuerpo;              // >=0 hoja con un cuerpo; INTERNO; AGREGADO; VACIO
    };

    float theta_;
    std::vector<Nodo> nodos_;

    int nuevo(float cx, float cy, float cz, float hs) {
        Nodo n;
        n.cx = cx; n.cy = cy; n.cz = cz; n.hs = hs;
        n.m = n.sx = n.sy = n.sz = 0.0;
        n.gx = n.gy = n.gz = 0.f;
        for (int k = 0; k < 8; ++k) n.hijo[k] = -1;
        n.cuerpo = VACIO;
        nodos_.push_back(n);
        return (int)nodos_.size() - 1;
    }

    static int octante(const Nodo& n, float x, float y, float z) {
        return (x > n.cx ? 1 : 0) | (y > n.cy ? 2 : 0) | (z > n.cz ? 4 : 0);
    }

    // Crea una hoja con el cuerpo b como hijo 'oct' del nodo 'padre'
    void hoja_hijo(int padre, int oct, const State& s, int b) {
        const float h = nodos_[padre].hs * 0.5f;
        const float cx = nodos_[padre].cx + ((oct & 1) ? h : -h);
        const float cy = nodos_[padre].cy + ((oct & 2) ? h : -h);
        const float cz = nodos_[padre].cz + ((oct & 4) ? h : -h);
        const int c = nuevo(cx, cy, cz, h);
        Nodo& n = nodos_[c];
        n.cuerpo = b;
        n.m = s.m[b];
        n.sx = (double)s.m[b] * s.x[b];
        n.sy = (double)s.m[b] * s.y[b];
        n.sz = (double)s.m[b] * s.z[b];
        nodos_[padre].hijo[oct] = c;
    }

    void insertar(const State& s, int i) {
        const double mi = s.m[i];
        const float xi = s.x[i], yi = s.y[i], zi = s.z[i];
        int nodo = 0, prof = 0;
        for (;;) {
            Nodo& n = nodos_[nodo];
            n.m += mi; n.sx += mi * xi; n.sy += mi * yi; n.sz += mi * zi;
            if (n.cuerpo == VACIO) { n.cuerpo = i; return; }
            if (n.cuerpo == INTERNO) {
                const int o = octante(n, xi, yi, zi);
                if (n.hijo[o] < 0) { hoja_hijo(nodo, o, s, i); return; }
                nodo = n.hijo[o]; ++prof;
                continue;
            }
            // Hoja ocupada: o se agrega (cuerpos casi coincidentes) o se subdivide
            if (n.cuerpo == AGREGADO || prof >= PROF_MAX) { n.cuerpo = AGREGADO; return; }
            const int b = n.cuerpo;
            n.cuerpo = INTERNO;
            const int ob = octante(n, s.x[b], s.y[b], s.z[b]);
            const int oi = octante(n, xi, yi, zi);
            hoja_hijo(nodo, ob, s, b);                      // 'n' queda invalida (push_back)
            if (oi != ob) { hoja_hijo(nodo, oi, s, i); return; }
            nodo = nodos_[nodo].hijo[ob]; ++prof;           // seguir bajando con i
        }
    }

    void construir(const State& s) {
        nodos_.clear();
        nodos_.reserve(2 * (size_t)s.n + 16);
        float mn[3] = {s.x[0], s.y[0], s.z[0]}, mx[3] = {s.x[0], s.y[0], s.z[0]};
        for (int i = 1; i < s.n; ++i) {
            mn[0] = std::min(mn[0], s.x[i]); mx[0] = std::max(mx[0], s.x[i]);
            mn[1] = std::min(mn[1], s.y[i]); mx[1] = std::max(mx[1], s.y[i]);
            mn[2] = std::min(mn[2], s.z[i]); mx[2] = std::max(mx[2], s.z[i]);
        }
        float hs = 0.5f * std::max({mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]});
        hs = hs * 1.001f + 1e-6f;
        nuevo(0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2]), hs);
        for (int i = 0; i < s.n; ++i) insertar(s, i);
        for (auto& n : nodos_) {  // centros de masa
            const double inv = 1.0 / n.m;
            n.gx = (float)(n.sx * inv); n.gy = (float)(n.sy * inv); n.gz = (float)(n.sz * inv);
        }
    }

    void aceleracion(const State& s, int i, const Params& p, float th2,
                     float& ax, float& ay, float& az) const {
        const float xi = s.x[i], yi = s.y[i], zi = s.z[i];
        int pila[8 * PROF_MAX + 16];
        int tope = 0;
        pila[tope++] = 0;
        while (tope > 0) {
            const Nodo& n = nodos_[pila[--tope]];
            if (n.cuerpo == i) continue;  // el propio cuerpo
            const float dx = n.gx - xi, dy = n.gy - yi, dz = n.gz - zi;
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float lado = 2.f * n.hs;
            if (n.cuerpo != INTERNO || lado * lado < th2 * d2) {
                const float r2 = d2 + p.eps2;
                const float f = p.G * (float)n.m / (r2 * std::sqrt(r2));
                ax += f * dx; ay += f * dy; az += f * dz;
            } else {
                for (int k = 0; k < 8; ++k)
                    if (n.hijo[k] >= 0) pila[tope++] = n.hijo[k];
            }
        }
    }

public:
    explicit BarnesHut(float theta = 0.5f) : theta_(theta) {}

    // Un paso: construye el árbol con 'in' y escribe el estado nuevo en 'out' (con las masas ya copiadas).
    void step(const State& in, State& out, const Params& p) {
        construir(in);
        const float th2 = theta_ * theta_;
        for (int i = 0; i < in.n; ++i) {
            float ax = 0.f, ay = 0.f, az = 0.f;
            aceleracion(in, i, p, th2, ax, ay, az);
            out.vx[i] = in.vx[i] + ax * p.dt;
            out.vy[i] = in.vy[i] + ay * p.dt;
            out.vz[i] = in.vz[i] + az * p.dt;
            out.x[i] = in.x[i] + out.vx[i] * p.dt;
            out.y[i] = in.y[i] + out.vy[i] * p.dt;
            out.z[i] = in.z[i] + out.vz[i] * p.dt;
        }
    }
};

}  // namespace nbody