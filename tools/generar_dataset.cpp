// Exporta el escenario de colisión a CSV.
// Uso: generar_dataset [N=64] [archivo=dataset/datos_colision_prueba.csv] [semilla=42]
#include <cstdio>
#include <cstdlib>

#include "escenarios.hpp"

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 64;
    const char* ruta = (argc > 2) ? argv[2] : "dataset/datos_colision_prueba.csv";
    const unsigned semilla = (argc > 3) ? static_cast<unsigned>(std::atoi(argv[3])) : 42u;
    if (n < 3) {
        std::fprintf(stderr, "N debe ser al menos 3 (2 masas dominantes + estrellas)\n");
        return 1;
    }
    const nbody::State s = nbody::escenario_colision(n - 2, semilla);
    std::FILE* f = std::fopen(ruta, "w");
    if (!f) {
        std::fprintf(stderr, "No se pudo abrir %s para escribir\n", ruta);
        return 1;
    }
    std::fprintf(f, "id,x,y,z,vx,vy,vz,m\n");
    for (int i = 0; i < s.n; ++i)
        std::fprintf(f, "%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", i, s.x[i], s.y[i], s.z[i],
                     s.vx[i], s.vy[i], s.vz[i], s.m[i]);
    std::fclose(f);
    std::printf("Escribí %d cuerpos en %s (semilla %u)\n", s.n, ruta, semilla);
    return 0;
}
