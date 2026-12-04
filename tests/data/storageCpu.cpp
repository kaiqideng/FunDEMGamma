/// @file storageCpu.cpp
#include "material/storage/ParticleMaterialStorage.h"
#include "material/types/ParticleMaterial.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace
{
    using namespace fundem;

    void require(bool success, const char* description)
    {
        if (!success)
        {
            std::fprintf(stderr, "%s failed\n", description);
            std::exit(EXIT_FAILURE);
        }
    }
}

int main()
{
    using namespace fundem;
    ParticleMaterialStorage particleMaterials;
    ParticleMaterial row;
    static_assert(std::is_same_v<decltype(particleMaterials.add(row)), std::size_t>);
    require(particleMaterials.size() == 0, "initial empty storage");
    row.setDensity(100);
    row.setYoungModulus(1000);
    require(particleMaterials.add(row) == 0, "append first row");
    row.setDensity(200);
    require(particleMaterials.add(row) == 1, "append second row");
    row.setDensity(300);
    require(particleMaterials.add(row) == 2, "append third row");
    require(particleMaterials.add(particleMaterials.host(0)) == 3, "append from the same storage");
    particleMaterials.removeAt(1);
    require(particleMaterials.size() == 3 && particleMaterials.host(0).density() == 100 &&
            particleMaterials.host(1).density() == 300 && particleMaterials.host(2).density() == 100,
            "remove a middle row and preserve relative order");

    try
    {
        particleMaterials.removeAt(particleMaterials.size());
        require(false, "reject removal past the last row");
    }
    catch (const std::out_of_range&)
    {
        require(particleMaterials.size() == 3 && particleMaterials.host(1).density() == 300, "failed removal preserves rows");
    }
    particleMaterials.removeAt(2);
    particleMaterials.removeAt(0);
    particleMaterials.removeAt(0);
    require(particleMaterials.size() == 0 && particleMaterials.add(row) == 0, "append after removing all rows");
}
