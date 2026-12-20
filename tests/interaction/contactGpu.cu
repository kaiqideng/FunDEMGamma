/// @file contactGpu.cu
#include "../CudaTestStream.h"
#include "data/DeviceLayout.h"
#include "interaction/storage/LevelSetContactStorage.h"
#include "interaction/storage/SphereRelatedContactStorage.h"
#include "interaction/types/Contact.h"
#include "interaction/types/LevelSetContact.h"
#include "interaction/types/SphereRelatedContact.h"
#include "math/Constants.h"
#include "math/Vec3.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <type_traits>

namespace
{
    using namespace fundem;

    template <class... t_fields>
    constexpr std::size_t fieldCount(DeviceLayout<t_fields...>)
    {
        return sizeof...(t_fields);
    }

    using CommonFields = DeviceLayout<Contact::MasterParticleIndexField, Contact::SlaveParticleIndexField,
                                      Contact::ForceField, Contact::PointField,
                                      Contact::NormalField, Contact::OverlapField, Contact::EffectiveMassField,
                                      Contact::NormalForceMagnitudeField, Contact::NormalElasticEnergyField>;
    static_assert(std::is_same_v<Contact::Layout, CommonFields>);
    static_assert(fieldCount(SphereRelatedContact::Layout{}) == 17);
    static_assert(fieldCount(LevelSetContact::Layout{}) == 13);

    void setCommonFields(Contact& contact, Real scale)
    {
        contact.setParticleIndices(0, 1);
        contact.setPoint({scale, 0, 0});
        contact.setNormal(Vec3::unitZ());
        contact.setOverlap(0.125 * scale);
        contact.setEffectiveMass(0.5 * scale);
        contact.setForce({1, 0, 8 * scale});
        contact.setNormalForceMagnitude(8 * scale);
        contact.setNormalElasticEnergy(4 * scale);
    }

    template <class t_deviceView>
    __device__ bool hasExpectedCommonFields(const t_deviceView& fields, std::size_t index, Real scale)
    {
        return fields.template get<Contact::MasterParticleIndexField>(index) == 0 &&
            fields.template get<Contact::SlaveParticleIndexField>(index) == 1 &&
            fields.template get<Contact::PointField>(index) == Vec3{scale, 0, 0} &&
            fields.template get<Contact::NormalField>(index) == Vec3::unitZ() &&
            fields.template get<Contact::OverlapField>(index) == 0.125 * scale &&
            fields.template get<Contact::EffectiveMassField>(index) == 0.5 * scale &&
            fields.template get<Contact::ForceField>(index) == Vec3{1, 0, 8 * scale} &&
            fields.template get<Contact::NormalForceMagnitudeField>(index) == 8 * scale &&
            fields.template get<Contact::NormalElasticEnergyField>(index) == 4 * scale;
    }

    __global__ void checkSphereFieldsKernel(SphereRelatedContactStorage::DeviceView fields)
    {
        const Real effectiveRadius = fields.get<SphereRelatedContact::EffectiveRadiusField>(0);
        const Real overlap = fields.get<Contact::OverlapField>(0);
        const Real area = SphereRelatedContact::computeArea(effectiveRadius, overlap);
        const bool fieldsMatch = hasExpectedCommonFields(fields, 0, 1) && effectiveRadius == 2 && area == 0.25 * k_pi &&
            fields.get<SphereRelatedContact::TorqueField>(0) == Vec3{1, 2, 3} &&
            fields.get<SphereRelatedContact::SlidingElasticEnergyField>(0) == 2 &&
            fields.get<SphereRelatedContact::SlidingSpringDeformationField>(0) == Vec3::unitX() &&
            fields.get<SphereRelatedContact::RollingElasticEnergyField>(0) == 0.5 &&
            fields.get<SphereRelatedContact::TorsionalElasticEnergyField>(0) == 0.25 &&
            fields.get<SphereRelatedContact::RollingSpringDeformationField>(0) == Vec3::unitY() &&
            fields.get<SphereRelatedContact::TorsionalSpringDeformationField>(0) == Vec3::unitZ();
        fields.get<SphereRelatedContact::TorqueField>(0) = fieldsMatch ? Vec3{3, 2, 1} : Vec3::zero();
    }

    __global__ void checkLevelSetFieldsKernel(LevelSetContactStorage::DeviceView fields)
    {
        const std::size_t contactIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (contactIndex >= fields.size_)
        {
            return;
        }
        const int expectedGlobalSurfaceNodeIndex = static_cast<int>(contactIndex) + 4;
        const Real scale = static_cast<Real>(contactIndex + 1);
        const bool fieldsMatch = hasExpectedCommonFields(fields, contactIndex, scale) &&
            fields.get<LevelSetContact::AreaField>(contactIndex) == 0.25 * scale &&
            fields.get<LevelSetContact::TangentialElasticEnergyField>(contactIndex) == 2 * scale &&
            fields.get<LevelSetContact::TangentialSpringDeformationField>(contactIndex) == Vec3{scale, 0, 0} &&
            fields.get<LevelSetContact::GlobalSurfaceNodeIndexField>(contactIndex) == expectedGlobalSurfaceNodeIndex;
        fields.get<Contact::NormalForceMagnitudeField>(contactIndex) = fieldsMatch ? 16.0 * (contactIndex + 1) : -1;
        fields.get<LevelSetContact::GlobalSurfaceNodeIndexField>(contactIndex) = expectedGlobalSurfaceNodeIndex + 10;
    }

    bool launchCheckSphereStorage(cudaStream_t stream)
    {
        SphereRelatedContactStorage contacts(1);
        SphereRelatedContact& contact = contacts.host(0);
        setCommonFields(contact, 1);
        contact.setSlidingElasticEnergy(2);
        contact.setSlidingSpringDeformation(Vec3::unitX());
        contact.setEffectiveRadius(2);
        contact.setRollingElasticEnergy(0.5);
        contact.setTorsionalElasticEnergy(0.25);
        contact.setRollingSpringDeformation(Vec3::unitY());
        contact.setTorsionalSpringDeformation(Vec3::unitZ());
        contacts.upload(stream);
        contact.setEffectiveRadius(7);
        contact.setTorque({1, 2, 3});
        contacts.upload<SphereRelatedContact::TorqueField>(stream);
        checkSphereFieldsKernel<<<1, 1, 0, stream>>>(contacts.device());
        if (cudaGetLastError() != cudaSuccess)
        {
            return false;
        }
        contacts.download<SphereRelatedContact::TorqueField>(stream);
        return contact.torque() == Vec3{3, 2, 1} && contact.effectiveRadius() == 7;
    }

    bool launchCheckLevelSetStorage(cudaStream_t stream)
    {
        LevelSetContactStorage contacts(2);
        for (std::size_t contactIndex = 0; contactIndex < contacts.size(); ++contactIndex)
        {
            LevelSetContact& contact = contacts.host(contactIndex);
            const Real scale = static_cast<Real>(contactIndex + 1);
            setCommonFields(contact, scale);
            contact.setArea(0.25 * scale);
            contact.setTangentialElasticEnergy(2 * scale);
            contact.setTangentialSpringDeformation({scale, 0, 0});
        }
        contacts.upload(stream);
        for (std::size_t contactIndex = 0; contactIndex < contacts.size(); ++contactIndex)
        {
            LevelSetContact& contact = contacts.host(contactIndex);
            contact.setGlobalSurfaceNodeIndex(static_cast<int>(contactIndex) + 4);
            contact.setPoint(Vec3::zero());
        }
        contacts.upload<LevelSetContact::GlobalSurfaceNodeIndexField>(stream);
        checkLevelSetFieldsKernel<<<1, 32, 0, stream>>>(contacts.device());
        if (cudaGetLastError() != cudaSuccess)
        {
            return false;
        }
        contacts.download<Contact::NormalForceMagnitudeField>(stream);
        for (std::size_t contactIndex = 0; contactIndex < contacts.size(); ++contactIndex)
        {
            const LevelSetContact& contact = contacts.host(contactIndex);
            if (contact.normalForceMagnitude() != 16.0 * (contactIndex + 1) || contact.point() != Vec3::zero() ||
                contact.globalSurfaceNodeIndex() != static_cast<int>(contactIndex) + 4)
            {
                return false;
            }
        }
        contacts.download<LevelSetContact::GlobalSurfaceNodeIndexField>(stream);
        return contacts.host(0).globalSurfaceNodeIndex() == 14 &&
            contacts.host(1).globalSurfaceNodeIndex() == 15;
    }
}

int main()
{
    const fundem::test::CudaTestStream testStream;
    const cudaStream_t stream = testStream.get();
    if (!launchCheckSphereStorage(stream))
    {
        std::fprintf(stderr, "SphereRelatedContact field transfer failed\n");
        return 1;
    }
    if (!launchCheckLevelSetStorage(stream))
    {
        std::fprintf(stderr, "LevelSetContact field transfer failed\n");
        return 1;
    }
}
