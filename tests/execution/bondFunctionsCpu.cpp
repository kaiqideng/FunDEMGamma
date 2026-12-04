/// @file bondFunctionsCpu.cpp
#include "BondFunctionCases.h"

int main()
{
    using namespace fundem;
    test::checkBondElasticResponse(test::evaluateBondOnCpu);
    test::checkBondStepEndOnset(test::evaluateBondOnCpu);
    test::checkBondFractureResponse(test::evaluateBondOnCpu);
}
