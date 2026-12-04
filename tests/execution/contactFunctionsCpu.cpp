/// @file contactFunctionsCpu.cpp
#include "ContactFunctionCases.h"

int main()
{
    using namespace fundem;
    test::checkSphereContactResponse(test::evaluateSphereContact);
    test::checkNodeContactResponse(test::evaluateLevelSetContact);
}
