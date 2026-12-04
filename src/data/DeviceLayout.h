/// @file DeviceLayout.h
#pragma once

#include <type_traits>

namespace fundem
{
    /// Binds a host data member to its device column.
    /// A named public constant keeps private member names out of CUDA launch stubs.
    /// @tparam t_memberPointerConstant Pointer to a named constant holding the host data member pointer.
    template <auto t_memberPointerConstant>
    class MemberField
    {
    public:
        inline static constexpr auto k_member = *t_memberPointerConstant;
    };

    /// Lists the fields stored as separate device arrays, in declaration order.
    /// Each field tag exposes a pointer to its host data member as k_member.
    /// @tparam t_fields Unique field tags, in device column order.
    template <class... t_fields>
    class DeviceLayout
    {
        /// Counts occurrences of the queried field tag in this layout.
        /// @tparam t_field Field tag to count.
        template <class t_field>
        static constexpr auto k_fieldCount = (0 + ... + std::is_same_v<t_field, t_fields>);

        static_assert(((k_fieldCount<t_fields> == 1) && ...), "Field tags must be unique.");
        static_assert((std::is_member_object_pointer_v<decltype(t_fields::k_member)> && ...),
                      "Each field tag must identify a non-static data member.");

    public:
        /// Appends fields while preserving the order of the existing layout.
        /// @tparam t_extraFields Additional unique tags to append in device column order.
        template <class... t_extraFields>
        using Append = DeviceLayout<t_fields..., t_extraFields...>;
    };
} // namespace fundem
