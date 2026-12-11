#ifndef __SYMMETRY_FOURIER_REAL_PACKED_FOURIER_ACTIONS_1D_H__
#define __SYMMETRY_FOURIER_REAL_PACKED_FOURIER_ACTIONS_1D_H__

#include <cstddef>
#include <type_traits>
#include <vector>
#include <scfd/utils/device_tag.h>

#include <symmetry/finite_action_registry.h>

namespace symmetry
{
namespace fourier
{

template <class Registry>
void add_real_packed_negative_reflection_action( Registry &registry )
{
    using vector_operations_type = typename Registry::vector_operations_type;
    using scalar_type            = typename vector_operations_type::scalar_type;
    using vector_type            = typename vector_operations_type::vector_type;

    auto      *vec_ops = registry.vector_operations();
    const auto action  = [vec_ops]( const vector_type &source, vector_type &destination ) {
        std::vector<scalar_type> host( vec_ops->get_size( source ), scalar_type( 0 ) );
        vec_ops->get( source, host.data(), host.size() );
        for ( std::size_t offset = 0; offset + 1 < host.size(); offset += 2 )
        {
            host[offset] = -host[offset];
        }
        vec_ops->set( host.data(), destination, host.size() );
    };

    registry.add( "real_packed_negative_reflection", action, action );
}

template <class T>
struct sine_half_shift_kernel
{
    const T *in;
    T *out;
    __DEVICE_TAG__ void operator()( std::ptrdiff_t i ) const { out[i] = i % 2 ? in[i] : -in[i]; }
};

template <class Registry>
void add_sine_half_period_shift_action( Registry &registry )
{
    using vector_operations_type = typename Registry::vector_operations_type;
    using scalar_type            = typename vector_operations_type::scalar_type;
    using vector_type            = typename vector_operations_type::vector_type;

    auto      *vec_ops = registry.vector_operations();
    const auto action  = [vec_ops]( const vector_type &source, vector_type &destination ) {
        const auto n = vec_ops->get_size( source );
        if ( n != vec_ops->get_size( destination ) )
            throw std::invalid_argument( "Half-period shift dimension mismatch" );
        if constexpr ( std::is_same_v<vector_type, std::vector<scalar_type>> )
        {
            for ( std::size_t i = 0; i < source.size(); ++i )
                destination[i] = i % 2 ? source[i] : -source[i];
        }
        else
        {
            typename vector_operations_type::for_each_type loop;
            loop( sine_half_shift_kernel<scalar_type>{ source.raw_ptr(), destination.raw_ptr() }, n );
            loop.wait();
        }
    };

    registry.add( "sine_half_period_shift", action, action );
}

} // namespace fourier
} // namespace symmetry

#endif
