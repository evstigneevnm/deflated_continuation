#pragma once
#include <nmfd/detail/vector_wrap.h>
#include <nmfd/time_steppers/integration/time_integrator.h>
namespace periodic_workflow
{
template <class Step, class Space, class Observer = nmfd::time_steppers::detail::no_external_operations>
double closure_error(
    const std::shared_ptr<Space> &physical, const std::shared_ptr<Step> &rk, const typename Space::vector_type &initial,
    double start, double period, std::size_t maximum_steps, std::shared_ptr<Observer> observer = {}
)
{
    nmfd::detail::vector_wrap<Space, true, true> endpoint( *physical );
    using integrator = nmfd::time_steppers::integration::time_integrator<Space, Step, Observer>;
    integrator verify( physical, rk, typename integrator::params{ maximum_steps }, std::move( observer ) );
    verify.set_time_interval( start, start + period );
    verify.apply( initial, *endpoint );
    if ( verify.get_status() != nmfd::time_steppers::integration_status::completed )
        throw std::runtime_error( "Independent ODE orbit integration failed" );
    physical->add_lin_comb( -1, initial, *endpoint );
    return physical->norm( *endpoint );
}

}
