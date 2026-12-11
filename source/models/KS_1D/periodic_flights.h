#pragma once

#include "KS1D_backend_typedefs.h"
#include <nonlinear_operators/Kuramoto_Sivashinskiy_1D/ks1d_evolution.h>
#include <nmfd/time_steppers/integration/time_step_adaptation_constant.h>
#include <nmfd/time_steppers/runge_kutta/explicit_time_step.h>
#include <periodic_orbit/sections/automatic_layout.h>
#include <periodic_orbit/flows/recording_stepper.h>
#include <periodic_orbit/matching/multiple_section_problem.h>
#include <periodic_orbit/matching/parameterized_multiple_section_problem.h>

namespace ks1d_model::periodic
{
using physical_space = vec_ops_real;
using X              = physical_space::vector_type;
using rate           = ks1d_orbit::evolution<physical_space, fft_backend_t>;
using adaptation     = nmfd::time_steppers::integration::time_step_adaptation_constant<physical_space>;
using rk             = nmfd::time_steppers::runge_kutta::explicit_time_step<physical_space, rate, adaptation, true>;
using plane          = periodic_orbit::affine_section<physical_space>;
using policy         = periodic_orbit::identity_state_policy<physical_space>;
using flight         = periodic_orbit::section_map<physical_space, rk, plane, policy, rate>;
using recorded       = periodic_orbit::recorded_section_map<physical_space, rk, plane, rate>;
using chart          = periodic_orbit::affine_chart<physical_space>;
using matching       = periodic_orbit::multiple_section_problem<physical_space, physical_space, recorded, rate>;

inline auto step( const std::shared_ptr<physical_space> &s, const std::shared_ptr<rate> &r, double h )
{
    return std::make_shared<rk>( s, r, std::make_shared<adaptation>( adaptation::params{ h } ), rk::params{ "RK45" } );
}

struct binding
{
    std::shared_ptr<physical_space> physical;
    std::shared_ptr<rate>           trial, replay;
    void                            set_trial_parameter( double p ) const
    {
        trial->set_parameter( p );
    }
    matching::factory_type make_factory( double p ) const
    {
        return { physical, std::make_shared<const rate>( replay->with_parameter( p ) ) };
    }
};

struct model
{
    std::size_t grid;
    double      a, b;
    bool        high_precision;
    auto        make_space( std::size_t n ) const
    {
        auto s = std::make_shared<physical_space>( n );
        if ( high_precision )
            s->use_high_precision();
        return s;
    }
    auto rhs( const std::shared_ptr<physical_space> &s, double p ) const
    {
        return std::make_shared<rate>( s, grid, a, b, p );
    }
};

struct flights
{
    using space = periodic_orbit::orbit_continuation_space<matching::space_type>;
    using state = space::vector_type;
    using orbit = periodic_orbit::parameterized_multiple_section_problem<matching, binding>;
    model                                        equation;
    std::shared_ptr<physical_space>              physical;
    std::shared_ptr<const matching::layout_type> layout;
    double                                       pilot_parameter, period;
    std::shared_ptr<space>                       coords;
    std::vector<std::shared_ptr<chart>>          charts;
    std::shared_ptr<chart>                       first;
    std::shared_ptr<orbit>                       op;
    std::shared_ptr<rate>                        verification = equation.rhs( physical, pilot_parameter );
    std::shared_ptr<rk>                          fine;

    flights(
        model m, std::shared_ptr<physical_space> s, std::shared_ptr<const matching::layout_type> l, double p, double T,
        double h, std::size_t budget
    )
        : equation( m ), physical( std::move( s ) ), layout( std::move( l ) ), pilot_parameter( p ), period( T )
    {
        auto coordinates = m.make_space( physical->size() - 1 );
        coords           = std::make_shared<space>( coordinates, layout->size() );
        binding                        rates{ physical, m.rhs( physical, p ), m.rhs( physical, p ) };
        std::vector<matching::segment> segments;
        recorded::map_type::params     limits;
        limits.maximum_steps = budget;
        for ( std::size_t i = 0; i < layout->size(); ++i )
        {
            charts.push_back( std::make_shared<chart>( physical, coordinates, layout->at( i ).section ) );
            segments.push_back(
                { std::make_shared<recorded>( physical, step( physical, rates.trial, h ), rates.trial, limits ),
                  charts.back() }
            );
        }
        first        = charts.front();
        auto matcher = std::make_shared<matching>( physical, coords, layout, std::move( segments ), rates.replay );
        op           = std::make_shared<orbit>( matcher, rates, coords );
        fine         = step( physical, verification, h / 4 );
    }
    auto verifier( double h, std::size_t budget ) const
    {
        return flights( equation, physical, layout, pilot_parameter, period, h, budget );
    }
    auto workspace() const
    {
        return nmfd::detail::vector_wrap<space, true, true>( *coords );
    }
    double observable( const X &x ) const
    {
        return physical->norm_l2( x );
    }
    auto verification_step( double p ) const
    {
        verification->set_parameter( p );
        return fine;
    }
};
}
