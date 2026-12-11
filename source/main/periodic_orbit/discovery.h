#ifndef KS1D_WORKFLOW_DISCOVERY_H
#define KS1D_WORKFLOW_DISCOVERY_H

#include "branch_archive_trace.h"
#include <periodic_orbit/knot_discovery.h>
#include <periodic_orbit/matching/rechart_orbit.h>

#include <sstream>

namespace periodic_workflow
{
struct no_newton_observer
{
    template <class... Args>
    void operator()( Args &&... ) const
    {
    }
};
// Use a dedicated knot-bound flight: continuation may rebind f.op to an endpoint.
template <class Fixture, class Flight>
class discovered_branch
{
    using space          = typename Fixture::space;
    using orbit          = typename Fixture::orbit;
    using state          = typename Fixture::state;
    using physical_space = typename decltype( std::declval<Fixture>().physical )::element_type;
    using comparison     = periodic_orbit::orbit_comparison<physical_space, Flight>;
    Fixture                                                 &f, check;
    Flight                                                  &flight;
    archive_trace_settings                                   settings;
    comparison                                               cmp;
    periodic_orbit::knot_discovery<comparison, space, orbit> knot;
    branch_corrections<Fixture>                              solvers;
    using deflated_op = periodic_orbit::chart_deflated_operator<space, orbit>;
    std::shared_ptr<typename newton_types<space, deflated_op, deflation::deflated_residual_norm>::solver> deflated;
    nmfd::detail::vector_wrap<physical_space, true, true> physical, scratch;
    decltype( std::declval<Fixture &>().workspace() )     trial, solved, residual;

    auto rechart_at_knot( bool on_first_section = false )
    {
        return [this, on_first_section]( const auto &crossing, double period, state &z ) {
            f.physical->assign( crossing, *scratch );
            if ( on_first_section )
                return periodic_orbit::rechart_from_first_crossing(
                    flight, *f.layout, f.charts, *scratch, f.layout->at( 0 ).pilot_time, z
                );
            return periodic_orbit::rechart_orbit( flight, *f.layout, f.charts, *scratch, period, z );
        };
    }

public:
    using samples_type = periodic_orbit::verified_knot_samples<physical_space>;
    discovered_branch(
        Fixture &fixture, Flight &map, typename Flight::request_type section, double h, archive_trace_settings controls,
        typename comparison::params tolerances, double matching_tol, std::size_t capacity = 4
    )
        : f( fixture ), check( fixture.verifier( h, controls.budget ) ), flight( map ), settings( controls ),
          cmp( f.physical, flight, f.pilot_parameter, section, tolerances ),
          knot( cmp, f.coords, f.op, capacity, matching_tol, tolerances.period_tolerance, 1e-7 ),
          solvers( f, 1e-10, 16 ),
          deflated( make_newton( f.coords, knot.deflated_operator(), 2e-10, 16, deflation::deflated_residual_norm{} ) ),
          physical( *f.physical ), scratch( *f.physical ), trial( f.workspace() ), solved( f.workspace() ),
          residual( check.workspace() )
    {
    }
    const auto &catalog() const
    {
        return knot.catalog();
    }
    auto preload_verified( const samples_type &hits, const Fixture &source )
    {
        return knot.preload_verified(
            hits, rechart_at_knot( f.layout->at( 0 ).section == source.layout->at( 0 ).section )
        );
    }

private:
    template <class Prepare, class Execute, class Observe = no_newton_observer>
    auto with_corrections( Prepare prepare, Execute execute, Observe observe = {} )
    {
        const double p         = f.pilot_parameter;
        auto         monitored = [&]( bool deflated_solve, auto &conv, auto &failure, auto solve ) {
            bool ok;
            try
            {
                ok = solve();
            }
            catch ( const std::exception &e )
            {
                observe( deflated_solve, false, conv, failure, e.what() );
                throw;
            }
            observe( deflated_solve, ok, conv, failure, nullptr );
            return ok;
        };
        auto plain = [&]( const auto &seed ) {
            prepare( seed, *solved );
            return monitored(
                false, *solvers.ordinary.get_convergence_strategy_handle(), solvers.ordinary.last_failure,
                [&] { return solvers.ordinary.solve( f.op.get(), *solved, p ); }
            );
        };
        auto search = [&]( const auto &seed ) {
            prepare( seed, *trial );
            periodic_orbit::orbit_failure failure;
            return monitored( true, *deflated->get_convergence_strategy_handle(), failure, [&] {
                return periodic_orbit::try_orbit_solve<double>(
                    [&] { return deflated->solve( *trial, *solved ); }, &failure
                );
            } );
        };
        auto verify = [&]( auto &anchor ) -> std::optional<double> {
            const auto v = orbit_measurement( check, *solved, p, *residual, anchor, settings );
            if ( !v || !v->valid() )
                return {};
            return v->period;
        };
        return execute( plain, search, verify );
    }

    auto corrected_coordinates()
    {
        // A further physical return can amplify roundoff on an unstable cycle.
        return [this]( const auto &, double, state &z ) {
            f.coords->assign( *solved, z );
            return true;
        };
    }

public:
    template <class Seeds, class Prepare, class Observe = no_newton_observer>
    auto run_at_knot( const Seeds &seeds, Prepare prepare, Observe observe = {} )
    {
        return with_corrections(
            prepare,
            [&]( auto &plain, auto &search, auto &verify ) {
                return knot.run( seeds, *physical, plain, search, verify, corrected_coordinates() );
            },
            observe
        );
    }

    // Restore in the original one-section chart. Old archives kept a subsequent
    // physical crossing, not the Newton coordinates; correct before registering it.
    template <class Observe>
    auto restore_crossing(
        const typename physical_space::vector_type &saved, double period, double period_tol, Observe observe
    )
    {
        if ( f.layout->size() != 1 )
            throw std::invalid_argument( "Expected a single fixed section" );
        return with_corrections(
            [&]( int, state &z ) { f.first->restrict( saved, z.comp( 0 ) ); },
            [&]( auto &plain, auto &, auto &verify ) {
                if ( !plain( 0 ) )
                    throw std::runtime_error( "Cannot correct saved orbit" );
                const auto actual = verify( *physical );
                if ( !actual || !( std::abs( *actual - period ) <= period_tol ) )
                    throw std::runtime_error( "Restored orbit failed matching, closure or period check" );
                f.physical->assign_lin_comb( 1., saved, -1., *physical, *scratch );
                if ( !( f.physical->norm( *scratch ) <= settings.closure_tol ) )
                    throw std::runtime_error( "Corrected crossing differs from saved orbit" );
                const auto admission =
                    knot.activate_verified( *physical, f.pilot_parameter, *actual, corrected_coordinates() );
                if ( !admission.active() )
                    throw std::runtime_error( "Cannot resolve verified crossing as a chart exclusion" );
                return admission;
            },
            observe
        );
    }

    template <class Seeds, class Prepare, class Trace>
    auto run( const Seeds &seeds, Prepare prepare, Trace trace )
    {
        return with_corrections( prepare, [&]( auto &plain, auto &search, auto &verify ) {
            return knot.run_and_continue( seeds, *physical, plain, search, verify, rechart_at_knot(), trace );
        } );
    }
    template <class OnVerified = periodic_orbit::no_verified_point_action>
    auto record(
        container::branch_identity id, double p, std::size_t index, const state &z, unsigned max_steps = 40,
        OnVerified action = {}, samples_type *hits = nullptr
    )
    {
        auto verify = [&]( double lambda, const state &point ) {
            return orbit_measurement( check, point, lambda, *residual, *physical, settings );
        };
        id.id += "-M" + std::to_string( f.layout->size() ) + "-root" + std::to_string( index );
        if ( hits )
            hits->begin( id.id );
        auto observe = [&]( auto arm, auto point, double lambda, auto reason, const state &coordinates,
                            const auto &v ) {
            if ( hits )
                hits->on_verified( arm, point, lambda, v.period, *physical );
            action( arm, point, lambda, reason, coordinates, v );
        };
        periodic_orbit::periodic_curve_recorder recorder( id, "RK45", f.layout->size(), verify, observe );
        recorder.set_discovery_source( p, index );
        auto controls      = settings;
        controls.max_steps = max_steps;
        if ( hits )
            controls.observation_knot = hits->parameter();
        const auto        result = drive_archive( f, solvers, recorder, z, p, controls );
        std::stringstream stream;
        recorder.write( stream, result );
        auto data = container::read_periodic_branch( stream );
        if ( hits )
            hits->finish( data );
        return data;
    }
};
}
#endif
