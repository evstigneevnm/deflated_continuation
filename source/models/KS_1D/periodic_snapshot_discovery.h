#pragma once

#include "periodic_flights.h"
#include <main/periodic_orbit/discovery.h>
#include <symmetry/finite_action_registry.h>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace ks1d_model::periodic
{
inline const char *outcome_name( periodic_orbit::seed_outcome outcome )
{
    using o = periodic_orbit::seed_outcome;
    switch ( outcome )
    {
    case o::correction_failed:
        return "correction_failed";
    case o::verification_failed:
        return "verification_failed";
    case o::duplicate:
        return "duplicate";
    case o::inconclusive:
        return "inconclusive";
    case o::activated:
        return "activated";
    case o::activation_failed:
        return "activation_failed";
    }
    throw std::logic_error( "Unknown discovery outcome" );
}

inline void discover_from_snapshot( const nlohmann::json &j, nlohmann::json &report )
{
    using buffer      = nmfd::detail::vector_wrap<physical_space, true, true>;
    using layout_type = matching::layout_type;
    model             m{ j.at( "grid" ), j.at( "a" ), j.at( "b" ), false };
    const double      p = j.at( "at" ), h = j.at( "dt" ), horizon = j.at( "expected_flight" );
    const std::size_t budget = j.at( "flight_steps" );
    const auto       &seeds  = j.at( "seeds" );
    const auto        empty  = nlohmann::json::array();
    const auto       &known  = j.contains( "known_orbits" ) ? j.at( "known_orbits" ) : empty;
    if ( m.grid < 8 || m.grid % 2 || !std::isfinite( h ) || !std::isfinite( horizon ) ||
         !( h > 0 && horizon > 0 && horizon / h < double( budget ) ) || !seeds.is_array() || seeds.empty() ||
         seeds.size() > 64 || !known.is_array() )
        throw std::invalid_argument( "Invalid fixed-knot configuration" );
    auto   s = m.make_space( m.grid / 2 - 1 );
    buffer center( *s ), normal( *s ), trial( *s );
    auto   load = [&]( const auto &values, X &x ) {
        auto host = values.template get<std::vector<double>>();
        if ( host.size() != s->size() ||
             !std::all_of( host.begin(), host.end(), []( double v ) { return std::isfinite( v ); } ) )
            throw std::invalid_argument( "Invalid Fourier vector" );
        s->set( host.data(), x );
    };
    load( j.at( "center" ), *center );
    load( j.at( "normal" ), *normal );
    auto section = std::make_shared<plane>( s, *center, *normal );
    auto layout  = std::make_shared<layout_type>(
        std::vector<layout_type::node>{ { section, 0., horizon, 0, std::size_t( std::ceil( horizon / h ) ) } }, section
    );
    flights        f( m, s, layout, p, horizon, h, budget );
    auto           rhs = m.rhs( s, p );
    flight::params limits;
    limits.maximum_steps = budget;
    flight               map( s, step( s, rhs, h ), std::make_shared<policy>( s ), limits, rhs );
    flight::request_type request;
    request.target                      = section;
    request.rule.minimum_crossing_speed = 1e-10;
    symmetry::finite_action_registry<physical_space> actions( s );
    rhs->configure_finite_symmetry_actions( actions );
    const double period_tol = 1e-9;
    periodic_workflow::archive_trace_settings controls{ p, p, 0., budget, 1e-7, 0, 1e-9 };
    periodic_workflow::discovered_branch      batch(
        f, map, request, h, controls, { period_tol, 1e-7, 1e-7, 1e-6 }, 1e-9,
        actions.size() * ( known.size() + seeds.size() )
    );
    report["mode"]      = "fixed-knot";
    report["parameter"] = p;
    report["attempts"]  = nlohmann::json::array();
    report["orbits"]    = nlohmann::json::array();
    report["restored"]  = 0;
    report["symmetry_actions"] = actions.action_names();
    report["symmetry_images"] = nlohmann::json::array();
    report["restored_sources"] = nlohmann::json::array();
    if ( j.contains( "resumed_from" ) )
        report["resumed_from"] = j.at( "resumed_from" );
    report["newton_history"] = "newton_history.jsonl";
    std::ofstream history;
    history.exceptions( std::ios::badbit | std::ios::failbit );
    history.open( "newton_history.jsonl" );
    auto history_for = [&]( nlohmann::json entry ) {
        entry["active_before"] = batch.catalog().size();
        return [&, entry](
                   bool deflated, bool ok, auto &conv, const periodic_orbit::orbit_failure &failure, const char *error
               ) mutable {
            entry["solver"]           = deflated ? "deflated" : "ordinary";
            entry["converged"]        = ok;
            entry["tolerance"]        = conv.tol();
            entry["initial_residual"] = nullptr;
            if ( conv.get_number_of_iterations() )
                entry["initial_residual"] = conv.rel_tol_base();
            entry["update_residuals"] = *conv.get_norms_history_handle();
            // An interrupted section evaluation has no terminal Newton status.
            entry["status_code"] = nullptr;
            if ( error )
                entry["error"] = error;
            else if ( failure.status == periodic_orbit::section_status::idle )
                entry["status_code"] = conv.get_result_status();
            else
            {
                entry["flight_status_code"] = static_cast<int>( failure.status );
                entry["section"]            = failure.section;
            }
            history << entry.dump() << std::endl;
        };
    };
    auto save_root = [&]( std::size_t idx, double period, const X &x ) {
        std::vector<double> host( s->size() );
        s->get( x, host.data() ); // Explicit verified-orbit output only.
        const auto    file = "orbit-" + std::to_string( idx ) + ".txt";
        std::ofstream out;
        out.exceptions( std::ios::failbit | std::ios::badbit );
        out.open( file );
        out << std::setprecision( 17 );
        for ( auto v : host )
            out << v << '\n';
        out.close();
        report["orbits"].push_back( { { "index", idx }, { "period", period }, { "file", file } } );
    };
    // Newton excludes chart roots, whereas the archive publishes one representative per spatial orbit class.
    std::vector<std::size_t> owners;
    buffer shifted( *s ), crossing( *s );
    auto publish_class = [&]( std::size_t exclusion, double period, const X &anchor ) {
        const auto id = report["orbits"].size();
        if ( exclusion != owners.size() )
            throw std::logic_error( "Noncontiguous representative exclusion" );
        owners.push_back( id );
        for ( std::size_t a = 1; a < actions.size(); ++a )
        {
            actions.apply( a, anchor, *shifted );
            auto req = request;
            req.end_time = period + period_tol;
            const auto hit = map.evaluate( *shifted, req, *crossing );
            nlohmann::json image{ { "root_index", id }, { "action", actions.name( a ) }, { "flight_time", hit.time } };
            if ( hit.status == periodic_orbit::section_status::flight_limit && hit.time == req.end_time )
                image["status"] = "no_oriented_crossing";
            else
            {
                if ( hit.status != periodic_orbit::section_status::located )
                    throw std::runtime_error( "Cannot locate symmetry image: " + actions.name( a ) +
                                              ", flight status=" + std::to_string( int( hit.status ) ) );
                const auto admission = batch.restore_crossing(
                    *crossing, period, period_tol,
                    history_for( { { "operation", "symmetry_image" }, { "root_index", id }, { "action", actions.name( a ) } } )
                );
                const auto index = admission.root_index.value();
                if ( admission.decision == periodic_orbit::orbit_admission::inserted )
                {
                    if ( index != owners.size() )
                        throw std::logic_error( "Noncontiguous symmetry exclusion" );
                    owners.push_back( id );
                    image["status"] = "added_exclusion";
                }
                else
                {
                    if ( owners.at( index ) != id )
                        throw std::runtime_error( "Symmetry image conflicts with an existing orbit class" );
                    image["status"] = "same_exclusion";
                }
                image["exclusion_index"] = index;
            }
            report["symmetry_images"].push_back( std::move( image ) );
        }
        save_root( id, period, anchor );
    };
    for ( const auto &root : known )
    {
        const auto idx = report["restored_sources"].size();
        if ( root.at( "index" ) != idx )
            throw std::invalid_argument( "Invalid restore order" );
        const double period = root.at( "period" );
        load( root.at( "state" ), *trial );
        std::cout << "Restoring orbit " << idx << " at lambda=" << p << std::endl;
        const auto admission = batch.restore_crossing(
            *trial, period, period_tol, history_for( { { "operation", "restore" }, { "source_index", idx } } )
        );
        const auto index = admission.root_index.value();
        if ( admission.decision == periodic_orbit::orbit_admission::inserted )
            publish_class( index, period, *trial ); // Preserve the original representative across restarts.
        report["restored_sources"].push_back( { { "source_index", idx }, { "root_index", owners.at( index ) } } );
        report["restored"] = report["orbits"].size();
    }
    for ( const auto &seed : seeds )
    {
        load( seed.at( "state" ), *trial ); // One input transfer, outside Newton.
        std::cout << "Trying t=" << seed.at( "time" ) << " estimated period=" << seed.at( "period" )
                  << " active=" << batch.catalog().size() << std::endl;
        const auto attempt =
            batch
                .run_at_knot(
                    std::array<int, 1>{ 0 }, [&]( int, auto &z ) { f.first->restrict( *trial, z.comp( 0 ) ); },
                    history_for(
                        { { "operation", "discovery" },
                          { "attempt", report["attempts"].size() },
                          { "seed_time", seed.at( "time" ) } }
                    )
                )
                .front();
        const char *name = outcome_name( attempt.outcome );
        report["attempts"].push_back(
            { { "time", seed.at( "time" ) },
              { "period_guess", seed.at( "period" ) },
              { "return_distance", seed.at( "distance" ) },
              { "active_before", attempt.active_before },
              { "outcome", name } }
        );
        std::cout << "seed t=" << seed.at( "time" ) << " active=" << attempt.active_before << ": " << name << std::endl;
        if ( attempt.outcome == periodic_orbit::seed_outcome::activation_failed )
            throw std::runtime_error( "Verified orbit could not be activated for deflation" );
        if ( attempt.outcome == periodic_orbit::seed_outcome::activated )
        {
            const auto &orbit = batch.catalog().at( *attempt.root_index );
            publish_class( *attempt.root_index, orbit.period(), orbit.state() );
        }
        if ( attempt.root_index )
        {
            report["attempts"].back()["exclusion_index"] = *attempt.root_index;
            report["attempts"].back()["root_index"] = owners.at( *attempt.root_index );
        }
    }
    report["active_exclusions"] = owners.size();
    if ( batch.catalog().size() == 0 )
        throw std::runtime_error( "No verified periodic orbit in this seed batch" );
}
}
