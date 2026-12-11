#include "periodic_flights.h"
#include "periodic_snapshot_discovery.h"
#include <main/periodic_orbit/discovery.h>
#include <periodic_orbit/recurrence_seed.h>
#include <common/gpu_file_operations.h>
#include <containers/curve_helper_container.h>
#include <containers/bifurcation_diagram_curve.h>
#include <containers/bifurcation_diagram.h>
#include <containers/bifurcation_diagram/diagram_archive.h>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace
{
using namespace ks1d_model::periodic;
using json   = nlohmann::json;
using buffer = nmfd::detail::vector_wrap<physical_space, true, true>;
namespace fs = std::filesystem;

void save( const fs::path &path, const json &data )
{
    std::ofstream out;
    out.exceptions( std::ios::badbit | std::ios::failbit );
    out.open( path );
    out << data.dump( 2 ) << '\n';
    out.close();
}

void read_anchor( const json &j, const physical_space &space, X &x, json &report )
{
    using files  = gpu_file_operations<physical_space>;
    using helper = container::curve_helper_container<physical_space>;
    using curve  = container::bifurcation_diagram_curve<physical_space, files, log_t, rate, rate, void, helper>;
    container::bifurcation_diagram<physical_space, files, log_t, rate, rate, void, curve, helper> diagram;
    fs::path   project = j.at( "project" ).get<std::string>();
    const auto status =
        container::load_diagram_archive( ( project / j.at( "archive" ).get<std::string>() ).string(), diagram );
    if ( !status.succeeded() )
        throw std::runtime_error( "Stationary archive: " + status.message );
    const auto &branch = diagram.archived_curve( j.at( "curve" ).get<std::size_t>() );
    const auto &points = branch.archived_points();
    auto        i      = j.at( "point" ).get<std::size_t>();
    const auto &p      = points.at( i );
    if ( !p.is_data_avaliable || p.lambda != j.at( "at" ).get<double>() )
        throw std::runtime_error( "Selected archive point is not a saved state at the requested knot" );
    const auto    file = fs::path( std::to_string( branch.get_curve_number() ) ) / std::to_string( p.id_file_name );
    std::ifstream input( project / file );
    std::vector<double> values( space.size() );
    for ( auto &v : values )
        if ( !( input >> v ) || !std::isfinite( v ) )
            throw std::runtime_error( "Invalid/truncated stationary state: " + file.string() );
    if ( !( input >> std::ws ).eof() )
        throw std::runtime_error( "Grid differs from saved stationary state" );
    space.set( values.data(), x ); // Archive I/O only, before starting the integration.
    if ( p.vector_norms.empty() ||
         std::abs( space.norm_l2( x ) - p.vector_norms[0] ) > 1e-9 * ( 1 + p.vector_norms[0] ) )
        throw std::runtime_error( "Saved state disagrees with stationary archive observable" );
    report["source"] = {
        { "curve", branch.get_curve_number() }, { "point", i }, { "parameter", p.lambda }, { "file", file.string() }
    };
}

struct perturb_modes
{
    double             *x, amplitude;
    __DEVICE_TAG__ void operator()( std::ptrdiff_t i ) const
    {
        double k = i + 1;
        x[i] += amplitude / ( k * k );
    }
};

void discover( const json &j, json &report )
{
    model             m{ j.at( "grid" ), j.at( "a" ), j.at( "b" ), j.at( "high_precision" ) };
    auto              s = m.make_space( m.grid / 2 - 1 );
    const double      p = j.at( "at" ), h = j.at( "dt" ), warmup = j.at( "warmup" );
    const std::size_t budget = j.at( "flight_steps" );
    auto              r      = m.rhs( s, p );
    buffer            initial( *s ), transient( *s ), work( *s );
    read_anchor( j, *s, *initial, report );
    r->evaluate_rate( *initial, *work );
    const double residual         = s->norm( *work );
    report["stationary_residual"] = residual;
    if ( !( residual < 1e-7 ) )
        throw std::runtime_error( "Source is not a stationary solution at the requested knot" );
    if ( j.at( "seeds" ) == "unstable-stationary" )
    {
        if ( j.at( "unstable_dimension" ).is_null() )
        {
            if ( !( s->norm( *initial ) == 0 && p > m.b ) )
                throw std::runtime_error(
                    "No exact unstable stability sample; analytical fallback only covers unstable zero"
                );
            report["stability_source"] = "analytical_zero";
        }
        else
            report["stability_source"] = "stationary_stability_sample";
    }
    physical_space::backend_type::for_each_type{}(
        perturb_modes{ ( *initial ).raw_ptr(), j.at( "perturbation" ) }, s->size()
    );
    using integrator = nmfd::time_steppers::integration::time_integrator<physical_space, rk>;
    integrator pilot( s, step( s, r, h ), integrator::params{ j.at( "warmup_steps" ).get<std::size_t>() } );
    pilot.set_time_interval( 0., warmup );
    pilot.apply( *initial, *transient );
    if ( pilot.get_status() != nmfd::time_steppers::integration_status::completed )
        throw std::runtime_error( "Transient integration did not reach warmup time" );
    r->evaluate_rate( *transient, *work );
    if ( !( s->norm( *work ) > 1e-8 ) )
        throw std::runtime_error( "No moving trajectory after warmup" );
    flight::params limits;
    limits.maximum_steps = budget;
    flight               map( s, step( s, r, h ), std::make_shared<policy>( s ), limits, r );
    flight::request_type request;
    request.target                      = std::make_shared<plane>( s, *transient, *work );
    request.start_time                  = warmup;
    request.end_time                    = warmup + j.at( "search_time" ).get<double>();
    request.rule.minimum_crossing_speed = 1e-10;
    periodic_orbit::recurrence_seed_search search( s );
    const auto rec = search.find( map, request, *transient, p, { h, request.end_time - warmup, 1e-6, 64 }, *initial );
    report["crossings"] = rec.crossings;
    if ( rec.last_distance )
        report["last_return_distance"] = *rec.last_distance;
    if ( !rec.candidate )
        throw std::runtime_error( "No consecutive oriented recurrence within search limits" );
    const double T             = rec.candidate->period;
    report["candidate_period"] = T;
    periodic_orbit::automatic_layout<physical_space, rk, rate> builder(
        s, step( s, r, h ), r, std::make_shared<policy>( s ),
        std::make_shared<periodic_orbit::euclidean_section_metric<physical_space>>( s )
    );
    periodic_orbit::placement_params<double> layout;
    layout.sections                  = j.at( "sections" );
    layout.maximum_pilot_steps       = budget;
    layout.maximum_endpoint_distance = 1e-5;
    const auto placed                = builder.build( *initial, { 0., T, nullptr }, layout );
    if ( !placed.succeeded() )
        throw std::runtime_error( "Could not validate pilot section layout" );
    flights f( m, s, placed.layout, p, T, h, budget );
    request.target     = f.layout->at( 0 ).section;
    request.start_time = 0;
    request.end_time   = 0;
    periodic_workflow::archive_trace_settings controls{
        j.at( "lower" ), j.at( "upper" ), j.at( "ds" ), budget, 1e-7, j.at( "branch_steps" ), 1e-9
    };
    periodic_workflow::discovered_branch batch( f, map, request, h, controls, { 1e-9, 1e-7, 1e-7, 1e-6 }, 1e-9 );
    auto                                 trace = [&]( double lambda, std::size_t index, const flights::state &z ) {
        const auto data = batch.record(
            { "periodic", "symmetric_KS1D", j.at( "discretization" ), "lambda", "l2_norm", "rms" }, lambda, index, z,
            controls.max_steps
        );
        const std::string file = data.at( "id" ).get<std::string>() + ".json";
        save( file, data );
        report["branches"].push_back( file );
        const auto &arms = data.at( "segments" );
        return data.at( "trace_complete" ) == true && data.at( "all_points_verified" ) == true && arms.size() == 2 &&
               arms[0].at( "endpoint" ) == "boundary_min" && arms[1].at( "endpoint" ) == "boundary_max";
    };
    const auto result =
        batch.run( std::array<int, 1>{ 0 }, [&]( int, auto &z ) { f.coords->assign_scalar( 0., z ); }, trace );
    if ( !result.discovery_complete || result.launches.size() != 1 || !result.launches.front().trace_complete )
        throw std::runtime_error(
            "Orbit correction, independent verification or continuation incomplete (seed outcome " +
            std::to_string( int( result.attempts.at( 0 ).outcome ) ) + ")"
        );
}
}

int main()
{
    json report{ { "status", "incomplete" }, { "branches", json::array() } };
    try
    {
        const auto config = json::parse( std::cin );
        if ( config.value( "mode", std::string{} ) == "fixed-knot" )
            discover_from_snapshot( config, report );
        else
            discover( config, report );
        report["status"] = "complete";
    }
    catch ( const std::exception &e )
    {
        report["error"] = e.what();
        std::cerr << e.what() << '\n';
    }
    save( "discovery.json", report );
    return report["status"] == "complete" ? 0 : 1;
}
