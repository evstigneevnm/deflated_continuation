#include "KS1D_backend_typedefs.h"
#include <nonlinear_operators/Kuramoto_Sivashinskiy_1D/ks1d_evolution.h>
#include <nmfd/time_steppers/integration/time_integrator.h>
#include <nmfd/time_steppers/integration/time_step_adaptation_constant.h>
#include <nmfd/time_steppers/runge_kutta/explicit_time_step.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace
{
namespace fs = std::filesystem;
namespace ts = nmfd::time_steppers;
using json   = nlohmann::json;
using space  = vec_ops_real;
using X      = space::vector_type;
using rate   = ks1d_orbit::evolution<space, fft_backend_t>;
using fixed  = ts::integration::time_step_adaptation_constant<space>;
using rk     = ts::runge_kutta::explicit_time_step<space, rate, fixed, true>;
using buffer = nmfd::detail::vector_wrap<space, true, true>;

struct options
{
    fs::path              out, initial;
    std::size_t           grid = 32, budget = 10000000;
    double                lambda = NAN, end = NAN, a = 2., b = 4., amplitude = .1, sample = .001;
    std::optional<double> dt;
};

void usage()
{
    std::cout << "Usage: run_ks1d_trajectory.sh --lambda P --end T --out NEW_DIR [options]\n"
                 "  --grid N         Even physical grid size (default 32); odd symmetric subspace\n"
                 "  --a A --b B      Nonlinear and biharmonic coefficients (defaults 2 and 4)\n"
                 "  --dt H           Fixed RK45 physical timestep (default based on linear spectrum)\n"
                 "  --sample-dt S    Time between saved states (default .001); always save t=0 and T\n"
                 "  --initial FILE   N/2-1 imaginary, unnormalized Fourier coefficients as text\n"
                 "  --amplitude A    Initial u(x)=A*sum_{k=1..3} sin(k*x)/k^2 (default .1)\n"
                 "  --max-steps K    Stop incomplete after K solver steps (default 10000000)\n";
}

double number( const std::string &value )
{
    std::size_t  n = 0;
    const double v = std::stod( value, &n );
    if ( n != value.size() || !std::isfinite( v ) )
        throw std::invalid_argument( "Invalid number: " + value );
    return v;
}

std::size_t count( const std::string &value )
{
    std::size_t n{};
    const auto  end = value.data() + value.size();
    const auto  r   = std::from_chars( value.data(), end, n );
    if ( r.ec != std::errc{} || r.ptr != end || !n )
        throw std::invalid_argument( "Invalid count: " + value );
    return n;
}

options parse( int argc, char **argv )
{
    options o;
    bool    amplitude_set = false;
    for ( int i = 1; i < argc; ++i )
    {
        std::string key = argv[i];
        if ( i + 1 == argc )
            throw std::invalid_argument( "Missing value for " + key );
        std::string v = argv[++i];
        if ( key == "--lambda" )
            o.lambda = number( v );
        else if ( key == "--end" )
            o.end = number( v );
        else if ( key == "--grid" )
            o.grid = count( v );
        else if ( key == "--out" )
            o.out = v;
        else if ( key == "--initial" )
            o.initial = v;
        else if ( key == "--a" )
            o.a = number( v );
        else if ( key == "--b" )
            o.b = number( v );
        else if ( key == "--amplitude" )
        {
            o.amplitude   = number( v );
            amplitude_set = true;
        }
        else if ( key == "--dt" )
            o.dt = number( v );
        else if ( key == "--sample-dt" )
            o.sample = number( v );
        else if ( key == "--max-steps" )
            o.budget = count( v );
        else
            throw std::invalid_argument( "Unknown option: " + key );
    }
    if ( !std::isfinite( o.lambda ) || !( o.end > 0 ) || o.out.empty() || o.grid < 8 || o.grid % 2 ||
         o.grid > static_cast<std::size_t>( std::numeric_limits<int>::max() ) || !( o.b > 0 ) || !( o.sample > 0 ) ||
         ( o.dt && !( *o.dt > 0 ) ) || o.end / o.sample >= std::pow( 2., 52 ) )
        throw std::invalid_argument( "Invalid trajectory controls; see --help" );
    if ( amplitude_set && !o.initial.empty() )
        throw std::invalid_argument( "Choose --initial or --amplitude, not both" );
    return o;
}

void write_json( const fs::path &path, const json &data )
{
    auto tmp = path;
    tmp += ".tmp";
    std::ofstream out;
    out.exceptions( std::ios::failbit | std::ios::badbit );
    out.open( tmp );
    out << data.dump( 2 ) << '\n';
    out.close();
    fs::rename( tmp, path );
}

// The external manager observes the pending successful RK step without shortening it.
// Only explicitly requested snapshots are copied out of the integration workspace.
class sampler
{
    std::shared_ptr<space> s_;
    std::shared_ptr<rk>    step_;
    buffer                 interpolated_;
    std::ofstream          file_;
    std::vector<double>    row_;
    double                 spacing_, end_, left_{}, right_{};
    std::size_t            next_ = 1;

public:
    std::size_t frames = 0;
    sampler( std::shared_ptr<space> s, std::shared_ptr<rk> step, const options &o )
        : s_( s ), step_( step ), interpolated_( *s ), row_( s->size() + 1 ), spacing_( o.sample ), end_( o.end )
    {
        file_.exceptions( std::ios::badbit | std::ios::failbit );
        file_.open( o.out / "frames.bin", std::ios::binary );
    }
    void save( double t, const X &x )
    {
        s_->get( x, row_.data() + 1 );
        row_.front() = t;
        if ( !std::all_of( row_.begin(), row_.end(), []( double v ) { return std::isfinite( v ); } ) )
            throw std::runtime_error( "Nonfinite trajectory sample" );
        file_.write( reinterpret_cast<const char *>( row_.data() ), row_.size() * sizeof( double ) ).flush();
        ++frames;
    }
    void set_time_interval( double left, double right )
    {
        left_  = left;
        right_ = right;
    }
    ts::integration_status get_status() const
    {
        return ts::integration_status::running;
    }
    bool apply( const X &, const X &candidate )
    {
        // A rounded cadence point one ulp short of T is the final sample, emitted after commit.
        for ( double t; ( t = next_ * spacing_ ) < std::nextafter( end_, 0. ) && t <= right_; ++next_ )
        {
            if ( t == right_ )
                save( t, candidate );
            else
            {
                step_->get_continuous_integration().evaluate(
                    std::clamp( ( t - left_ ) / step_->get_dt(), 0., 1. ), *interpolated_
                );
                save( t, *interpolated_ );
            }
        }
        return false;
    }
};

void run( const options &o, json &status )
{
    static_assert( sizeof( double ) == 8 && std::numeric_limits<double>::is_iec559 );
    const double k = o.grid / 2 - 1;
    const double h = o.dt.value_or( 1. / std::max( 1., std::abs( o.lambda ) * k * k + o.b * k * k * k * k ) );
    if ( !std::isfinite( h ) || h <= 0 )
        throw std::invalid_argument( "Invalid estimated timestep" );
    auto                s = std::make_shared<space>( o.grid / 2 - 1 );
    buffer              initial( *s ), result( *s );
    std::vector<double> values( s->size(), 0. );
    if ( o.initial.empty() )
        for ( int m = 1; m <= 3; ++m )
            values[m - 1] = -.5 * o.grid * o.amplitude / ( m * m );
    else
    {
        std::ifstream input( o.initial );
        for ( double &v : values )
            if ( !( input >> v ) || !std::isfinite( v ) )
                throw std::runtime_error( "Missing or invalid initial coefficient" );
        if ( !( input >> std::ws ).eof() )
            throw std::runtime_error( "Too many coefficients in initial state" );
    }
    s->set( values.data(), *initial );
    auto rhs  = std::make_shared<rate>( s, o.grid, o.a, o.b, o.lambda );
    auto step = std::make_shared<rk>( s, rhs, std::make_shared<fixed>( fixed::params{ h } ), rk::params{ "RK45" } );
    const std::uint16_t one = 1;
    write_json(
        o.out / "trajectory.json", { { "format", "ks1d_odd_fourier_trajectory" },
                                     { "version", 1 },
                                     { "grid", o.grid },
                                     { "lambda", o.lambda },
                                     { "a", o.a },
                                     { "b", o.b },
                                     { "end", o.end },
                                     { "sample_dt", o.sample },
                                     { "dt", h },
                                     { "max_steps", o.budget },
                                     { "method", "RK45-fixed" },
                                     { "backend", KS1D_BACKEND_NAME },
                                     { "initial_file", o.initial.string() },
                                     { "initial_amplitude", o.initial.empty() ? json( o.amplitude ) : json( nullptr ) },
                                     { "domain_length", 2 * std::acos( -1. ) },
                                     { "dtype", *reinterpret_cast<const unsigned char *>( &one ) ? "<f8" : ">f8" } }
    );
    auto writer = std::make_shared<sampler>( s, step, o );
    writer->save( 0., *initial );
    using integrator = ts::integration::time_integrator<space, rk, sampler>;
    integrator flow( s, step, integrator::params{ o.budget }, writer );
    flow.set_time_interval( 0., o.end );
    flow.apply( *initial, *result );
    status["steps"]      = flow.get_steps();
    status["final_time"] = flow.get_final_time();
    status["frames"]     = writer->frames;
    if ( flow.get_status() != ts::integration_status::completed )
        throw std::runtime_error(
            flow.get_status() == ts::integration_status::attempt_limit_reached
                ? "Step budget exhausted before requested end time"
                : "RK45 integration failed; check dt and state"
        );
    writer->save( o.end, *result );
    status["frames"] = writer->frames;
    status["status"] = "complete";
}
}

int main( int argc, char **argv )
{
    if ( argc == 2 && std::string( argv[1] ) == "--help" )
    {
        usage();
        return 0;
    }
    try
    {
        const auto o = parse( argc, argv );
        if ( !o.out.parent_path().empty() )
            fs::create_directories( o.out.parent_path() );
        if ( !fs::create_directory( o.out ) )
            throw std::runtime_error( "Output already exists: " + o.out.string() );
        json status{ { "status", "running" } };
        write_json( o.out / "status.json", status );
        std::cout << "Trajectory: " << fs::absolute( o.out ) << std::endl;
        try
        {
            run( o, status );
        }
        catch ( const std::exception &e )
        {
            status["status"] = "failed";
            status["error"]  = e.what();
            write_json( o.out / "status.json", status );
            throw;
        }
        write_json( o.out / "status.json", status );
        std::cout << status.dump() << '\n';
        return 0;
    }
    catch ( const std::exception &e )
    {
        std::cerr << "KS1D trajectory: " << e.what() << '\n';
        return 1;
    }
}
