#pragma once
#include "branch_archive_trace.h"
#include <filesystem>
#include <fstream>
#include <main/periodic_orbit/discovery.h>
namespace orbit_benchmarks
{
using periodic_workflow::discovered_branch;
inline std::filesystem::path discovery_output( int argc, char **argv )
{
    if ( argc == 1 )
        return {};
    if ( argc != 3 || std::string( argv[1] ) != "--write" || !std::filesystem::create_directory( argv[2] ) )
        throw std::invalid_argument( "Expected --write NEW_DIRECTORY" );
    return argv[2];
}

inline void save_discovery_archive( const std::filesystem::path &directory, const nlohmann::json &data )
{
    if ( directory.empty() )
        return;
    std::ofstream out;
    out.exceptions( std::ios::failbit | std::ios::badbit );
    out.open( directory / ( data.at( "id" ).get<std::string>() + ".json" ) );
    out << data << '\n';
    out.close();
}


}
