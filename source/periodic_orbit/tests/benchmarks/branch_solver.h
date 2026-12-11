#pragma once
#include "../newton_test_support.h"
#include <main/periodic_orbit/branch_corrections.h>
namespace orbit_benchmarks
{
using periodic_workflow::branch_corrections;
template <class Setup>
struct branch_solver : branch_corrections<Setup>
{
    using base = branch_corrections<Setup>;
    using typename base::alg;
    using typename base::orbit;
    using typename base::space;
    using predictor = continuation::predictor_adaptive<space, typename alg::log>;
    using system_type =
        continuation::system_operator_continuation<space, orbit, orbit, typename alg::linear, typename alg::log>;
    using advance = continuation::advance_solution<
        space, typename alg::log, typename base::continuation_correction_type, typename base::fixed_correction_type,
        orbit, system_type, predictor, typename alg::convergence, typename base::tangent>;

    predictor   pred;
    system_type sys;
    advance     driver;
    explicit branch_solver( Setup &s, double ds = .05, double tol = 1e-10, unsigned iterations = 12 )
        : base( s, tol, iterations ), pred( s.coords.get(), &this->log, ds, ds ),
          sys( s.coords.get(), &this->log, s.op.get(), nullptr ),
          driver(
              s.coords.get(), &this->log, &sys, this->coupled.get(), &this->ordinary, &pred,
              this->newton->get_convergence_strategy_handle()
          )
    {
        driver.set_tangent_solver( this->tan );
        driver.set_verbose( false );
        sys.set_verbose( false );
    }
};
}
