#pragma once

#include "cuba/core/types.hpp"
#include <string>

namespace cuba {

struct SolverConfig {
    BackendType backend = BackendType::CpuReference;
    LossType loss_type = LossType::L2;
    double loss_scale = 1.0;
    PreconditionerType preconditioner = PreconditionerType::SchurBlockJacobi;

    int max_iterations = 50;
    double initial_lambda = 1e-4;
    double min_lambda = 1e-12;
    double max_lambda = 1e12;
    double lambda_factor = 2.0;
    double diagonal_damping_min = 1e-6;

    // Convergence tolerances
    double gradient_tolerance = 1e-8;
    double function_tolerance = 1e-8;
    double parameter_tolerance = 1e-8;

    // PCG options
    int pcg_max_iterations = 200;
    double pcg_tolerance = 1e-5;

    // Depth and numerical safeguards
    double min_depth = 1e-6;
    bool auto_select_gauge_anchor = true;
    bool verbose = false;
    bool use_implicit_schur = true;
};

const char* toString(BackendType b);
const char* toString(LossType l);
const char* toString(PreconditionerType p);
BackendType parseBackendType(const std::string& s);
LossType parseLossType(const std::string& s);
PreconditionerType parsePreconditionerType(const std::string& s);

}  // namespace cuba
