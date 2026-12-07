#include "pessoa.h"


namespace {
    double norm_n(const std::vector<double>& a, size_t n) {
        double norm = 0;
        for (size_t i = 0; i < n; ++i) {
            norm += a[i] * a[i];
        }
        return std::sqrt(norm);
    }

    double norm_n(const std::vector<double>& a, const std::vector<double>& b, size_t n) {
        double norm = 0;
        for (size_t i = 0; i < n; ++i) {
            norm += (a[i] - b[i]) * (a[i] - b[i]);
        }
        return std::sqrt(norm);
    }
};

template <typename RmpSolver>
void PessoaPrice<RmpSolver>::update_bound(double bound, const std::vector<double>& duals, const PricingBlockVector<GapPricing>& pricing) {
    if (bound > _best_bound) {
        _best_bound = bound;

        std::copy(duals.begin(), duals.begin() + _instance->jobs, dual_in.begin());
        std::fill(g_in.begin(), g_in.end(), 1);

        for (int m = 0; m < _instance->machines; ++m) {
            // always skip last index, which is the convexity index
            for (auto it = pricing[m].solution.begin(), end = std::prev(pricing[m].solution.end()); it != end; ++it) {
                --g_in[*it];
            }
        }
    }
}


template <typename RmpSolver>
double PessoaPrice<RmpSolver>::optimize(const std::vector<double>& dual_out, PricingBlockVector<GapPricing>& pricing, std::vector<double>& reduced_costs) {
	std::fill(_counts.begin(), _counts.end(), 1);
    tf::IndexRange range(0, _instance->machines, 1);

    // initialize if not set
    if (_best_bound == -kHighsInf) {
        std::fill(_counts.begin(), _counts.end(), 2);
        tf::Taskflow taskflow;

        auto optimize = taskflow.for_each_by_index(range, [&](tf::IndexRange<int> subrange) {
            std::vector<double> obj(_instance->jobs);

            for (int m = subrange.begin(); m < subrange.end(); m += subrange.step_size()) {
                const auto& costs = _instance->costs[m];

                for (int j = 0; j < _instance->jobs; ++j) {
                    obj[j] = dual_in[j] - costs[j];
                }

                reduced_costs[m] = pricing[m].optimize(obj, 0);
				pricing[m].solution.push_back(_instance->jobs + m);
            }
        });

        _executor->run(std::move(taskflow)).wait();
		update_bound(sum(dual_in, 0.0) - sum(reduced_costs, 0.0), dual_in, pricing);
	}

    double optimal_pricing = dantzig.optimize(dual_out, pricing, reduced_costs);
    update_bound(sum(dual_out, 0.0) - sum(reduced_costs, 0.0), dual_out, pricing);

    if (optimal_pricing < 1e-6)
        return optimal_pricing;

	const int JOBS = _instance->jobs;

    int k = 1;
    double alpha_tilde = 0;
    double beta = 0;
	std::vector<double> pi_0 = dual_in;  // take a copy in case dual_in is updated
    std::vector<double> rc_sep(_instance->machines, 0);

    tf::Taskflow taskflow;

    auto init = taskflow.emplace([&]() {});

    auto update = taskflow.emplace([&]() {
        if (k > 1) {
            ++mis_price;
        }

        alpha_tilde = (k < 10 && alpha > 1e-3) ? std::max(0.0, 1 - k * (1 - alpha)) : 0;
        beta = 0;

        // stabilize duals for pricing
        if (norm_n(g_in, JOBS) == 0 || k > 1) {
            for (int row = 0; row < JOBS; ++row) {
                dual_sep[row] = alpha_tilde * pi_0[row] + (1 - alpha_tilde) * dual_out[row];
            }
        }
        else {
            // step 1. pi_tilde
            std::vector<double> pi_tilde(JOBS);

            for (int row = 0; row < JOBS; ++row) {
                pi_tilde[row] = alpha_tilde * pi_0[row] + (1 - alpha_tilde) * dual_out[row];
            }

            // step 2. pi_g
            std::vector<double> pi_g(JOBS);
            double g = norm_n(dual_out, pi_0, JOBS) / norm_n(g_in, JOBS);

            for (int row = 0; row < JOBS; ++row) {
                pi_g[row] = pi_0[row] + g * g_in[row];
            }

            // step 2.5. 
            // beta = cos(angle between (dual_out - dual_in) and (pi_g - dual_in))
            double dp = 0;
            for (int row = 0; row < JOBS; ++row) {
                dp += (dual_out[row] - pi_0[row]) * (pi_g[row] - pi_0[row]);
            }
            beta = std::clamp(dp / (norm_n(dual_out, pi_0, JOBS) * norm_n(pi_g, pi_0, JOBS)), 0.0, 1.0);  // (0, 1]
			if (std::isnan(beta)) beta = 0.0;

            // step 3. rho
            std::vector<double> rho(JOBS);
            for (int row = 0; row < JOBS; ++row) {
                rho[row] = beta * pi_g[row] + (1 - beta) * dual_out[row];
            }

            // step 4. dual_sep
            double coeff = norm_n(pi_tilde, pi_0, JOBS) / norm_n(rho, pi_0, JOBS);

            for (int row = 0; row < JOBS; ++row) {
                dual_sep[row] = std::max(0.0, pi_0[row] + coeff * (rho[row] - pi_0[row]));
            }
        }
	});


    // optimal pricing for bounds
    auto optimize = taskflow.for_each_by_index(range, [&](tf::IndexRange<int> subrange) {
        std::vector<double> obj(JOBS);

        for (int m = subrange.begin(); m < subrange.end(); m += subrange.step_size()) {
			const auto& costs = _instance->costs[m];

            for (int j = 0; j < JOBS; ++j) {
                obj[j] = dual_sep[j] - costs[j];
            }

			++_counts[m];
            rc_sep[m] = pricing[m].optimize(obj, 0);

            reduced_costs[m] = dual_out[JOBS + m];
            for (auto j : pricing[m].solution) {
                reduced_costs[m] += dual_out[j] - costs[j];
            }

            pricing[m].solution.push_back(JOBS + m);
        }
    });

    auto check = taskflow.emplace([&]() {
        // check for improved bound
        update_bound(sum(dual_sep, 0.0) - sum(rc_sep, 0.0), dual_sep, pricing);

        // check for any "good" columns
        bool any_out = false;

        for (int m = 0; m < _instance->machines; ++m) {
            any_out |= (reduced_costs[m] > 1e-6);
        }

        if (any_out == true || (alpha_tilde == 0.0 && beta == 0.0)) {
            return 1;
        }

        ++k;
		return 0;
    });

    auto finalize = taskflow.emplace([&]() {
        // Only adjust alpha if no mispricing
        if (k == 1) {
            // Directional derivative at separation point: g_sep[j] = 1 - (# times job j is covered)
            double v = 0;
            for (int j = 0; j < JOBS; ++j) {
                v += dual_out[j] - pi_0[j];
            }

            for (int m = 0; m < _instance->machines; ++m) {
                for (auto it = pricing[m].solution.begin(), end = std::prev(pricing[m].solution.end()); it != end; ++it) {
                    v -= dual_out[*it] - pi_0[*it];
                }
            }

            // alpha in [0, 1)
            alpha = v > 0 ? std::max(0.0, alpha - 0.1)                          // ascent continues -> step further
                          : std::min(1.0 - 1e-4, alpha + (1.0 - alpha) * 0.1);  // overshoot -> stabilize more
        }
    });


    // Configure task pipeline and execute
	init.precede(update);
    update.precede(optimize);
    optimize.precede(check);
    check.precede(update, finalize);

	_executor->run(std::move(taskflow)).wait();

    return optimal_pricing;
}

template class PessoaPrice<Highs>;

#ifdef SUPPORT_GUROBI

template class PessoaPrice<GurobiHighs>;

#endif