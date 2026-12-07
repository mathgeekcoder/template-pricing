// pessoa logic adapted from:
// 
// A Pessoa, R Sadykov, E Uchoa, F Vanderbeck. https://inria.hal.science/hal-01077984v4/document
// Automation and combination of linear - programming based stabilization techniques in column generation. 2014.
#pragma once
#include "gap/gap_pricing.h"
#include "dantzig.h"

template <typename RmpSolver>
struct PessoaPrice {
    static constexpr const char* name = "Pessoa";

    RmpSolver* _rmp = nullptr;
    GapInstance* _instance = nullptr;
    tf::Executor* _executor = nullptr;
    DantzigPrice<RmpSolver> dantzig;

    double _best_bound = -kHighsInf;
    double alpha = 0.0;
    size_t mis_price = 0;

    std::vector<double> dual_sep, dual_in;
    std::vector<double> g_in;
    std::vector<int> _counts;

    void init(tf::Executor* executor, RmpSolver* rmp, GapInstance* instance) {
        dantzig.init(executor, rmp, instance);
        _rmp = rmp;
        _instance = instance;
		_executor = executor;

        dual_sep.resize(instance->jobs, 0);
        dual_in.resize(instance->jobs, 0);
        g_in.resize(instance->jobs, 0);

		_counts.resize(instance->machines, 0);
    }

    void init_feasible(const std::vector<double>& row_dual) {
		// row_dual is longer than the number of jobs, but we only care about the first part
		std::copy(row_dual.begin(), row_dual.begin() + _instance->jobs, dual_in.begin());
		std::copy(row_dual.begin(), row_dual.begin() + _instance->jobs, dual_sep.begin());
    }

    void update() {
        dantzig.update();
    }

    double best_bound() {
        return _best_bound;
    }

    void update_bound(double bound, const std::vector<double>& duals, const PricingBlockVector<GapPricing>& pricing);

    void debug(std::string algorithm) {}
    double optimize(const std::vector<double>& duals, PricingBlockVector<GapPricing>& pricing, std::vector<double>& reduced_costs);
    double avg_calls() { return std::accumulate(_counts.begin(), _counts.end(), 0.0) / _counts.size(); }
};