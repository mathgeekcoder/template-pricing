#include "lagrange_template.h"
#include "taskflow/taskflow.hpp"
#include "taskflow/algorithm/for_each.hpp"

template <typename RmpSolver>
double LagrangeTemplatePrice<RmpSolver>::optimize(const std::vector<double>& duals, PricingBlockVector<GapPricing>& pricing, std::vector<double>& reduced_costs) {
    std::vector<double> rc(_instance->machines, 0);

    tf::Taskflow taskflow;
	tf::IndexRange range(0, _instance->machines, 1);

    taskflow.for_each_by_index(range, [&](tf::IndexRange<int> subrange) {
        std::vector<double> obj(_instance->jobs);

        for (int m = subrange.begin(); m < subrange.end(); m += subrange.step_size()) {
            for (int j = 0; j < _instance->jobs; ++j) {
                obj[j] = duals[j] - _instance->costs[m][j];
            }

            _counts[m] = 1;

            // optimal pricing for bounds
            double offset = duals[_instance->jobs + m];
            rc[m] = pricing[m].optimize(obj, offset);
            reduced_costs[m] = rc[m];

            if (reduced_costs[m] > 1e-6) {
                reduced_costs[m] = optimize_lagrangian(_template[m], obj, offset, pricing[m], _mu[m]);
            }

            pricing[m].solution.push_back(_instance->jobs + m);
        }
    });

	_executor->run(std::move(taskflow)).wait();

    double optimal_pricing = 0.0;

    for (int m = 0; m < _instance->machines; ++m)
        optimal_pricing += rc[m] > 1e-6 ? rc[m] : 0.0;

	_best_bound = std::max(_best_bound, _rmp->getObjectiveValue() - std::accumulate(rc.begin(), rc.end(), 0.0));
    return optimal_pricing;
}

template <typename RmpSolver>
double LagrangeTemplatePrice<RmpSolver>::optimize_lagrangian(const std::vector<double>& template_obj, const std::vector<double>& obj, double offset, GapPricing& pricer, double& hi_mu) {
    double best_tx = -_instance->jobs;
    double best_rc = 0;

    std::vector<HighsInt> best_solution;
    std::vector<double> tmpProfit(_instance->jobs);

    int machine = &hi_mu - &_mu[0];

    // solution corresponding to max reduced cost
    // assumes that hi_rc > 1e-6
    double hi_tx = sum(pricer.solution, 0.0, template_obj);
    double hi_rc = sum(pricer.solution, offset, obj);

    // approximate solution for max template objective
    double lo_mu = 0;
    double lo_tx = 0;
    double lo_rc = offset;

    for (int j = 0; j < _instance->jobs; ++j) {
        if (template_obj[j] > 0) {
            lo_tx += template_obj[j];
            lo_rc += obj[j];
        }
    }

    if (lo_rc > 1e-6) {
        // set solution to the one corresponding to lo_rc
        pricer.solution.clear();
        for (int j = 0; j < _instance->jobs; ++j) {
            if (template_obj[j] > 0) {
                pricer.solution.push_back(j);
            }
        }

		return lo_rc;
    }

	// inflate to avoid numerical issues near convergence 
    // otherwise 0 < rc < 1e-6 can occur
    double ub_tx = lo_tx;
    double max_mu = (ub_tx - hi_tx + 1e-6) / (hi_rc - 1e-6);

    // try 2 * last mu once, then max_mu if not feasible
    for (auto est_mu : { hi_mu * 2, max_mu }) {
        for (int j = 0; j < _instance->jobs; ++j) {
            tmpProfit[j] = template_obj[j] + est_mu * obj[j];
        }

        _counts[machine]++;
        pricer.optimize(tmpProfit, 0.0);

        double tx = sum(pricer.solution, 0.0, template_obj);
        double rc = sum(pricer.solution, offset, obj);

        if (rc > 1e-6) {
            hi_tx = best_tx = tx;
            hi_rc = best_rc = rc;
            hi_mu = est_mu;
            break;
        }

        lo_mu = est_mu;
		lo_tx = tx;
        lo_rc = rc;
    }

	// shouldn't occur since calling functions perform checks, but just in case
    if (hi_mu == kHighsInf) {
        hi_mu = max_mu;
        return -kHighsInf;
    }

    best_solution.swap(pricer.solution);
    double est_mu;

	// binary search for best mu
//    while (hi_mu - lo_mu > 1e-6 && best_tx < ub_tx) {
    while (hi_mu - lo_mu > 1e-6 * std::max(1.0, hi_mu) && best_tx < ub_tx) {
        est_mu = (lo_tx - hi_tx + 1e-9) / (hi_rc - lo_rc);

        if (hi_mu < est_mu + 1e-6 || est_mu < lo_mu + 1e-6) {
            break;
        }

        for (int i = 0; i < _instance->jobs; ++i) {
            tmpProfit[i] = template_obj[i] + est_mu * obj[i];
        }

        // fast approximate - can sometimes find better solutions
        pricer.approx(tmpProfit, 0.0);
        double approx_rc = sum(pricer.solution, offset, obj);

        if (approx_rc > 1e-6) {
            double approx_tx = sum(pricer.solution, 0.0, template_obj);

            if (best_tx < approx_tx || best_tx == approx_tx && best_rc < approx_rc) {
                best_tx = approx_tx;
                best_rc = approx_rc;
                best_solution.swap(pricer.solution);
            }
        }

        // optimal
        _counts[machine]++;
        pricer.optimize(tmpProfit, 0.0);

        double tx = sum(pricer.solution, 0.0, template_obj);
        double rc = sum(pricer.solution, offset, obj);

        if (rc <= 1e-6) {
            lo_mu = est_mu;
            lo_tx = tx;
            lo_rc = rc;
        }
        else {
            hi_mu = est_mu;
            hi_tx = tx;
            hi_rc = rc;

            if (best_tx < tx || best_tx == tx && best_rc < rc) {
                best_tx = tx;
                best_rc = rc;
                best_solution.swap(pricer.solution);
            }
        }
    }

    pricer.solution.swap(best_solution);
    return best_rc;
}

template class LagrangeTemplatePrice<Highs>;

#ifdef SUPPORT_GUROBI

template class LagrangeTemplatePrice<GurobiHighs>;

#endif