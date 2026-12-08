#include "gap.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <format>

#include "gap_instance.h"
#include "block/column_generation.h"
#include "highs/util/HighsIntegers.h"
#include "highs/parallel/HighsParallel.h"
#include "utils.h"

template <typename RmpSolver>
void GapSolver<RmpSolver>::presolve() {
    // solve LP for template pricing
    _LB = lp.solve();
    lp_iteration_count = lp.iterations;

    auto compact_solution = lp._solution;
    bool all_integer = true;

    for (size_t idx = 0, size = compact_solution.col_value.size(); idx < size && all_integer; ++idx) {
        all_integer &= HighsIntegers::isIntegral(compact_solution.col_value[idx], 1e-6);
    }

    // compact LP is integral optimal, so break
    if (all_integer == true) {
        _UB = _LB;
    }
}

template <typename RmpSolver>
int GapSolver<RmpSolver>::solve() {
    std::string params_json = params.to_json();
    highs::parallel::initialize_scheduler(1);
    total_time.start();
    tbl.write_header();

    HandleCtrlC ctrl_c_handler([&]() {
        if (should_stop) exit(-1);  // force stop

        std::cout << std::format("{} {}: Ctrl-C pressed, stopping...\n", instance.name, _pricer_name);
        should_stop = true;
    });

    presolve();

	if (_UB == _LB) {
        tbl.output(iteration_count, _LB, _UB, "-", "-", "-", "-", "-", total_time.TotalSeconds(), lp_iteration_count, "-", "", 0, "");
        std::cout << std::format("Compact solution is integer optimal.");

		write_log(LogStatus::CompactOptimal, 0, _LB, 0, instance.machines);
        write_log(LogStatus::ValidTermination, 0, _LB, 0, instance.machines);
        return 0;
	}

	// convert pricing variants to concrete types and call solve_impl
    return std::visit([&](auto& farkas_pricer, auto& pricer) -> int {
        return solve_impl(farkas_pricer, pricer);
    }, _farkas, _pricer);
}

template <typename RmpSolver>
template <typename FarkasType, typename PricerType>
int GapSolver<RmpSolver>::solve_impl(FarkasType& farkas_pricer, PricerType& pricer) {
    rmp.reset(new RmpSolver);
    rmp->setOptionValue("output_flag", false);
    rmp->setOptionValue(kPresolveString, "off");
    rmp->setOptionValue("random_seed", params.random_seed);
	rmp->setOptionValue("threads", 1);
	rmp->setOptionValue("simplex_strategy", "4"); // primal simplex
    std::function<HighsInt()> get_lp_iters = [&]() { return rmp->getInfo().simplex_iteration_count; };

    auto model = params.set_partition 
        ? SetPartitionRestrictedProblem(instance.jobs, instance.machines, ObjSense::kMinimize) 
        : SetCoverRestrictedProblem(instance.jobs, instance.machines, ObjSense::kMinimize);

    rmp->passModel(model);
    pricer.init(&_executor, rmp.get(), &instance);

    // initialize pricing
    pricing.init(instance);
    farkas_pricer.init(&_executor, pricer, pricing, lp);

    double optimal_pricing = 0.0;
	int added_columns = 1; // initialize to 1 to avoid NaN in first iteration
    column_management.init(rmp.get(), &instance, params);

    if (!restoreFeasibility(farkas_pricer)) {
		bool time_limit_reached = params.time_limit > 0 && total_time.TotalSeconds() > params.time_limit;

        if (time_limit_reached) {
            write_log(LogStatus::TimeLimit, 0, _LB, 0, instance.machines);
            write_log(LogStatus::ValidTermination, 0, _LB, 0, instance.machines);
        }
        else {
            write_log(LogStatus::UserInterrupt, 0, _LB, 0, instance.machines);
		}

        std::cout << std::format("\n"
            "Inst : {}\n"
            "Price: {}\n"
            "RMP  : {:.3f} s\n"
            "CG   : {:.3f} s\n"
            "Total: {:.3f} s\n"
            "#Cols: {}\n"
            "Pvt/s: {:.2f}\n",
            instance.name, _pricer_name, rmp_time.TotalSeconds(), cg_time.TotalSeconds(), total_time.TotalSeconds(), rmp->getNumCol(), lp_iteration_count / rmp_time.TotalSeconds());

        return 0;
    }

    updateCompactSolution();
    double _rmpLB = rmp->getObjectiveValue();

    tbl.output(iteration_count, _LB, _UB, "-", _rmpLB, "-", basis_size, rmp->getNumCol(), total_time.TotalSeconds(), lp_iteration_count, fractional_count, "", num_inverts, "");
	write_log(LogStatus::Feasible, std::nullopt, _rmpLB, std::nullopt, basis_size, lp_iteration_count / rmp_time.TotalSeconds(), lp_iteration_count / static_cast<double>(rmp->getNumCol()), std::nullopt, num_inverts, std::nullopt);

    // primal simplex for warm-start "add columns"
    pricer.init_feasible(lp._solution.row_dual);  // for pessoa, assume LP duals are a better starting point

    double avg_pivots_per_column = lp_iteration_count / static_cast<double>(rmp->getNumCol()) / static_cast<double>(iteration_count);
	double avg_density = 0.0, avg_pricings = 0.0;
    int feasiblity_iteration_count = iteration_count;

    if (params.nodes > 0) {
        do {
			// Enable for faster time limit termination checks
            if (params.time_limit > 0) {
                rmp->zeroAllClocks();
                rmp->setOptionValue("time_limit", params.time_limit - total_time.TotalSeconds());
            }

rmp_time.start();
            auto status = rmp->run();
            auto modelStatus = rmp->getModelStatus();
rmp_time.pause();

            if (modelStatus != HighsModelStatus::kOptimal && modelStatus != HighsModelStatus::kTimeLimit) {
                std::cout << std::format("{} {}: Error - {}\n", instance.name, _pricer_name, (int)rmp->getModelStatus());
                return -1;
            }
            else if (modelStatus == HighsModelStatus::kTimeLimit) {
                break;
			}

            if constexpr (std::is_same_v<RmpSolver, Highs>) {
                const HighsSimplexStats& stats = rmp->getSimplexStats();

                // HiGHS discards the basis factorization when columns are added, so every master re-solve starts with one 
                // refactorization regardless of the columns added. We report these separately, because they depend only on 
                // the number of CG iterations, not on the columns generated.
                // The remaining refactorizations are largely driven by the number of LP pivots per iteration; which is dependent on
                // the structure of the columns that were added.
				num_inverts += stats.num_invert - ((stats.num_invert > 0) ? 1 : 0);
				//printf("RMP: %d iterations, %d num_invert, %.3f col_aq_density, %.3f row_DSE_density, %d new cols, %.2f %% new col basis\n", stats.iteration_count, stats.num_invert, stats.col_aq_density, stats.row_DSE_density, added_columns, (100.0 * new_column_basis) / added_columns);
            }

			bool has_objective_decreased = (_rmpLB - rmp->getObjectiveValue()) > 1e-4;
            _rmpLB = rmp->getObjectiveValue();
            const auto& solution = rmp->getSolution();

            updateCompactSolution();
            lp_iteration_count += get_lp_iters();
			double lp_iteration_per_column = get_lp_iters() / static_cast<double>(added_columns);

cg_time.start();
            pricer.update();
            optimal_pricing = pricer.optimize(solution.row_dual, pricing, _reduced_costs);
            _LB = std::max(_LB, pricer.best_bound());
cg_time.pause();

            // check before removing/adding columns
            if constexpr (std::is_same_v<RmpSolver, Highs>) {
                const int rows = rmp->getNumRow();
                std::vector<double> rhs(rows);
                std::vector<double> sol(rows);
                std::vector<HighsInt> sol_idx(rows);

                double avg = 0;
                int num_nonzero = 0;

                for (int m = 0; m < instance.machines; ++m) {
                    if (_reduced_costs[m] > 1e-6) {
                        std::fill(rhs.begin(), rhs.end(), 0.0);

                        for (auto row : pricing[m].solution)
                            rhs[row] = 1.0;

                        HighsInt nnz = 0, d = 0;
                        if (rmp->getBasisSolve(rhs.data(), sol.data(), &nnz, sol_idx.data()) == HighsStatus::kOk) {
                            for (int i = 0; i < nnz; ++i) {
                                d += (int)(sol[sol_idx[i]] > 1e-9);
                            }

                            avg += d * 100.0 / rows;
                            ++num_nonzero;
                        }
                    }
                }

                if (num_nonzero > 0) {
                    avg_density = ((iteration_count - 1) * avg_density + avg / num_nonzero) / static_cast<double>(iteration_count);
                }
            }

            // only remove columns if the objective decreased, otherwise we may remove columns that are still useful
            if (has_objective_decreased) {
                column_management.reduce(iteration_count);
            }

            added_columns = add_columns(_reduced_costs);

            double gap = (_UB - std::ceil(_LB - 1e-6)) / _UB;

			// relative gap tolerance or RMP objective <= ceil(LB)
            if (gap < params.gap)
                break;

            // logging
			double pricings_per_it = pricer.avg_calls();
            avg_pricings += pricings_per_it;
            write_log(LogStatus::Iteration, gap * 100, _rmpLB, optimal_pricing, basis_size, lp_iteration_count / rmp_time.TotalSeconds(), lp_iteration_per_column, pricings_per_it, num_inverts, avg_density);

            if (iteration_count % ITERATION_OUTPUT == 0 && total_time.TotalSeconds() - previous_logging_time > ITERATION_TIME) {
                tbl.output(iteration_count, _LB, _UB, gap * 100, _rmpLB, optimal_pricing, basis_size, rmp->getNumCol(), total_time.TotalSeconds(), lp_iteration_count, fractional_count, pricings_per_it, num_inverts, avg_density);
                previous_logging_time = total_time.TotalSeconds();
            }

            ++iteration_count;
            avg_pivots_per_column = ((iteration_count - 1) * avg_pivots_per_column + lp_iteration_per_column) / static_cast<double>(iteration_count);

        } while (added_columns > 0 && (params.time_limit < 0 || total_time.TotalSeconds() < params.time_limit) && !should_stop);
    }

	double lb = std::ceil(_LB - 1e-6);
    double gap = (_UB - lb) / _UB;
    tbl.output(iteration_count, lb, _UB, gap * 100, _rmpLB, optimal_pricing, basis_size, rmp->getNumCol(), total_time.TotalSeconds(), lp_iteration_count, fractional_count, pricer.avg_calls(), num_inverts, avg_density);

	// provide additional status information
	LogStatus last_status = LogStatus::Iteration;

    if (gap < params.gap)
        last_status = LogStatus::Gap;
    else if (added_columns == 0)
        last_status = LogStatus::Optimal;
    else if (params.time_limit > 0 && total_time.TotalSeconds() > params.time_limit)
        last_status = LogStatus::TimeLimit;
    else if (should_stop)
		last_status = LogStatus::UserInterrupt;

	write_log(last_status, std::abs(gap * 100), _rmpLB, optimal_pricing, basis_size, lp_iteration_count / rmp_time.TotalSeconds(), avg_pivots_per_column, avg_pricings / (iteration_count - feasiblity_iteration_count), num_inverts, avg_density);

	// final entry only if not user interrupted
    if (!should_stop) {
        write_log(LogStatus::ValidTermination, std::abs(gap * 100), _rmpLB, optimal_pricing, basis_size, lp_iteration_count / rmp_time.TotalSeconds(), avg_pivots_per_column, avg_pricings / (iteration_count - feasiblity_iteration_count), num_inverts, avg_density);
    }

    std::cout << std::format("\n"
		"Inst : {}\n"
		"Price: {}\n"
        "RMP  : {:.3f} s\n" 
        "CG   : {:.3f} s\n" 
		"Total: {:.3f} s\n" 
		"#Cols: {}\n"  
        "Gap  : {:.2f}% \n"
        "Pvt/s: {:.2f}\n", 
        instance.name, _pricer_name, rmp_time.TotalSeconds(), cg_time.TotalSeconds(), total_time.TotalSeconds(), rmp->getNumCol(), gap * 100, lp_iteration_count / rmp_time.TotalSeconds());


 //   // lets look at all the machines and see if we can pair them based on their similarity, i.e., which pairs have similar conflicting jobs.
	//std::vector<std::vector<double>> machine_jobs(instance.machines, std::vector<double>(instance.jobs, 0.0));

	//const auto& solution = rmp->getSolution();
	//for (int c = 0; c < rmp->getNumCol(); ++c) {
	//	if (solution.col_value[c] > 1e-6) {
	//		const auto& col = get_column(*rmp.get(), c);

 //           auto end = std::prev(col.end());
 //           auto machine = *end - instance.jobs;

 //           for (auto it = col.begin(); it != end; ++it) {
 //               machine_jobs[machine][*it] += solution.col_value[c];
 //           }
	//	}
	//}

 //   //// instead of using RMP root node, lets try initializing similarity directly from the instance (makes it fast)
	////for (int m = 0; m < instance.machines; ++m) {
	////	for (int j = 0; j < instance.jobs; ++j) {
	////		machine_jobs[m][j] = instance.costs[m][j] / instance.demands[m][j] / instance.capacity[m];
	////	}
	////}


	//// calculate similarity between machines based on their fractional job assignments
	//std::vector<double> machine_similarity(instance.machines * (instance.machines - 1) / 2, 0.0);
 //   std::vector<double> machine_norm(instance.machines, 0.0);

	//for (int m = 0; m < instance.machines; ++m) {
	//	for (int j = 0; j < instance.jobs; ++j) {
	//		machine_norm[m] += machine_jobs[m][j] * machine_jobs[m][j];
	//	}

	//	machine_norm[m] = std::sqrt(machine_norm[m]);
	//}

 //   int idx = 0;

	//for (int m1 = 0; m1 < instance.machines; ++m1) {
	//	for (int m2 = m1 + 1; m2 < instance.machines; ++m2) {
	//		double similarity = 0.0;

	//		for (int j = 0; j < instance.jobs; ++j) {
	//			similarity += machine_jobs[m1][j] * machine_jobs[m2][j];
	//		}

	//		machine_similarity[idx++] = similarity / (machine_norm[m1] * machine_norm[m2]);
	//	}
	//}

	//// greedily pair machines based on sorted similarity
	//std::vector<int> pair_index(instance.machines * (instance.machines - 1) / 2, 0);
	//std::iota(pair_index.begin(), pair_index.end(), 0);

	//std::sort(pair_index.begin(), pair_index.end(), [&](int a, int b) {
	//	return machine_similarity[a] > machine_similarity[b];
	//});

	//std::vector<bool> paired(instance.machines, false);
	//std::vector<std::pair<int, int>> machine_pairs;

 //   double c1 = (instance.machines - 0.5) * (instance.machines - 0.5);

	//for (int idx : pair_index) {
 //       // I honestly don't think the math is worth the memory savings?
 //       int m1 = std::floor(instance.machines - 0.5 - std::sqrt(c1 - 2 * idx));
 //       int m2 = idx + m1 + 1 - instance.machines * m1 + m1 * (m1 + 1) / 2;

 //       // debug, print
	//	//printf("Pairing machines %d and %d with similarity %.4f\n", m1, m2, machine_similarity[idx]);

	//	if (!paired[m1] && !paired[m2]) {
	//		paired[m1] = paired[m2] = true;
	//		machine_pairs.emplace_back(m1, m2);
	//	}
	//}

	//// output machine pairs
	//std::cout << "Machine Pairs based on similarity: ";
	//for (const auto& pair : machine_pairs) {
 //       //int idx = pair.first * instance.machines - pair.first * (pair.first + 1) / 2 + pair.second - pair.first - 1;
 //       //std::cout << pair.first << " " << pair.second << " " << machine_similarity[idx] << "\n";
 //       std::cout << pair.first << " " << pair.second << " ";
	//}

	//// print any remaining unpaired machines
	//for (int m = 0; m < instance.machines; ++m) {
	//	if (!paired[m]) {
	//		std::cout << m << "\n";
	//	}
	//}

    return 0;
}

template <typename RmpSolver>
template <typename FarkasType>
bool GapSolver<RmpSolver>::restoreFeasibility(FarkasType& farkas_pricer) {
    bool has_dual_ray = false;
    int dummy_cols = 2*instance.jobs;

    // phase I primal simplex to get dual ray
	// modify with dummy variables, two per job [+/-] (machines are covered by initial columns)
	// the negative dummy variables are only required when the RMP is a set partitioning model
    std::vector<double> ones(instance.jobs + instance.machines, 1.0);
    std::vector<double> minus(instance.jobs, -1.0);
    std::vector<double> zeros(instance.jobs, 0.0);
    std::vector<double> upper(instance.jobs, kHighsInf);
    std::vector<double> costs;

    std::vector<int> start(instance.jobs + 1);
    std::vector<int> index(instance.jobs);
    std::iota(start.begin(), start.end(), 0);
    std::iota(index.begin(), index.end(), 0);

    rmp->addCols(instance.jobs, ones.data(), zeros.data(), upper.data(), index.size(), start.data(), index.data(), ones.data());
    rmp->addCols(instance.jobs, ones.data(), zeros.data(), upper.data(), index.size(), start.data(), index.data(), minus.data());

    // initialize RMP if empty
    cg_time.start();

    bool has_columns = false;

    // use LP relaxation duals to improve dantzig pricing
	if constexpr (std::is_same_v<FarkasType, DantzigFarkas<RmpSolver>>) {
        has_columns = farkas_pricer.optimize(lp._solution.row_dual, pricing, _reduced_costs) > -kHighsInf;
    }
	else {
        // template pricing already uses LP for template, also using the duals doesn't seem to help
        has_columns = farkas_pricer.optimize(ones, pricing, _reduced_costs) > -kHighsInf;
	}

    if (has_columns) {
        int from = rmp->getNumCol();
        int added = add_columns(_reduced_costs);

		// capture costs of added columns and replace with zero cost for phase I
        costs.resize(costs.size() + added);
		getColsCost(*rmp, from, from + added - 1, &costs.back() - added + 1);
        rmp->changeColsCost(from, from + added - 1, zeros.data());

        ++iteration_count;
    }
    cg_time.pause();

    // tight loop to restore feasibility (assuming possible!)
    do {
        // Enable for faster time limit termination checks
        if (params.time_limit > 0) {
            rmp->zeroAllClocks();
            rmp->setOptionValue("time_limit", params.time_limit - total_time.TotalSeconds());
        }

        rmp_time.start();
        auto status = rmp->run();
        auto modelStatus = rmp->getModelStatus();
        double count_infeasibilities = std::ceil(rmp->getObjectiveValue() - 1e-6);

        if constexpr (std::is_same_v<RmpSolver, Highs>) {
            num_inverts += rmp->getSimplexStats().num_invert - ((rmp->getSimplexStats().num_invert > 0) ? 1 : 0);
        }

        rmp_time.pause();

        if (modelStatus == HighsModelStatus::kTimeLimit) {
            return false;
		}
        else if (rmp->getObjectiveValue() > 1e-6) {
            modelStatus = HighsModelStatus::kInfeasible;
        }

        // HiGHs has gotten into a bad state, so we need to reset?
        if (status == HighsStatus::kError) {
            std::cout << std::format("{}: Unrecoverable Error {} {}\n", instance.name, (int)status, (int)modelStatus);
            return false;
        }

        has_dual_ray = modelStatus == HighsModelStatus::kInfeasible;
        lp_iteration_count += rmp->getInfo().simplex_iteration_count;

        if (modelStatus == HighsModelStatus::kUnknown && has_dual_ray == false) {
            // there's an issue with dual simplex when tabooing pivots to prove infeasibility
            // it returns unknown status with no dual ray
            std::cout << std::format("{}: Error proving infeasibility and calculating dual ray - {}\n", instance.name, (int)modelStatus);
            return false;
        }

        // age the columns
        const auto& solution = rmp->getSolution();
        const HighsInt* basis = rmp->getBasicVariablesArray();
        const uint32_t num_col = rmp->getNumCol();
        uint32_t basis_size = 0;
        column_management._age.resize(num_col - dummy_cols, iteration_count - 1);

        for (uint32_t i = 0; i < rmp->getNumRow(); ++i) {
            uint32_t idx = basis[i];

            // include all basis columns, even if they have zero value
            // this helps reduce number of simplex pivots
            if (idx < num_col && idx >= dummy_cols) {
                bool non_zero = solution.col_value[idx] > 1e-6;
                column_management._age[idx - dummy_cols] = iteration_count + non_zero;
                basis_size += non_zero;
            }
        }

		// Disabled for now, typically we don't have many iterations in phase I. Can re-enable if we see performance issues.
        //// remove old columns if we've got too many, but only if we have made progress
        //const uint32_t MAX_COLS = dummy_cols + params.max_col_multiplier * rmp->getNumRow();

        //if (num_col > MAX_COLS && iteration_count > params.age_limit) {
        //    const uint32_t age_limit = iteration_count - params.age_limit;
        //    std::vector<int> indices_to_remove;

        //    for (uint32_t i = dummy_cols; i < num_col; ++i) {
        //        if (column_management._age[i - dummy_cols] < age_limit) {
        //            indices_to_remove.emplace_back(i);
        //        }
        //    }

        //    // remove the columns from model and from _age, reverse order to preserve correct index
        //    for (auto it = indices_to_remove.crbegin(); it != indices_to_remove.crend(); ++it) {
        //        column_management._age.erase(column_management._age.begin() + *it - dummy_cols);
        //        costs.erase(costs.begin() + *it - dummy_cols);
        //    }
        //    rmp->deleteCols(static_cast<int>(indices_to_remove.size()), indices_to_remove.data());
        //}

        cg_time.start();
        if (has_dual_ray) {
            farkas_pricer.update(rmp.get());

            if (farkas_pricer.optimize(solution.row_dual, pricing, _reduced_costs) > -kHighsInf) {
                //column_management.reduce(iteration_count);
                int from = rmp->getNumCol();
                int added = add_columns(_reduced_costs);

                // capture costs of added columns and replace with zero cost for phase I
                costs.resize(costs.size() + added);
                getColsCost(*rmp, from, from + added - 1, &costs.back() - added + 1);
                rmp->changeColsCost(from, from + added - 1, zeros.data());
            }
            else {
                std::cout << "Node infeasible!" << std::endl;
                return false;
            }
        }
        cg_time.pause();

        // debugging
        if (iteration_count % ITERATION_OUTPUT == 0 && total_time.TotalSeconds() - previous_logging_time > ITERATION_TIME && has_dual_ray) {
            tbl.output(iteration_count, _LB, "-", "-", "-", "-", basis_size, rmp->getNumCol() - dummy_cols, total_time.TotalSeconds(), lp_iteration_count, -count_infeasibilities, "", num_inverts, "");
            previous_logging_time = total_time.TotalSeconds();
        }

        ++iteration_count;
		should_stop |= (params.time_limit > 0 && total_time.TotalSeconds() > params.time_limit);

    } while (has_dual_ray == true && should_stop == false);

    if (!should_stop) {
		// remove dummy variables and restore costs
        rmp->deleteCols(static_cast<int>(index.size()), index.data());
        rmp->deleteCols(static_cast<int>(index.size()), index.data());
        rmp->changeColsCost(0, costs.size() - 1, costs.data());
        rmp->run();
        return rmp->getModelStatus() == HighsModelStatus::kOptimal;
    }
    else {
        return false;
    }
}

template <typename RmpSolver>
void GapSolver<RmpSolver>::updateCompactSolution() {
    const auto& solution = rmp->getSolution();

    if (solution.value_valid) {
        basis_size = 0;
        std::fill(_compact_solution.begin(), _compact_solution.end(), 0);

        // check for UB solution
        for (size_t idx = 0, size = rmp->getNumCol(); idx < size; ++idx) {
			double val = solution.col_value[idx];

            if (val > 1e-6) {
                ++basis_size;
				const auto& col = get_column(*rmp.get(), idx);

                auto end = std::prev(col.end());
                auto machine = *end - instance.jobs;

                for (auto it = col.begin(); it != end; ++it) {
                    _compact_solution[machine * instance.jobs + *it] += val;
                }
            }
        }

        // check if integral
        fractional_count = 0;

        for (double val : _compact_solution) {
            fractional_count += size_t(val > 1e-6 && val < 1 - 1e-6);
        }

        if (fractional_count == 0) {
            double tmpUB = 0;
            for (int m = 0; m < instance.machines; ++m) {
                const auto& costs = instance.costs[m];
                const int offset = m * instance.jobs;

                for (int j = 0; j < instance.jobs; ++j) {
                    tmpUB += costs[j] * std::ceil(_compact_solution[offset + j] - 1e-6);
                }
            }

            _UB = std::min(_UB, tmpUB);
        }

        // if using cover (instead of partition), we might need to remove duplicate jobs
        if (basis_size == instance.machines) {
            _UB = std::min(_UB, remove_duplicates());
        }
    }
}

// we might have duplicate jobs since RMP uses cover (instead of partition)
// if we have an integral solution we need to remove duplicates to get the correct UB
template <typename RmpSolver>
double GapSolver<RmpSolver>::remove_duplicates() {
    const auto& solution = rmp->getSolution();
    const HighsInt* basis = rmp->getBasicVariablesArray();
    const HighsInt num_col = rmp->getNumCol();
	const int basis_size = rmp->getNumRow();

    // assume unlikely to have duplicates
	bool has_duplicates = false;
    std::vector<bool> has_job(instance.jobs, false);

    for (int i = 0; i < basis_size; ++i) {
        int idx = basis[i];

        if (idx < num_col && solution.col_value[idx] > 1e-6) {
			const auto& col = get_column(*rmp, idx);

            for (auto it = col.begin(), end = std::prev(col.end()); it != end; ++it) {
				has_duplicates |= has_job[*it];
                has_job[*it] = true;
            }
        }
    }

	// no duplicates
	if (!has_duplicates) {
		return rmp->getObjectiveValue();
	}
    else {
        // assume that basis = machines, then solution (and duplicate) is integral
        double total_cost = rmp->getObjectiveValue();
        std::vector<std::vector<int>> machine_jobs(instance.machines);
		std::vector<std::vector<int>> job_machines(instance.jobs);

		// copy job/machine for easy lookup
        for (int i = rmp->getNumRow() - 1; i >= 0; --i) {
            if (basis[i] < num_col && solution.col_value[basis[i]] > 1e-6) {
				const auto& col = get_column(*rmp, basis[i]);
				auto end = std::prev(col.end());
				auto machine = *end - instance.jobs;
				std::copy(col.begin(), end, std::back_inserter(machine_jobs[machine]));

                for (auto j : machine_jobs[machine]) {
                    job_machines[j].emplace_back(machine);
                }
            }
        }

        std::vector<bool> updated_machines(instance.machines);

        // choose cheapest machine for each duplicate job
		for (int j = 0; j < instance.jobs; ++j) {
            if (job_machines[j].size() > 1) {
				int best_machine = -1;
				double min_cost = std::numeric_limits<double>::max();
                
				for (int m : job_machines[j]) {
					double cost = instance.costs[m][j];
					total_cost -= cost;

					if (min_cost > cost) {
                        if (best_machine != -1) {
                            // remove from previous machine
                            auto it = std::lower_bound(machine_jobs[best_machine].begin(), machine_jobs[best_machine].end(), j);
                            machine_jobs[best_machine].erase(it);
							updated_machines[best_machine] = true;
                        }

						// update best machine
                        min_cost = cost;
                        best_machine = m;
					}
                    else {
                        // remove from machine
                        auto it = std::lower_bound(machine_jobs[m].begin(), machine_jobs[m].end(), j);
                        machine_jobs[m].erase(it);
                        updated_machines[m] = true;
                    }
				}

                total_cost += instance.costs[best_machine][j];
            }
		}

        // add modified columns back into RMP to get partition instead of cover
        // need to do this for each of the machines
        for (int m = 0; m < instance.machines; ++m) {
            if (updated_machines[m]) {
                double cost = sum(machine_jobs[m], 0.0, instance.costs[m]);
                machine_jobs[m].push_back(instance.jobs + m);
                rmp->addCol(cost, 0, kHighsInf, static_cast<int>(machine_jobs[m].size()), machine_jobs[m].data(), _ones.data());
            }
        }

        rmp->run();
		return total_cost;
    }
}

template <typename RmpSolver>
int GapSolver<RmpSolver>::add_columns(std::vector<double>& reduced_costs) {
    int count = 0;

    for (int m = 0; m < instance.machines; ++m) {
        auto& costs = instance.costs[m];

        if (reduced_costs[m] > 1e-6) {
			auto& solution = pricing[m].solution;
            std::stable_sort(solution.begin(), solution.end()); // ensure columns are sorted for faster search
            double cost = sum(solution.begin(), --solution.end(), 0.0, costs);

            rmp->addCol(cost, 0, kHighsInf, static_cast<int>(pricing[m].solution.size()), pricing[m].solution.data(), _ones.data());
            ++count;
        }
    }

    return count;
}

template <typename RmpSolver>
void AgeColumnManagement<RmpSolver>::reduce(uint32_t iteration_count) {
    // "age" the columns, i.e., set the current basis to the current iteration
    const auto& solution = _rmp->getSolution();
    const HighsInt* basis = _rmp->getBasicVariablesArray();
    const uint32_t num_col = _rmp->getNumCol();
    uint32_t basis_size = 0;
    _age.resize(num_col, iteration_count - 1);

    for (uint32_t i = 0; i < _rmp->getNumRow(); ++i) {
        uint32_t idx = basis[i];

        // include all basis columns, even if they have zero value
        // this helps reduce number of simplex pivots
        if (idx < num_col) {
            bool non_zero = solution.col_value[idx] > 1e-6;
            _age[idx] = iteration_count + non_zero;
            basis_size += non_zero;
        }
    }

    // remove old columns if we've got too many, but only if we have made progress
    const uint32_t MAX_COLS = _params->max_col_multiplier * _rmp->getNumRow();

    if (num_col > MAX_COLS && iteration_count > _params->age_limit) {
        const uint32_t age_limit = iteration_count - _params->age_limit;
        std::vector<int> indices_to_remove;

        for (uint32_t i = 0; i < num_col; ++i) {
            if (_age[i] < age_limit) {
                indices_to_remove.emplace_back(i);
            }
        }

        // remove the columns from model and from _age, preserve correct index
        delete_by_index(_age, indices_to_remove);

        _rmp->deleteCols(static_cast<int>(indices_to_remove.size()), indices_to_remove.data());
    }
}

// Only need to instantiate for each RmpSolver type.
// Pricer/Farkas combinations are resolved via std::variant + std::visit.
template class GapSolver<Highs>;

#ifdef SUPPORT_GUROBI

template class GapSolver<GurobiHighs>;

#endif

