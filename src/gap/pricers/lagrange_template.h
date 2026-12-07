#pragma once
#include "gap/gap_pricing.h"

template <typename RmpSolver>
struct LagrangeTemplatePrice {
    static constexpr const char* name = "LagrangeTemplate";

    RmpSolver* _rmp = nullptr;
    GapInstance* _instance = nullptr;
    TemplatePricing _template;
	tf::Executor* _executor = nullptr;
    std::vector<double> _mu;
    std::vector<int> _counts;
	double _best_bound = -kHighsInf;

    void init(tf::Executor* executor, RmpSolver* rmp, GapInstance* instance) {
        _rmp = rmp;
        _instance = instance;
        _template.init(instance->machines, instance->jobs);
        _mu.resize(instance->machines, 1e-9);
		_executor = executor;
		_counts.resize(instance->machines, 0);
    }

    void update() {
        // want to see how the template is changing over time
		//TemplatePricing old = _template;
        _template.update(_rmp->getSolution(), *_rmp);

		//// cosine similarity between old and new template
  //      for (int m = 0; m < _instance->machines; ++m) {
		//	double norm_old = 0, norm_template = 0, dot = 0;
		//	for (int j = 0; j < _instance->jobs; ++j) {
		//		dot += old[m][j] * _template[m][j];
		//		norm_old += old[m][j] * old[m][j];
		//		norm_template += _template[m][j] * _template[m][j];
		//	}
		//	double similarity = dot / std::sqrt(norm_old) / std::sqrt(norm_template);
		//	printf("LagrangeTemplatePrice::update: template similarity is %f\n", similarity);
  //      }
    }

    double best_bound() { return _best_bound; }

    double optimize(const std::vector<double>& duals, PricingBlockVector<GapPricing>& pricing, std::vector<double>& reduced_costs);
    double optimize_lagrangian(const std::vector<double>& template_obj, const std::vector<double>& obj, double offset, GapPricing& pricer, double& mu);

    void init_feasible(const std::vector<double>& row_dual) {}
    void debug(std::string algorithm) {}
    double avg_calls() { 
		return std::accumulate(_counts.begin(), _counts.end(), 0.0) / _counts.size();
    }
};
