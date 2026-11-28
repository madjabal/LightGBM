/*!
 * Copyright (c) 2024 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <LightGBM/objective_function.h>
#include <LightGBM/utils/array_args.h>
#include <LightGBM/utils/common.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "serial_tree_learner.h"

namespace LightGBM {

namespace {

/*!
 * \brief Gain of a leaf with the given sums. Uses the same formula as FeatureHistogram::GetLeafGain for
 *        each regularization setting, so ties between thresholds are broken identically.
 */
inline double MultiOutputLeafGain(double sum_gradient, double sum_hessian, double l1, double l2,
                                  double max_delta_step) {
  if (max_delta_step <= 0) {
    const double sg = l1 > 0 ? FeatureHistogram::ThresholdL1(sum_gradient, l1) : sum_gradient;
    return (sg * sg) / (sum_hessian + l2);
  }
  const double output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
      sum_gradient, sum_hessian, l1, l2, max_delta_step, 0.0, 0, 0.0);
  const double sg_l1 = FeatureHistogram::ThresholdL1(sum_gradient, l1);
  return -(2.0 * sg_l1 * output + (sum_hessian + l2) * output * output);
}

/*!
 * \brief Split search over one feature for K outputs sharing a tree.
 *        Mirrors FeatureHistogram::FindBestThresholdSequentially and FindBestThresholdCategoricalInner,
 *        with the gain summed over outputs. Counts and hessian constraints use output 0.
 */
class MultiOutputSplitFinder {
 public:
  MultiOutputSplitFinder(FeatureHistogram* const* histograms, int num_outputs,
                         const double* sum_gradients, const double* sum_hessians,
                         data_size_t num_data)
      : num_outputs_(num_outputs), meta_(histograms[0]->meta()), config_(meta_->config),
        num_data_(num_data), data_(num_outputs), sum_gradients_(sum_gradients, sum_gradients + num_outputs),
        sum_hessians_(num_outputs) {
    for (int k = 0; k < num_outputs_; ++k) {
      data_[k] = histograms[k]->RawData();
      // same epsilon padding as FeatureHistogram::FindBestThreshold
      sum_hessians_[k] = sum_hessians[k] + 2 * kEpsilon;
    }
    cnt_factor_ = num_data_ / sum_hessians_[0];
  }

  /*! \return true if a split with positive gain was found */
  bool Find(SplitInfo* output) {
    output->default_left = true;
    output->gain = kMinScore;
    output->monotone_type = 0;
    if (meta_->bin_type == BinType::NumericalBin) {
      FindNumerical(output);
    } else {
      FindCategorical(output);
    }
    output->gain *= meta_->penalty;
    return is_splittable_;
  }

 private:
  double TotalGain(const std::vector<double>& left_gradients, const std::vector<double>& left_hessians,
                   double l2) const {
    double gain = 0.0;
    for (int k = 0; k < num_outputs_; ++k) {
      gain += MultiOutputLeafGain(left_gradients[k], left_hessians[k], config_->lambda_l1, l2,
                                  config_->max_delta_step);
      gain += MultiOutputLeafGain(sum_gradients_[k] - left_gradients[k], sum_hessians_[k] - left_hessians[k],
                                  config_->lambda_l1, l2, config_->max_delta_step);
    }
    return gain;
  }

  double ParentGain(double l2) const {
    double gain = 0.0;
    for (int k = 0; k < num_outputs_; ++k) {
      gain += MultiOutputLeafGain(sum_gradients_[k], sum_hessians_[k], config_->lambda_l1, l2,
                                  config_->max_delta_step);
    }
    return gain;
  }

  void FillOutput(double best_gain, double min_gain_shift, data_size_t best_left_count,
                  const std::vector<double>& best_left_gradients, const std::vector<double>& best_left_hessians,
                  double l2, SplitInfo* output) const {
    const double best_left_gradient = best_left_gradients[0];
    const double best_left_hessian = best_left_hessians[0];
    // children sums are carried from the histogram scan, as in the single-output learner
    output->multi_left_sum_gradient.resize(num_outputs_);
    output->multi_left_sum_hessian.resize(num_outputs_);
    output->multi_right_sum_gradient.resize(num_outputs_);
    output->multi_right_sum_hessian.resize(num_outputs_);
    for (int k = 0; k < num_outputs_; ++k) {
      output->multi_left_sum_gradient[k] = best_left_gradients[k];
      output->multi_left_sum_hessian[k] = best_left_hessians[k] - kEpsilon;
      output->multi_right_sum_gradient[k] = sum_gradients_[k] - best_left_gradients[k];
      output->multi_right_sum_hessian[k] = sum_hessians_[k] - best_left_hessians[k] - kEpsilon;
    }
    // the leaf outputs stored here are placeholders from output 0; the real values are set per output later
    output->left_output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
        best_left_gradient, best_left_hessian, config_->lambda_l1, l2, config_->max_delta_step, 0.0, 0, 0.0);
    output->left_count = best_left_count;
    output->left_sum_gradient = best_left_gradient;
    output->left_sum_hessian = best_left_hessian - kEpsilon;
    output->right_output = FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
        sum_gradients_[0] - best_left_gradient, sum_hessians_[0] - best_left_hessian, config_->lambda_l1, l2,
        config_->max_delta_step, 0.0, 0, 0.0);
    output->right_count = num_data_ - best_left_count;
    output->right_sum_gradient = sum_gradients_[0] - best_left_gradient;
    output->right_sum_hessian = sum_hessians_[0] - best_left_hessian - kEpsilon;
    output->gain = best_gain - min_gain_shift;
  }

  void FindNumerical(SplitInfo* output) {
    const double min_gain_shift = ParentGain(config_->lambda_l2) + config_->min_gain_to_split;
    int rand_threshold = 0;
    if (config_->extra_trees && meta_->num_bin - 2 > 0) {
      rand_threshold = meta_->rand.NextInt(0, meta_->num_bin - 2);
    }
    if (meta_->num_bin > 2 && meta_->missing_type != MissingType::None) {
      if (meta_->missing_type == MissingType::Zero) {
        Sequential<true, true, false>(min_gain_shift, rand_threshold, output);
        Sequential<false, true, false>(min_gain_shift, rand_threshold, output);
      } else {
        Sequential<true, false, true>(min_gain_shift, rand_threshold, output);
        Sequential<false, false, true>(min_gain_shift, rand_threshold, output);
      }
    } else {
      Sequential<true, false, false>(min_gain_shift, rand_threshold, output);
      if (meta_->missing_type == MissingType::NaN) {
        output->default_left = false;
      }
    }
  }

  template <bool REVERSE, bool SKIP_DEFAULT_BIN, bool NA_AS_MISSING>
  void Sequential(double min_gain_shift, int rand_threshold, SplitInfo* output) {
    const int8_t offset = meta_->offset;
    const bool use_rand = config_->extra_trees;
    double best_gain = kMinScore;
    std::vector<double> best_left_gradients(num_outputs_, NAN);
    std::vector<double> best_left_hessians(num_outputs_, NAN);
    data_size_t best_left_count = 0;
    uint32_t best_threshold = static_cast<uint32_t>(meta_->num_bin);
    bool found = false;

    // REVERSE accumulates the right child, otherwise the left child
    std::vector<double> acc_gradients(num_outputs_, 0.0);
    std::vector<double> acc_hessians(num_outputs_, kEpsilon);
    std::vector<double> left_gradients(num_outputs_);
    std::vector<double> left_hessians(num_outputs_);
    data_size_t acc_count = 0;

    auto add_bin = [&](int t) {
      for (int k = 0; k < num_outputs_; ++k) {
        acc_gradients[k] += GET_GRAD(data_[k], t);
        acc_hessians[k] += GET_HESS(data_[k], t);
      }
      acc_count += static_cast<data_size_t>(Common::RoundInt(GET_HESS(data_[0], t) * cnt_factor_));
    };

    if (REVERSE) {
      int t = meta_->num_bin - 1 - offset - NA_AS_MISSING;
      const int t_end = 1 - offset;
      for (; t >= t_end; --t) {
        if (SKIP_DEFAULT_BIN && (t + offset) == static_cast<int>(meta_->default_bin)) {
          continue;
        }
        add_bin(t);
        const data_size_t right_count = acc_count;
        if (right_count < config_->min_data_in_leaf ||
            acc_hessians[0] < config_->min_sum_hessian_in_leaf) {
          continue;
        }
        const data_size_t left_count = num_data_ - right_count;
        if (left_count < config_->min_data_in_leaf) {
          break;
        }
        if (sum_hessians_[0] - acc_hessians[0] < config_->min_sum_hessian_in_leaf) {
          break;
        }
        if (use_rand && t - 1 + offset != rand_threshold) {
          continue;
        }
        for (int k = 0; k < num_outputs_; ++k) {
          left_gradients[k] = sum_gradients_[k] - acc_gradients[k];
          left_hessians[k] = sum_hessians_[k] - acc_hessians[k];
        }
        const double current_gain = TotalGain(left_gradients, left_hessians, config_->lambda_l2);
        if (current_gain <= min_gain_shift) {
          continue;
        }
        found = true;
        if (current_gain > best_gain) {
          best_left_count = left_count;
          best_left_gradients = left_gradients;
          best_left_hessians = left_hessians;
          // left is <= threshold, right is > threshold, so this is t-1
          best_threshold = static_cast<uint32_t>(t - 1 + offset);
          best_gain = current_gain;
        }
      }
    } else {
      int t = 0;
      const int t_end = meta_->num_bin - 2 - offset;
      if (NA_AS_MISSING && offset == 1) {
        for (int k = 0; k < num_outputs_; ++k) {
          acc_gradients[k] = sum_gradients_[k];
          acc_hessians[k] = sum_hessians_[k] - kEpsilon;
        }
        acc_count = num_data_;
        for (int i = 0; i < meta_->num_bin - offset; ++i) {
          for (int k = 0; k < num_outputs_; ++k) {
            acc_gradients[k] -= GET_GRAD(data_[k], i);
            acc_hessians[k] -= GET_HESS(data_[k], i);
          }
          acc_count -= static_cast<data_size_t>(Common::RoundInt(GET_HESS(data_[0], i) * cnt_factor_));
        }
        t = -1;
      }
      for (; t <= t_end; ++t) {
        if (SKIP_DEFAULT_BIN && (t + offset) == static_cast<int>(meta_->default_bin)) {
          continue;
        }
        if (t >= 0) {
          add_bin(t);
        }
        const data_size_t left_count = acc_count;
        if (left_count < config_->min_data_in_leaf ||
            acc_hessians[0] < config_->min_sum_hessian_in_leaf) {
          continue;
        }
        const data_size_t right_count = num_data_ - left_count;
        if (right_count < config_->min_data_in_leaf) {
          break;
        }
        if (sum_hessians_[0] - acc_hessians[0] < config_->min_sum_hessian_in_leaf) {
          break;
        }
        if (use_rand && t + offset != rand_threshold) {
          continue;
        }
        const double current_gain = TotalGain(acc_gradients, acc_hessians, config_->lambda_l2);
        if (current_gain <= min_gain_shift) {
          continue;
        }
        found = true;
        if (current_gain > best_gain) {
          best_left_count = left_count;
          best_left_gradients = acc_gradients;
          best_left_hessians = acc_hessians;
          best_threshold = static_cast<uint32_t>(t + offset);
          best_gain = current_gain;
        }
      }
    }

    is_splittable_ = is_splittable_ || found;
    if (found && best_gain > output->gain + min_gain_shift) {
      output->threshold = best_threshold;
      FillOutput(best_gain, min_gain_shift, best_left_count, best_left_gradients, best_left_hessians,
                 config_->lambda_l2, output);
      output->default_left = REVERSE;
    }
  }

  void FindCategorical(SplitInfo* output) {
    output->default_left = false;
    const bool use_rand = config_->extra_trees;
    // as in the single-output case, min_gain_shift uses the original l2 even when cat_l2 is added below
    const double min_gain_shift = ParentGain(config_->lambda_l2) + config_->min_gain_to_split;
    const int8_t offset = meta_->offset;
    const int bin_start = 1 - offset;
    const int bin_end = meta_->num_bin - offset;
    const bool use_onehot = meta_->num_bin <= config_->max_cat_to_onehot;

    double l2 = config_->lambda_l2;
    double best_gain = kMinScore;
    data_size_t best_left_count = 0;
    std::vector<double> best_left_gradients(num_outputs_, 0.0);
    std::vector<double> best_left_hessians(num_outputs_, 0.0);
    int best_threshold = -1;
    int best_dir = 1;
    int used_bin = -1;
    int rand_threshold = 0;
    std::vector<int> sorted_idx;
    std::vector<double> left_gradients(num_outputs_);
    std::vector<double> left_hessians(num_outputs_);

    if (use_onehot) {
      if (use_rand && bin_end - bin_start > 0) {
        rand_threshold = meta_->rand.NextInt(bin_start, bin_end);
      }
      for (int t = bin_start; t < bin_end; ++t) {
        const double hess0 = GET_HESS(data_[0], t);
        const data_size_t cnt = static_cast<data_size_t>(Common::RoundInt(hess0 * cnt_factor_));
        if (cnt < config_->min_data_in_leaf || hess0 < config_->min_sum_hessian_in_leaf) {
          continue;
        }
        if (num_data_ - cnt < config_->min_data_in_leaf) {
          continue;
        }
        if (sum_hessians_[0] - hess0 - kEpsilon < config_->min_sum_hessian_in_leaf) {
          continue;
        }
        if (use_rand && t != rand_threshold) {
          continue;
        }
        for (int k = 0; k < num_outputs_; ++k) {
          left_gradients[k] = GET_GRAD(data_[k], t);
          left_hessians[k] = GET_HESS(data_[k], t) + kEpsilon;
        }
        const double current_gain = TotalGain(left_gradients, left_hessians, l2);
        if (current_gain <= min_gain_shift) {
          continue;
        }
        is_splittable_ = true;
        if (current_gain > best_gain) {
          best_threshold = t;
          best_left_gradients = left_gradients;
          best_left_hessians = left_hessians;
          best_left_count = cnt;
          best_gain = current_gain;
        }
      }
    } else {
      for (int i = bin_start; i < bin_end; ++i) {
        if (Common::RoundInt(GET_HESS(data_[0], i) * cnt_factor_) >= config_->cat_smooth) {
          sorted_idx.push_back(i);
        }
      }
      used_bin = static_cast<int>(sorted_idx.size());
      l2 += config_->cat_l2;

      // order categories by the gradient ratio summed over outputs
      std::vector<double> ctr(meta_->num_bin, 0.0);
      for (int i : sorted_idx) {
        double sum_grad = 0.0;
        double sum_hess = 0.0;
        for (int k = 0; k < num_outputs_; ++k) {
          sum_grad += GET_GRAD(data_[k], i);
          sum_hess += GET_HESS(data_[k], i);
        }
        ctr[i] = sum_grad / (sum_hess + config_->cat_smooth);
      }
      std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                       [&ctr](int i, int j) { return ctr[i] < ctr[j]; });

      const int find_direction[2] = {1, -1};
      const int start_position[2] = {0, used_bin - 1};
      const int max_num_cat = std::min(config_->max_cat_threshold, (used_bin + 1) / 2);
      const int max_threshold = std::max(std::min(max_num_cat, used_bin) - 1, 0);
      if (use_rand && max_threshold > 0) {
        rand_threshold = meta_->rand.NextInt(0, max_threshold);
      }

      for (int out_i = 0; out_i < 2; ++out_i) {
        const int dir = find_direction[out_i];
        int pos = start_position[out_i];
        const data_size_t min_data_per_group = config_->min_data_per_group;
        data_size_t cnt_cur_group = 0;
        data_size_t left_count = 0;
        std::fill(left_gradients.begin(), left_gradients.end(), 0.0);
        std::fill(left_hessians.begin(), left_hessians.end(), kEpsilon);
        for (int i = 0; i < used_bin && i < max_num_cat; ++i) {
          const int t = sorted_idx[pos];
          pos += dir;
          for (int k = 0; k < num_outputs_; ++k) {
            left_gradients[k] += GET_GRAD(data_[k], t);
            left_hessians[k] += GET_HESS(data_[k], t);
          }
          const data_size_t cnt = static_cast<data_size_t>(Common::RoundInt(GET_HESS(data_[0], t) * cnt_factor_));
          left_count += cnt;
          cnt_cur_group += cnt;

          if (left_count < config_->min_data_in_leaf ||
              left_hessians[0] < config_->min_sum_hessian_in_leaf) {
            continue;
          }
          const data_size_t right_count = num_data_ - left_count;
          if (right_count < config_->min_data_in_leaf || right_count < min_data_per_group) {
            break;
          }
          if (sum_hessians_[0] - left_hessians[0] < config_->min_sum_hessian_in_leaf) {
            break;
          }
          if (cnt_cur_group < min_data_per_group) {
            continue;
          }
          cnt_cur_group = 0;
          if (use_rand && i != rand_threshold) {
            continue;
          }
          const double current_gain = TotalGain(left_gradients, left_hessians, l2);
          if (current_gain <= min_gain_shift) {
            continue;
          }
          is_splittable_ = true;
          if (current_gain > best_gain) {
            best_left_count = left_count;
            best_left_gradients = left_gradients;
            best_left_hessians = left_hessians;
            best_threshold = i;
            best_gain = current_gain;
            best_dir = dir;
          }
        }
      }
    }

    if (is_splittable_) {
      FillOutput(best_gain, min_gain_shift, best_left_count, best_left_gradients, best_left_hessians, l2, output);
      if (use_onehot) {
        output->num_cat_threshold = 1;
        output->cat_threshold = std::vector<uint32_t>(1, static_cast<uint32_t>(best_threshold + offset));
      } else {
        output->num_cat_threshold = best_threshold + 1;
        output->cat_threshold = std::vector<uint32_t>(output->num_cat_threshold);
        for (int i = 0; i < output->num_cat_threshold; ++i) {
          const int t = best_dir == 1 ? sorted_idx[i] : sorted_idx[used_bin - 1 - i];
          output->cat_threshold[i] = static_cast<uint32_t>(t + offset);
        }
      }
    }
  }

  const int num_outputs_;
  const FeatureMetainfo* meta_;
  const Config* config_;
  const data_size_t num_data_;
  std::vector<const hist_t*> data_;
  std::vector<double> sum_gradients_;
  std::vector<double> sum_hessians_;
  double cnt_factor_;
  bool is_splittable_ = false;
};

}  // namespace

void SerialTreeLearner::InitMultiOutput(int num_outputs) {
  if (num_outputs == num_outputs_ && !multi_histogram_pools_.empty()) {
    return;
  }
  num_outputs_ = num_outputs;
  // same cache sizing as Init(), with the memory budget shared by all outputs
  int max_cache_size = 0;
  if (config_->histogram_pool_size <= 0) {
    max_cache_size = config_->num_leaves;
  } else {
    size_t total_histogram_size = 0;
    for (int i = 0; i < train_data_->num_features(); ++i) {
      total_histogram_size += kHistEntrySize * train_data_->FeatureNumBin(i);
    }
    max_cache_size = static_cast<int>(config_->histogram_pool_size * 1024 * 1024 /
                                      (total_histogram_size * num_outputs_));
  }
  max_cache_size = std::max(2, max_cache_size);
  max_cache_size = std::min(max_cache_size, config_->num_leaves);

  multi_histogram_pools_.clear();
  for (int k = 0; k < num_outputs_; ++k) {
    multi_histogram_pools_.emplace_back(new HistogramPool());
    multi_histogram_pools_.back()->DynamicChangeSize(train_data_, share_state_->num_hist_total_bin(),
                                                     share_state_->feature_hist_offsets(), config_,
                                                     max_cache_size, config_->num_leaves);
  }
  parent_multi_histograms_.assign(num_outputs_, nullptr);
  smaller_multi_histograms_.assign(num_outputs_, nullptr);
  larger_multi_histograms_.assign(num_outputs_, nullptr);
}

Tree* SerialTreeLearner::TrainMultiOutput(const std::vector<const score_t*>& gradients,
                                          const std::vector<const score_t*>& hessians,
                                          bool /*is_first_tree*/) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::TrainMultiOutput", global_timer);
  CHECK_EQ(gradients.size(), hessians.size());
  CHECK(!gradients.empty());
  CHECK(!config_->use_quantized_grad);
  InitMultiOutput(static_cast<int>(gradients.size()));
  multi_gradients_ = gradients;
  multi_hessians_ = hessians;
  // the single-output state (leaf splits used for data indices) tracks output 0
  gradients_ = gradients[0];
  hessians_ = hessians[0];

  const int num_threads = OMP_NUM_THREADS();
  if (share_state_->num_threads != num_threads && share_state_->num_threads > 0) {
    Log::Warning(
        "Detected that num_threads changed during training (from %d to %d), "
        "it may cause unexpected errors.",
        share_state_->num_threads, num_threads);
  }
  share_state_->num_threads = num_threads;

  BeforeTrain();
  for (auto& pool : multi_histogram_pools_) {
    pool->ResetMap();
  }
  multi_leaf_sum_gradients_.assign(static_cast<size_t>(config_->num_leaves) * num_outputs_, 0.0);
  multi_leaf_sum_hessians_.assign(static_cast<size_t>(config_->num_leaves) * num_outputs_, 0.0);
  ComputeMultiOutputRootSums();

  const bool track_branch_features = !(config_->interaction_constraints_vector.empty());
  auto tree = std::unique_ptr<Tree>(new Tree(config_->num_leaves, track_branch_features, false));
  auto tree_ptr = tree.get();
  constraints_->ShareTreePointer(tree_ptr);

  int left_leaf = 0;
  int cur_depth = 1;
  int right_leaf = -1;
  for (int split = 0; split < config_->num_leaves - 1; ++split) {
    if (BeforeFindBestSplitMultiOutput(tree_ptr, left_leaf, right_leaf)) {
      FindBestSplitsMultiOutput(tree_ptr);
    }
    const int best_leaf = static_cast<int>(ArrayArgs<SplitInfo>::ArgMax(best_split_per_leaf_));
    const SplitInfo& best_leaf_split_info = best_split_per_leaf_[best_leaf];
    if (best_leaf_split_info.gain <= 0.0) {
      Log::Warning("No further splits with positive gain, best gain: %f", best_leaf_split_info.gain);
      break;
    }
    const SplitInfo best_split = best_leaf_split_info;
    Split(tree_ptr, best_leaf, &left_leaf, &right_leaf);
    for (int k = 0; k < num_outputs_; ++k) {
      multi_leaf_sum_gradients_[static_cast<size_t>(left_leaf) * num_outputs_ + k] = best_split.multi_left_sum_gradient[k];
      multi_leaf_sum_hessians_[static_cast<size_t>(left_leaf) * num_outputs_ + k] = best_split.multi_left_sum_hessian[k];
      multi_leaf_sum_gradients_[static_cast<size_t>(right_leaf) * num_outputs_ + k] = best_split.multi_right_sum_gradient[k];
      multi_leaf_sum_hessians_[static_cast<size_t>(right_leaf) * num_outputs_ + k] = best_split.multi_right_sum_hessian[k];
    }
    cur_depth = std::max(cur_depth, tree->leaf_depth(left_leaf));
  }
  Log::Debug("Trained a multi-output tree with leaves = %d and depth = %d", tree->num_leaves(), cur_depth);
  return tree.release();
}

void SerialTreeLearner::ComputeMultiOutputRootSums() {
  // same summation as BeforeTrain() does for the single-output root
  LeafSplits root_splits(num_data_, config_);
  for (int k = 0; k < num_outputs_; ++k) {
    if (data_partition_->leaf_count(0) == num_data_) {
      root_splits.Init(multi_gradients_[k], multi_hessians_[k]);
    } else {
      root_splits.Init(0, data_partition_.get(), multi_gradients_[k], multi_hessians_[k]);
    }
    multi_leaf_sum_gradients_[k] = root_splits.sum_gradients();
    multi_leaf_sum_hessians_[k] = root_splits.sum_hessians();
  }
}

bool SerialTreeLearner::BeforeFindBestSplitMultiOutput(const Tree* tree, int left_leaf, int right_leaf) {
  if (config_->max_depth > 0) {
    if (tree->leaf_depth(left_leaf) >= config_->max_depth) {
      best_split_per_leaf_[left_leaf].gain = kMinScore;
      if (right_leaf >= 0) {
        best_split_per_leaf_[right_leaf].gain = kMinScore;
      }
      return false;
    }
  }
  const data_size_t num_data_in_left_child = GetGlobalDataCountInLeaf(left_leaf);
  const data_size_t num_data_in_right_child = GetGlobalDataCountInLeaf(right_leaf);
  if (num_data_in_right_child < static_cast<data_size_t>(config_->min_data_in_leaf * 2)
      && num_data_in_left_child < static_cast<data_size_t>(config_->min_data_in_leaf * 2)) {
    best_split_per_leaf_[left_leaf].gain = kMinScore;
    if (right_leaf >= 0) {
      best_split_per_leaf_[right_leaf].gain = kMinScore;
    }
    return false;
  }
  // every pool sees the same sequence of calls, so their cache states stay identical
  bool has_parent = false;
  for (int k = 0; k < num_outputs_; ++k) {
    HistogramPool* pool = multi_histogram_pools_[k].get();
    parent_multi_histograms_[k] = nullptr;
    if (right_leaf < 0) {
      pool->Get(left_leaf, &smaller_multi_histograms_[k]);
      larger_multi_histograms_[k] = nullptr;
    } else if (num_data_in_left_child < num_data_in_right_child) {
      has_parent = pool->Get(left_leaf, &larger_multi_histograms_[k]);
      pool->Move(left_leaf, right_leaf);
      pool->Get(left_leaf, &smaller_multi_histograms_[k]);
    } else {
      has_parent = pool->Get(left_leaf, &larger_multi_histograms_[k]);
      pool->Get(right_leaf, &smaller_multi_histograms_[k]);
    }
    if (has_parent) {
      parent_multi_histograms_[k] = larger_multi_histograms_[k];
    }
  }
  return true;
}

void SerialTreeLearner::FindBestSplitsMultiOutput(const Tree* tree) {
  Common::FunctionTimer fun_timer("SerialTreeLearner::FindBestSplitsMultiOutput", global_timer);
  std::vector<int8_t> is_feature_used(num_features_, 0);
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    if (!col_sampler_.is_feature_used_bytree()[feature_index]) continue;
    if (parent_multi_histograms_[0] != nullptr
        && !parent_multi_histograms_[0][feature_index].is_splittable()) {
      smaller_multi_histograms_[0][feature_index].set_is_splittable(false);
      continue;
    }
    is_feature_used[feature_index] = 1;
  }
  const bool use_subtract = parent_multi_histograms_[0] != nullptr;
  const bool has_larger = larger_leaf_splits_->leaf_index() >= 0;

  {
    Common::FunctionTimer hist_timer("SerialTreeLearner::ConstructHistogramsMultiOutput", global_timer);
    for (int k = 0; k < num_outputs_; ++k) {
      train_data_->ConstructHistograms<false, 0>(
          is_feature_used, smaller_leaf_splits_->data_indices(),
          smaller_leaf_splits_->num_data_in_leaf(), multi_gradients_[k], multi_hessians_[k],
          ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(),
          smaller_multi_histograms_[k][0].RawData() - kHistOffset);
      if (has_larger && !use_subtract) {
        train_data_->ConstructHistograms<false, 0>(
            is_feature_used, larger_leaf_splits_->data_indices(),
            larger_leaf_splits_->num_data_in_leaf(), multi_gradients_[k], multi_hessians_[k],
            ordered_gradients_.data(), ordered_hessians_.data(), share_state_.get(),
            larger_multi_histograms_[k][0].RawData() - kHistOffset);
      }
    }
  }

  const int smaller_leaf = smaller_leaf_splits_->leaf_index();
  const int larger_leaf = larger_leaf_splits_->leaf_index();
  const double* smaller_sum_gradients = multi_leaf_sum_gradients_.data() + static_cast<size_t>(smaller_leaf) * num_outputs_;
  const double* smaller_sum_hessians = multi_leaf_sum_hessians_.data() + static_cast<size_t>(smaller_leaf) * num_outputs_;
  const double* larger_sum_gradients = has_larger ? multi_leaf_sum_gradients_.data() + static_cast<size_t>(larger_leaf) * num_outputs_ : nullptr;
  const double* larger_sum_hessians = has_larger ? multi_leaf_sum_hessians_.data() + static_cast<size_t>(larger_leaf) * num_outputs_ : nullptr;
  const data_size_t smaller_num_data = smaller_leaf_splits_->num_data_in_leaf();
  const data_size_t larger_num_data = has_larger ? larger_leaf_splits_->num_data_in_leaf() : 0;

  std::vector<int8_t> smaller_node_used_features = col_sampler_.GetByNode(tree, smaller_leaf);
  std::vector<int8_t> larger_node_used_features;
  if (has_larger) {
    larger_node_used_features = col_sampler_.GetByNode(tree, larger_leaf);
  }
  std::vector<SplitInfo> smaller_best(share_state_->num_threads);
  std::vector<SplitInfo> larger_best(share_state_->num_threads);

  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(share_state_->num_threads)
  for (int feature_index = 0; feature_index < num_features_; ++feature_index) {
    OMP_LOOP_EX_BEGIN();
    if (!is_feature_used[feature_index]) {
      continue;
    }
    const int tid = omp_get_thread_num();
    const int real_fidx = train_data_->RealFeatureIndex(feature_index);
    std::vector<FeatureHistogram*> feature_histograms(num_outputs_);

    for (int k = 0; k < num_outputs_; ++k) {
      train_data_->FixHistogram(feature_index, smaller_sum_gradients[k], smaller_sum_hessians[k],
                                smaller_multi_histograms_[k][feature_index].RawData());
      feature_histograms[k] = &smaller_multi_histograms_[k][feature_index];
    }
    {
      SplitInfo new_split;
      MultiOutputSplitFinder finder(feature_histograms.data(), num_outputs_, smaller_sum_gradients,
                                    smaller_sum_hessians, smaller_num_data);
      smaller_multi_histograms_[0][feature_index].set_is_splittable(finder.Find(&new_split));
      new_split.feature = real_fidx;
      if (new_split > smaller_best[tid] && smaller_node_used_features[feature_index]) {
        smaller_best[tid] = new_split;
      }
    }

    if (!has_larger) {
      continue;
    }
    for (int k = 0; k < num_outputs_; ++k) {
      if (use_subtract) {
        larger_multi_histograms_[k][feature_index].Subtract<false>(smaller_multi_histograms_[k][feature_index]);
      } else {
        train_data_->FixHistogram(feature_index, larger_sum_gradients[k], larger_sum_hessians[k],
                                  larger_multi_histograms_[k][feature_index].RawData());
      }
      feature_histograms[k] = &larger_multi_histograms_[k][feature_index];
    }
    {
      SplitInfo new_split;
      MultiOutputSplitFinder finder(feature_histograms.data(), num_outputs_, larger_sum_gradients,
                                    larger_sum_hessians, larger_num_data);
      larger_multi_histograms_[0][feature_index].set_is_splittable(finder.Find(&new_split));
      new_split.feature = real_fidx;
      if (new_split > larger_best[tid] && larger_node_used_features[feature_index]) {
        larger_best[tid] = new_split;
      }
    }
    OMP_LOOP_EX_END();
  }
  OMP_THROW_EX();

  best_split_per_leaf_[smaller_leaf] = smaller_best[ArrayArgs<SplitInfo>::ArgMax(smaller_best)];
  if (has_larger) {
    best_split_per_leaf_[larger_leaf] = larger_best[ArrayArgs<SplitInfo>::ArgMax(larger_best)];
  }
}

void SerialTreeLearner::FitLeafOutputs(Tree* tree, const score_t* gradients, const score_t* hessians) const {
  CHECK_LE(tree->num_leaves(), data_partition_->num_leaves());
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < tree->num_leaves(); ++i) {
    data_size_t cnt_leaf_data = 0;
    const data_size_t* indices = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
    double sum_gradient = 0.0;
    double sum_hessian = kEpsilon;
    for (data_size_t j = 0; j < cnt_leaf_data; ++j) {
      sum_gradient += gradients[indices[j]];
      sum_hessian += hessians[indices[j]];
    }
    tree->SetLeafOutput(i, FeatureHistogram::CalculateSplittedLeafOutput<true, true, false>(
        sum_gradient, sum_hessian, config_->lambda_l1, config_->lambda_l2,
        config_->max_delta_step, 0.0, cnt_leaf_data, 0.0));
  }
}

void SerialTreeLearner::RenewTreeOutputMulti(Tree* tree, const ObjectiveFunction* obj,
                                             std::function<double(const label_t*, int)> residual_getter,
                                             data_size_t total_num_data, const data_size_t* bag_indices,
                                             data_size_t bag_cnt, int output_index) const {
  if (obj == nullptr || !obj->IsRenewTreeOutput()) {
    return;
  }
  CHECK_LE(tree->num_leaves(), data_partition_->num_leaves());
  const data_size_t* bag_mapper = nullptr;
  if (total_num_data != num_data_) {
    CHECK_EQ(bag_cnt, num_data_);
    bag_mapper = bag_indices;
  }
  #pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
  for (int i = 0; i < tree->num_leaves(); ++i) {
    const double output = static_cast<double>(tree->LeafOutput(i));
    data_size_t cnt_leaf_data = 0;
    const data_size_t* index_mapper = data_partition_->GetIndexOnLeaf(i, &cnt_leaf_data);
    if (cnt_leaf_data > 0) {
      tree->SetLeafOutput(i, obj->RenewTreeOutputMulti(output, residual_getter, index_mapper, bag_mapper,
                                                       cnt_leaf_data, output_index));
    }
  }
}

}  // namespace LightGBM
