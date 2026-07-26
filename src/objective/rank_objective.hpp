/*!
 * Copyright (c) 2020 Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#ifndef LIGHTGBM_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_
#define LIGHTGBM_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_

#include <LightGBM/metric.h>
#include <LightGBM/objective_function.h>
#include <LightGBM/utils/log.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace LightGBM {

/*!
 * \brief Objective function for Ranking
 */
class RankingObjective : public ObjectiveFunction {
 public:
  explicit RankingObjective(const Config& config)
      : seed_(config.objective_seed) {
    learning_rate_ = config.learning_rate;
    position_bias_regularization_ = config.lambdarank_position_bias_regularization;
  }

  explicit RankingObjective(const std::vector<std::string>&) : seed_(0) {}

  ~RankingObjective() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    num_data_ = num_data;
    // get label
    label_ = metadata.label();
    // get weights
    weights_ = metadata.weights();
    // get positions
    positions_ = metadata.positions();
    // get position ids
    position_ids_ = metadata.position_ids();
    // get number of different position ids
    num_position_ids_ = static_cast<data_size_t>(metadata.num_position_ids());
    // get boundaries
    query_boundaries_ = metadata.query_boundaries();
    if (query_boundaries_ == nullptr) {
      Log::Fatal("Ranking tasks require query information");
    }
    num_queries_ = metadata.num_queries();
    // initialize position bias vectors
    pos_biases_.resize(num_position_ids_, 0.0);
  }

  void GetGradients(const double* score, const data_size_t num_sampled_queries, const data_size_t* sampled_query_indices,
                    score_t* gradients, score_t* hessians) const override {
    const data_size_t num_queries = (sampled_query_indices == nullptr ? num_queries_ : num_sampled_queries);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(guided)
    for (data_size_t i = 0; i < num_queries; ++i) {
      const data_size_t query_index = (sampled_query_indices == nullptr ? i : sampled_query_indices[i]);
      const data_size_t start = query_boundaries_[query_index];
      const data_size_t cnt = query_boundaries_[query_index + 1] - query_boundaries_[query_index];
      std::vector<double> score_adjusted;
      if (num_position_ids_ > 0 && apply_position_score_adjustment_) {
        for (data_size_t j = 0; j < cnt; ++j) {
          score_adjusted.push_back(score[start + j] + pos_biases_[positions_[start + j]]);
        }
      }
      GetGradientsForOneQuery(query_index, cnt, label_ + start,
                              (num_position_ids_ > 0 && apply_position_score_adjustment_) ? score_adjusted.data() : score + start,
                              gradients + start, hessians + start);
      if (weights_ != nullptr) {
        for (data_size_t j = 0; j < cnt; ++j) {
          gradients[start + j] =
              static_cast<score_t>(gradients[start + j] * weights_[start + j]);
          hessians[start + j] =
              static_cast<score_t>(hessians[start + j] * weights_[start + j]);
        }
      }
    }
    if (num_position_ids_ > 0 && apply_position_score_adjustment_) {
      UpdatePositionBiasFactors(gradients, hessians);
    }
  }

  void GetGradients(const double* score, score_t* gradients, score_t* hessians) const override {
    GetGradients(score, num_queries_, nullptr, gradients, hessians);
  }

  virtual void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                       const label_t* label,
                                       const double* score, score_t* lambdas,
                                       score_t* hessians) const = 0;

  virtual void UpdatePositionBiasFactors(const score_t* /*lambdas*/, const score_t* /*hessians*/) const {}

  const char* GetName() const override = 0;

  std::string ToString() const override {
    std::stringstream str_buf;
    str_buf << GetName();
    return str_buf.str();
  }

  bool NeedAccuratePrediction() const override { return false; }

 protected:
  int seed_;
  data_size_t num_queries_;
  /*! \brief Number of data */
  data_size_t num_data_;
  /*! \brief Pointer of label */
  const label_t* label_;
  /*! \brief Pointer of weights */
  const label_t* weights_;
  /*! \brief Pointer of positions */
  const data_size_t* positions_;
  /*! \brief Pointer of position IDs */
  const std::string* position_ids_;
  /*! \brief Pointer of label */
  data_size_t num_position_ids_;
  /*! \brief Query boundaries */
  const data_size_t* query_boundaries_;
  /*! \brief Position bias factors */
  mutable std::vector<label_t> pos_biases_;
  /*! \brief Learning rate to update position bias factors */
  double learning_rate_;
  /*! \brief Position bias regularization */
  double position_bias_regularization_;
  /*! \brief Whether to apply GAM-style position score adjustment.
   *  Disabled when IPW (unbiased) debiasing is active to prevent double-debiasing. */
  bool apply_position_score_adjustment_ = true;
};

/*!
 * \brief Objective function for LambdaRank with NDCG
 */
class LambdarankNDCG : public RankingObjective {
 public:
  explicit LambdarankNDCG(const Config& config)
      : RankingObjective(config),
        sigmoid_(config.sigmoid),
        norm_(config.lambdarank_norm),
        truncation_level_(config.lambdarank_truncation_level),
        unbiased_(config.lambdarank_unbiased),
        bias_p_norm_(config.lambdarank_bias_p_norm) {
    label_gain_ = config.label_gain;
    // initialize DCG calculator
    DCGCalculator::DefaultLabelGain(&label_gain_);
    DCGCalculator::Init(label_gain_);
    sigmoid_table_.clear();
    inverse_max_dcgs_.clear();
    if (sigmoid_ <= 0.0) {
      Log::Fatal("Sigmoid param %f should be greater than zero", sigmoid_);
    }
  
    #pragma omp parallel
    #pragma omp master
    {
      num_threads_ = omp_get_num_threads();
    }
    position_bias_regularizer = 1.0f / (1.0f + bias_p_norm_);

    if (unbiased_) {
      Log::Info("Unbiased Lambdamart Activated!");
      // Disable GAM-style position score adjustment when using IPW debiasing
      // to prevent double-debiasing (IPW handles position bias via i_biases_pow_/j_biases_pow_)
      apply_position_score_adjustment_ = false;
    }
  }

  explicit LambdarankNDCG(const std::vector<std::string>& strs)
      : RankingObjective(strs) {}

  ~LambdarankNDCG() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    DCGCalculator::CheckMetadata(metadata, num_queries_);
    DCGCalculator::CheckLabel(label_, num_data_);
    inverse_max_dcgs_.resize(num_queries_);
#pragma omp parallel for num_threads(OMP_NUM_THREADS()) schedule(static)
    for (data_size_t i = 0; i < num_queries_; ++i) {
      inverse_max_dcgs_[i] = DCGCalculator::CalMaxDCGAtK(
          truncation_level_, label_ + query_boundaries_[i],
          query_boundaries_[i + 1] - query_boundaries_[i]);

      if (inverse_max_dcgs_[i] > 0.0) {
        inverse_max_dcgs_[i] = 1.0f / inverse_max_dcgs_[i];
      }
    }
    // construct Sigmoid table to speed up Sigmoid transform
    ConstructSigmoidTable();


    // initialize position bias vectors
    InitPositionBiasesAndGradients();
  }

  void GetGradients(const double* score, score_t* gradients,
                    score_t* hessians) const override {
    RankingObjective::GetGradients(score, gradients, hessians);

    if (unbiased_) { UpdatePositionBiasesAndGradients(); }
  }

  inline void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    // get thread id
    const int tid = omp_get_thread_num();

    // get max DCG on current query
    const double inverse_max_dcg = inverse_max_dcgs_[query_id];
    // initialize with zero
    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] = 0.0f;
      hessians[i] = 0.0f;
    }
    // get sorted indices for scores
    std::vector<data_size_t> sorted_idx(cnt);
    for (data_size_t i = 0; i < cnt; ++i) {
      sorted_idx[i] = i;
    }
    std::stable_sort(
        sorted_idx.begin(), sorted_idx.end(),
        [score](data_size_t a, data_size_t b) { return score[a] > score[b]; });
    // get best and worst score
    const double best_score = score[sorted_idx[0]];
    data_size_t worst_idx = cnt - 1;
    if (worst_idx > 0 && score[sorted_idx[worst_idx]] == kMinScore) {
      worst_idx -= 1;
    }
    const double worst_score = score[sorted_idx[worst_idx]];
    double sum_lambdas = 0.0;
    // start accumulate lambdas by pairs that contain at least one document above truncation level
    for (data_size_t i = 0; i < cnt - 1 && i < truncation_level_; ++i) {
      if (score[sorted_idx[i]] == kMinScore) {
        continue;
      }
      for (data_size_t j = i + 1; j < cnt; ++j) {
        if (score[sorted_idx[j]] == kMinScore) {
          continue;
        }
        // skip pairs with the same labels
        if (label[sorted_idx[i]] == label[sorted_idx[j]]) {
          continue;
        }
        data_size_t high_rank, low_rank;
        if (label[sorted_idx[i]] > label[sorted_idx[j]]) {
          high_rank = i;
          low_rank = j;
        } else {
          high_rank = j;
          low_rank = i;
        }
        const data_size_t high = sorted_idx[high_rank];
        const int high_label = static_cast<int>(label[high]);
        const double high_score = score[high];
        const double high_label_gain = label_gain_[high_label];
        const double high_discount = DCGCalculator::GetDiscount(high_rank);
        const data_size_t low = sorted_idx[low_rank];
        const int low_label = static_cast<int>(label[low]);
        const double low_score = score[low];
        const double low_label_gain = label_gain_[low_label];
        const double low_discount = DCGCalculator::GetDiscount(low_rank);

        const double delta_score = high_score - low_score;

        // get dcg gap
        const double dcg_gap = high_label_gain - low_label_gain;
        // get discount of this pair
        const double paired_discount = fabs(high_discount - low_discount);
        // get delta NDCG
        double delta_pair_NDCG = dcg_gap * paired_discount * inverse_max_dcg;
        // regular the delta_pair_NDCG by score distance
        if ((norm_ || unbiased_) && best_score != worst_score) {
          delta_pair_NDCG /= (0.01f + fabs(delta_score));
        }
        // calculate lambda for this pair
        double p_lambda = GetSigmoid(delta_score);
        double p_hessian = p_lambda * (1.0f - p_lambda);

        int debias_high_rank, debias_low_rank;
        if (num_position_ids_ > 0) {
          // use actual presentation positions from training data with bounds checking
          const data_size_t start = query_boundaries_[query_id];
          debias_high_rank = std::max(0, std::min(static_cast<int>(positions_[start + high]), ipw_bias_size_ - 1));
          debias_low_rank = std::max(0, std::min(static_cast<int>(positions_[start + low]), ipw_bias_size_ - 1));
        } else {
          // fall back to document indices as proxy for position
          debias_high_rank = static_cast<int>(std::min(high, truncation_level_ - 1));
          debias_low_rank = static_cast<int>(std::min(low, truncation_level_ - 1));
        }

        if (unbiased_) {
          // clamp p_lambda to avoid log(1 / 0) = inf
          const double safe_p_lambda = std::min(p_lambda, 1.0 - 1e-12);
          double p_cost = log(1.0f / (1.0f - safe_p_lambda)) * delta_pair_NDCG;

          // more relevant (clicked) gets debiased by less relevant (unclicked)
          i_costs_buffer_[tid][debias_high_rank] += p_cost / j_biases_pow_[debias_low_rank];
          i_counts_buffer_[tid][debias_high_rank] += 1;

          j_costs_buffer_[tid][debias_low_rank] += p_cost / i_biases_pow_[debias_high_rank];  // and vice versa
          j_counts_buffer_[tid][debias_low_rank] += 1;
        }
        
        // update
        p_lambda *= -sigmoid_ * delta_pair_NDCG / i_biases_pow_[debias_high_rank] / j_biases_pow_[debias_low_rank];
        p_hessian *= sigmoid_ * sigmoid_ * delta_pair_NDCG / i_biases_pow_[debias_high_rank] / j_biases_pow_[debias_low_rank];
        lambdas[low] -= static_cast<score_t>(p_lambda);
        hessians[low] += static_cast<score_t>(p_hessian);
        lambdas[high] += static_cast<score_t>(p_lambda);
        hessians[high] += static_cast<score_t>(p_hessian);
        // lambda is negative, so use minus to accumulate
        sum_lambdas -= 2 * p_lambda;
      }
    }
    if (norm_ && sum_lambdas > 0) {
      double norm_factor = std::log2(1 + sum_lambdas) / sum_lambdas;
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = static_cast<score_t>(lambdas[i] * norm_factor);
        hessians[i] = static_cast<score_t>(hessians[i] * norm_factor);
      }
    }
  }

  inline double GetSigmoid(double score) const {
    if (score <= min_sigmoid_input_) {
      // too small, use lower bound
      return sigmoid_table_[0];
    } else if (score >= max_sigmoid_input_) {
      // too large, use upper bound
      return sigmoid_table_[_sigmoid_bins - 1];
    } else {
      return sigmoid_table_[static_cast<size_t>((score - min_sigmoid_input_) *
                                                sigmoid_table_idx_factor_)];
    }
  }

  void ConstructSigmoidTable() {
    // get boundary
    min_sigmoid_input_ = min_sigmoid_input_ / sigmoid_ / 2;
    max_sigmoid_input_ = -min_sigmoid_input_;
    sigmoid_table_.resize(_sigmoid_bins);
    // get score to bin factor
    sigmoid_table_idx_factor_ =
        _sigmoid_bins / (max_sigmoid_input_ - min_sigmoid_input_);
    // cache
    for (size_t i = 0; i < _sigmoid_bins; ++i) {
      const double score = i / sigmoid_table_idx_factor_ + min_sigmoid_input_;
      sigmoid_table_[i] = 1.0f / (1.0f + std::exp(score * sigmoid_));
    }
  }

  void UpdatePositionBiasFactors(const score_t* lambdas, const score_t* hessians) const override {
    /// get number of threads
    int num_threads = OMP_NUM_THREADS();
    // create per-thread buffers for first and second derivatives of utility w.r.t. position bias factors
    std::vector<double> bias_first_derivatives(num_position_ids_ * num_threads, 0.0);
    std::vector<double> bias_second_derivatives(num_position_ids_ * num_threads, 0.0);
    std::vector<int> instance_counts(num_position_ids_ * num_threads, 0);
    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (data_size_t i = 0; i < num_data_; i++) {
      // get thread ID
      const int tid = omp_get_thread_num();
      size_t offset = static_cast<size_t>(positions_[i] + tid * num_position_ids_);
      // accumulate first derivatives of utility w.r.t. position bias factors, for each position
      bias_first_derivatives[offset] -= lambdas[i];
      // accumulate second derivatives of utility w.r.t. position bias factors, for each position
      bias_second_derivatives[offset] -= hessians[i];
      instance_counts[offset]++;
    }
    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (data_size_t i = 0; i < num_position_ids_; i++) {
      double bias_first_derivative = 0.0;
      double bias_second_derivative = 0.0;
      int instance_count = 0;
      // aggregate derivatives from per-thread buffers
      for (int tid = 0; tid < num_threads; tid++) {
        size_t offset = static_cast<size_t>(i + tid * num_position_ids_);
        bias_first_derivative += bias_first_derivatives[offset];
        bias_second_derivative += bias_second_derivatives[offset];
        instance_count += instance_counts[offset];
      }
      // L2 regularization on position bias factors
      bias_first_derivative -= pos_biases_[i] * position_bias_regularization_ * instance_count;
      bias_second_derivative -= position_bias_regularization_ * instance_count;
      // do Newton-Raphson step to update position bias factors
      pos_biases_[i] += learning_rate_ * bias_first_derivative / (std::abs(bias_second_derivative) + 0.001);
      // clamp pos_biases_ to [-5.0, 5.0] to prevent position bias factor from saturating the sigmoid gradients
      pos_biases_[i] = static_cast<label_t>(std::max(-5.0, std::min(5.0, static_cast<double>(pos_biases_[i]))));
    }
    LogDebugPositionBiasFactors();
  }

  void InitPositionBiasesAndGradients() {
    // when position data is provided, size bias arrays to num_position_ids_
    // so each actual presentation slot gets its own bias estimate;
    // otherwise fall back to truncation_level_ (original behavior)
    ipw_bias_size_ = (num_position_ids_ > 0 && unbiased_) ? num_position_ids_ : truncation_level_;

    i_biases_pow_.resize(ipw_bias_size_);
    j_biases_pow_.resize(ipw_bias_size_);
    i_costs_.resize(ipw_bias_size_);
    j_costs_.resize(ipw_bias_size_);
    i_counts_.resize(ipw_bias_size_);
    j_counts_.resize(ipw_bias_size_);

    for (int i = 0; i < ipw_bias_size_; ++i) {
      // init position biases
      i_biases_pow_[i] = 1.0f;
      j_biases_pow_[i] = 1.0f;

      // init position gradients & counts
      i_costs_[i] = 0.0f;
      j_costs_[i] = 0.0f;
      i_counts_[i] = 0;
      j_counts_[i] = 0;
    }

    // init gradient buffers for gathering results across threads
    i_costs_buffer_.clear();
    j_costs_buffer_.clear();
    i_counts_buffer_.clear();
    j_counts_buffer_.clear();
    for (int i = 0; i < num_threads_; i++) {
      i_costs_buffer_.emplace_back(ipw_bias_size_, 0.0f);
      j_costs_buffer_.emplace_back(ipw_bias_size_, 0.0f);
      i_counts_buffer_.emplace_back(ipw_bias_size_, 0);
      j_counts_buffer_.emplace_back(ipw_bias_size_, 0);
    }
    if (num_position_ids_ > 0 && unbiased_) {
      Log::Info("Initialized IPW position biases with %d actual position slots", ipw_bias_size_);
    } else {
      Log::Info("Initialized IPW position biases with truncation_level=%d", ipw_bias_size_);
    }
  }

  void UpdatePositionBiasesAndGradients() const {
    // accumulate the parallel results
    for (int i = 0; i < num_threads_; i++) {
      for (int j = 0; j < ipw_bias_size_; j++) {
        i_costs_[j] += i_costs_buffer_[i][j];
        i_counts_[j] += i_counts_buffer_[i][j];
        j_costs_[j] += j_costs_buffer_[i][j];
        j_counts_[j] += j_counts_buffer_[i][j];
      }
    }

    for (int i = 0; i < num_threads_; i++) {
      for (int j = 0; j < ipw_bias_size_; j++) {
        // clear buffer for next run
        i_costs_buffer_[i][j] = 0.0f;
        i_counts_buffer_[i][j] = 0;
        j_costs_buffer_[i][j] = 0.0f;
        j_counts_buffer_[i][j] = 0;
      }
    }

    // calculate normalized average costs per pair
    double i_avg_0 = (i_counts_[0] > 0) ? (i_costs_[0] / i_counts_[0]) : 1.0;
    double j_avg_0 = (j_counts_[0] > 0) ? (j_costs_[0] / j_counts_[0]) : 1.0;

    for (int i = 0; i < ipw_bias_size_; i++) {
      double i_avg_i = (i_counts_[i] > 0) ? (i_costs_[i] / i_counts_[i]) : 0.0;
      double j_avg_i = (j_counts_[i] > 0) ? (j_costs_[i] / j_counts_[i]) : 0.0;

      double i_ratio = (i_avg_0 > 1e-12) ? (i_avg_i / i_avg_0) : 1.0;
      double j_ratio = (j_avg_0 > 1e-12) ? (j_avg_i / j_avg_0) : 1.0;

      // Propensity clipping: keep propensity ratio within valid bounds [0.05, 1.0]
      i_ratio = std::max(0.05, std::min(1.0, i_ratio));
      j_ratio = std::max(0.05, std::min(1.0, j_ratio));

      i_biases_pow_[i] = static_cast<label_t>(pow(i_ratio, position_bias_regularizer));
      j_biases_pow_[i] = static_cast<label_t>(pow(j_ratio, position_bias_regularizer));
    }

    LogDebugPositionBiases();

    for (int i = 0; i < ipw_bias_size_; i++) {
      // Clear position info
      i_costs_[i] = 0.0f;
      i_counts_[i] = 0;
      j_costs_[i] = 0.0f;
      j_counts_[i] = 0;
    }
  }

  const char* GetName() const override { return "lambdarank"; }

 protected:
   void LogDebugPositionBiases() const {
    std::stringstream message_stream;
    message_stream  << std::setw(10) << "position"
                    << std::setw(15) << "bias_i"
                    << std::setw(15) << "bias_j"
                    << std::setw(15) << "i_cost"
                    << std::setw(15) << "j_cost"
                    << std::endl;
    Log::Debug(message_stream.str().c_str());
    message_stream.str("");

    for (int i = 0; i < ipw_bias_size_; ++i) {
      message_stream  << std::setw(10) << i
                      << std::setw(15) << i_biases_pow_[i]
                      << std::setw(15) << j_biases_pow_[i]
                      << std::setw(15) << i_costs_[i]
                      << std::setw(15) << j_costs_[i];
      Log::Debug(message_stream.str().c_str());
      message_stream.str("");
    }
  }

  void LogDebugPositionBiasFactors() const {
    std::stringstream message_stream;
    message_stream << std::setw(15) << "position"
      << std::setw(15) << "bias_factor"
      << std::endl;
    Log::Debug(message_stream.str().c_str());
    message_stream.str("");
    for (int i = 0; i < num_position_ids_; ++i) {
      message_stream << std::setw(15) << position_ids_[i]
        << std::setw(15) << pos_biases_[i];
      Log::Debug(message_stream.str().c_str());
      message_stream.str("");
    }
  }
  /*! \brief Sigmoid param */
  double sigmoid_;
  /*! \brief Normalize the lambdas or not */
  bool norm_;
  /*! \brief Truncation position for max DCG */
  int truncation_level_;
  /*! \brief Cache inverse max DCG, speed up calculation */
  std::vector<double> inverse_max_dcgs_;
  /*! \brief Cache result for sigmoid transform to speed up */
  std::vector<double> sigmoid_table_;
  /*! \brief Gains for labels */
  std::vector<double> label_gain_;
  /*! \brief Number of bins in simoid table */
  size_t _sigmoid_bins = 1024 * 1024;
  /*! \brief Minimal input of sigmoid table */
  double min_sigmoid_input_ = -50;
  /*! \brief Maximal input of Sigmoid table */
  double max_sigmoid_input_ = 50;
  /*! \brief Factor that covert score to bin in Sigmoid table */
  double sigmoid_table_idx_factor_;

  // bias correction variables
  /*! \brief power of (click) position biases */
  mutable std::vector<label_t> i_biases_pow_;

  /*! \brief power of (unclick) position biases */
  mutable std::vector<label_t> j_biases_pow_;

  // mutable double position cost & count buffers;
  mutable std::vector<label_t> i_costs_;
  mutable std::vector<int> i_counts_;
  mutable std::vector<std::vector<label_t>> i_costs_buffer_;
  mutable std::vector<std::vector<int>> i_counts_buffer_;

  mutable std::vector<label_t> j_costs_;
  mutable std::vector<int> j_counts_;
  mutable std::vector<std::vector<label_t>> j_costs_buffer_;
  mutable std::vector<std::vector<int>> j_counts_buffer_;

  /*! 
   * \brief Should use lambdarank with position bias correction
   * [arxiv.org/pdf/1809.05818.pdf]
   */
  bool unbiased_;

  /*! \brief Position bias regularizer norm */
  double bias_p_norm_;

  /*! \brief Position bias regularizer exponent, 1 / (1 + bias_p_norm_) */
  double position_bias_regularizer;

  /*! \brief Number of threads */
  int num_threads_;

  /*! \brief Size of IPW bias arrays: num_position_ids_ when position data
   *  is provided with unbiased mode, otherwise truncation_level_ */
  int ipw_bias_size_;
};

/*!
 * \brief Implementation of the learning-to-rank objective function, XE_NDCG
 * [arxiv.org/abs/1911.09798].
 */
class RankXENDCG : public RankingObjective {
 public:
  explicit RankXENDCG(const Config& config) : RankingObjective(config) {}

  explicit RankXENDCG(const std::vector<std::string>& strs)
      : RankingObjective(strs) {}

  ~RankXENDCG() {}

  void Init(const Metadata& metadata, data_size_t num_data) override {
    RankingObjective::Init(metadata, num_data);
    for (data_size_t i = 0; i < num_queries_; ++i) {
      rands_.emplace_back(seed_ + i);
    }
  }

  inline void GetGradientsForOneQuery(data_size_t query_id, data_size_t cnt,
                                      const label_t* label, const double* score,
                                      score_t* lambdas,
                                      score_t* hessians) const override {
    // Skip groups with too few items.
    if (cnt <= 1) {
      for (data_size_t i = 0; i < cnt; ++i) {
        lambdas[i] = 0.0f;
        hessians[i] = 0.0f;
      }
      return;
    }

    // Turn scores into a probability distribution using Softmax.
    std::vector<double> rho(cnt, 0.0);
    Common::Softmax(score, rho.data(), cnt);

    // An auxiliary buffer of parameters used to form the ground-truth
    // distribution and compute the loss.
    std::vector<double> params(cnt);

    double inv_denominator = 0;
    for (data_size_t i = 0; i < cnt; ++i) {
      params[i] = Phi(label[i], rands_[query_id].NextFloat());
      inv_denominator += params[i];
    }
    // sum_labels will always be positive number
    inv_denominator = 1. / std::max<double>(kEpsilon, inv_denominator);

    // Approximate gradients and inverse Hessian.
    // First order terms.
    double sum_l1 = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      double term = -params[i] * inv_denominator + rho[i];
      lambdas[i] = static_cast<score_t>(term);
      // Params will now store terms needed to compute second-order terms.
      params[i] = term / (1. - rho[i]);
      sum_l1 += params[i];
    }
    // Second order terms.
    double sum_l2 = 0.0;
    for (data_size_t i = 0; i < cnt; ++i) {
      double term = rho[i] * (sum_l1 - params[i]);
      lambdas[i] += static_cast<score_t>(term);
      // Params will now store terms needed to compute third-order terms.
      params[i] = term / (1. - rho[i]);
      sum_l2 += params[i];
    }
    for (data_size_t i = 0; i < cnt; ++i) {
      lambdas[i] += static_cast<score_t>(rho[i] * (sum_l2 - params[i]));
      hessians[i] = static_cast<score_t>(rho[i] * (1.0 - rho[i]));
    }
  }

  double Phi(const label_t l, double g) const {
    return Common::Pow(2, static_cast<int>(l)) - g;
  }

  const char* GetName() const override { return "rank_xendcg"; }

 protected:
  mutable std::vector<Random> rands_;
};

}  // namespace LightGBM
#endif  // LIGHTGBM_SRC_OBJECTIVE_RANK_OBJECTIVE_HPP_
