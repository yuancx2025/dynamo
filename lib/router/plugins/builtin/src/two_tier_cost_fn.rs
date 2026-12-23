// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-tier worker-selection cost function.
//!
//! Dynamo's built-in selector folds cache overlap and load into one additive cost. This policy
//! instead ranks on two tiers, taking the first that applies. For each eligible worker it reads
//! device and host-pinned KV overlap and active-request count, then:
//!
//! 1. Load tier: if active-request spread exceeds `balance_abs_threshold` and the largest count
//!    exceeds `balance_rel_threshold` times the smallest, select the worker with the fewest active
//!    requests.
//! 2. Cache tier: otherwise, if the largest *effective* KV overlap is strictly greater than
//!    `cache_threshold` of the request's block count, select the least-loaded worker holding that
//!    maximum overlap. Effective overlap is `device_blocks + host_cache_hit_weight * host_blocks`.
//! 3. Otherwise, select the least-loaded worker.
//!
//! Both load gates must hold to take step 1, so load displaces cache affinity only when the
//! imbalance is both large in absolute terms and disproportionate.
//!
//! With `prefill_gate_tokens` or a positive `kv_weight`, and only for requests that track prefill
//! tokens, steps 2 and 3 rank by an estimated token cost instead of active requests alone:
//!
//! `booked_prefill + uncached_prompt_tokens + kv_weight * decode_cost_blocks * block_size`
//!
//! Active requests break residual ties. When `prefill_gate_tokens` is set, the cache tier keeps
//! the best overlap match only while its cost is within that many tokens of the lowest eligible
//! cost; otherwise selection falls through to step 3. The load tier still gates and picks on
//! active requests. Both settings default off, so stock two-tier ranking is unchanged.
//!
//! The thresholds and selection order are the exact implementation ported from
//! `experimental/sgl-router`'s `cache_aware_zmq` policy, using Dynamo's authoritative device-KV
//! overlap instead of that router's own approximate cache history. The thresholds are exposed as
//! instance parameters defaulting to that router's values.
//!
//! The weight on host-pinned blocks is the router-wide [`SelectionConfig::host_cache_hit_weight`]
//! (`DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, default 0.75), the same one the built-in selector uses.
//! Setting it to 0.0 reproduces the ported router's device-only cache ranking.
//!
//! Ties between equally ranked workers resolve on candidate row order, which the host leaves
//! unspecified. This matches the ported implementation; note that Dynamo's built-in selector
//! instead samples uniformly among ties.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::*;

/// Policy type selected under a `worker_selection` role.
pub const POLICY_TYPE: &str = "dynamo-two-tier-cost-fn";

/// Keep these equal to `experimental/sgl-router`'s `cache_aware_zmq` defaults, so an instance
/// uses the same load gates and cache threshold.
const DEFAULT_CACHE_THRESHOLD: f64 = 0.5;
const DEFAULT_BALANCE_ABS_THRESHOLD: usize = 32;
const DEFAULT_BALANCE_REL_THRESHOLD: f64 = 1.1;
const DEFAULT_KV_WEIGHT: f64 = 0.0;

/// Tunables for [`POLICY_TYPE`], named after their `sgl-router` counterparts where those exist.
///
/// Every field is optional. Unknown keys are rejected at startup rather than ignored,
/// so a misremembered name fails loudly.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Parameters {
    /// Minimum effective cache overlap on the best worker, as a fraction of request blocks,
    /// before the cache tier applies. Compared strictly.
    cache_threshold: f64,
    /// Minimum active-request spread before the load tier applies.
    balance_abs_threshold: usize,
    /// Minimum ratio of largest to smallest active-request count before the load tier applies.
    balance_rel_threshold: f64,
    /// When set, for requests that track prefill, keep the best cache match only if its
    /// estimated token cost is within this many tokens of the lowest eligible cost.
    prefill_gate_tokens: Option<u64>,
    /// Weight on `decode_cost_blocks * block_size` in the token-cost estimate. Zero (default)
    /// omits the KV footprint term.
    kv_weight: f64,
}

/// Startup values consumed by the picker: the tunables plus the router's host-cache weight.
struct PolicyParameters {
    cache_threshold: f64,
    balance_abs_threshold: usize,
    balance_rel_threshold: f64,
    prefill_gate_tokens: Option<u64>,
    kv_weight: f64,
    host_cache_weight: f64,
}

impl Default for Parameters {
    /// Use the upstream load gates and cache threshold; leave the opt-in cost gate off.
    fn default() -> Self {
        Self {
            cache_threshold: DEFAULT_CACHE_THRESHOLD,
            balance_abs_threshold: DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: DEFAULT_BALANCE_REL_THRESHOLD,
            prefill_gate_tokens: None,
            kv_weight: DEFAULT_KV_WEIGHT,
        }
    }
}

impl Parameters {
    /// Attach the router's host-cache weight.
    fn resolve(self, config: &SelectionConfig) -> PolicyParameters {
        PolicyParameters {
            cache_threshold: self.cache_threshold,
            balance_abs_threshold: self.balance_abs_threshold,
            balance_rel_threshold: self.balance_rel_threshold,
            prefill_gate_tokens: self.prefill_gate_tokens,
            kv_weight: self.kv_weight,
            host_cache_weight: config.host_cache_hit_weight(),
        }
    }

    /// Reject invalid thresholds before constructing the policy.
    fn validate(&self) -> Result<(), WorkerSelectionPolicyProviderError> {
        if !self.cache_threshold.is_finite() || !(0.0..=1.0).contains(&self.cache_threshold) {
            return Err(WorkerSelectionPolicyProviderError::new(
                "cache_threshold must be a finite number between 0.0 and 1.0",
            ));
        }
        if !self.balance_rel_threshold.is_finite() || self.balance_rel_threshold < 1.0 {
            return Err(WorkerSelectionPolicyProviderError::new(
                "balance_rel_threshold must be a finite number greater than or equal to 1.0",
            ));
        }
        if !self.kv_weight.is_finite() || self.kv_weight < 0.0 {
            return Err(WorkerSelectionPolicyProviderError::new(
                "kv_weight must be a finite number greater than or equal to 0.0",
            ));
        }
        Ok(())
    }
}

impl PolicyParameters {
    fn uses_token_cost(&self) -> bool {
        self.prefill_gate_tokens.is_some() || self.kv_weight > 0.0
    }
}

/// One row's ranking inputs. Token cost is meaningful only when cost ranking is active.
#[derive(Clone, Copy)]
struct RowLoad {
    token_cost: f64,
    active_requests: u64,
}

thread_local! {
    /// Each row's load, read once per pick.
    static ROW_LOADS: RefCell<Vec<RowLoad>> = const { RefCell::new(Vec::new()) };
}

/// Fewest active requests among `rows`.
fn least_active(load: &[RowLoad], rows: impl Iterator<Item = usize>) -> Option<usize> {
    rows.min_by_key(|&row| load[row].active_requests)
}

/// Lowest token cost among `rows`, then fewest active requests, when `use_cost`; otherwise
/// fewest active requests alone.
fn least_loaded(
    load: &[RowLoad],
    rows: impl Iterator<Item = usize>,
    use_cost: bool,
) -> Option<usize> {
    rows.min_by(|&left, &right| {
        let by_cost = if use_cost {
            load[left].token_cost.total_cmp(&load[right].token_cost)
        } else {
            Ordering::Equal
        };
        by_cost.then_with(|| load[left].active_requests.cmp(&load[right].active_requests))
    })
}

/// Add disjoint device and host matches with weighted host credit.
fn effective_overlap(cache: WorkerCacheInput<'_>, host_cache_weight: f64) -> f64 {
    cache.device_overlap_blocks() + host_cache_weight * cache.host_overlap_blocks()
}

/// Token-cost estimate used by the opt-in gate and by cost-aware ties / fallback.
fn token_cost(
    load: &WorkerLoadInput,
    cache: WorkerCacheInput<'_>,
    isl_tokens: usize,
    block_size: f64,
    kv_weight: f64,
) -> f64 {
    let (_, cached_tokens) = cache.accounting_cache_estimate();
    let uncached = isl_tokens.saturating_sub(cached_tokens) as f64;
    load.active_prefill_tokens() as f64
        + uncached
        + kv_weight * load.decode_cost_blocks() * block_size
}

/// Apply the load gates, then weighted cache affinity, with least load as the fallback.
///
/// Cache and load rows must describe the same candidates in the same order. Empty or
/// mismatched inputs return `None`; a zero-block request falls back to least load.
/// When `use_token_cost` is set, cache-tier ties and the fallback rank by token cost, and
/// `prefill_gate_tokens` may reject an overloaded cache match.
fn select_row(
    parameters: &PolicyParameters,
    cache: WorkerCacheInputs<'_>,
    load: &[RowLoad],
    request_blocks: u64,
    use_token_cost: bool,
) -> Option<usize> {
    if cache.is_empty() || cache.len() != load.len() {
        return None;
    }

    let min_load = load.iter().map(|row| row.active_requests).min()?;
    let max_load = load.iter().map(|row| row.active_requests).max()?;
    if max_load.saturating_sub(min_load) > parameters.balance_abs_threshold as u64
        && (max_load as f64) > parameters.balance_rel_threshold * (min_load as f64)
    {
        return least_active(load, 0..load.len());
    }

    let max_overlap = cache
        .iter()
        .map(|item| effective_overlap(item, parameters.host_cache_weight))
        .max_by(f64::total_cmp)?;
    let cache_ratio = if request_blocks == 0 {
        0.0
    } else {
        max_overlap / request_blocks as f64
    };
    if cache_ratio > parameters.cache_threshold {
        let cache_winner = least_loaded(
            load,
            cache.iter().enumerate().filter_map(|(row, item)| {
                // Both values use the same expression, so exact equality is intentional.
                (effective_overlap(item, parameters.host_cache_weight) == max_overlap)
                    .then_some(row)
            }),
            use_token_cost,
        )?;
        let keep_cache = match (use_token_cost, parameters.prefill_gate_tokens) {
            (true, Some(gate)) => {
                let min_cost = load
                    .iter()
                    .map(|row| row.token_cost)
                    .min_by(f64::total_cmp)?;
                load[cache_winner].token_cost <= min_cost + gate as f64
            }
            _ => true,
        };
        if keep_cache {
            return Some(cache_winner);
        }
    }

    least_loaded(load, 0..load.len(), use_token_cost)
}

struct TwoTierCostFnPicker {
    parameters: PolicyParameters,
}

impl WorkerPicker for TwoTierCostFnPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // Only `LOAD` rows carry booked prefill and decode footprint. Declaring them also makes
        // the host project every rank's overlap with active prompts; keep that cost behind the
        // opt-in settings.
        if self.parameters.uses_token_cost() {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        } else {
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
        }
    }

    /// Select a candidate row, reporting unavailable cache or load inputs as policy errors.
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let cache = input
            .cache()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
        // Cost ranking applies only when the settings are on *and* this request books prefill.
        let use_token_cost = self.parameters.uses_token_cost() && request.tracks_prefill_tokens();
        ROW_LOADS.with_borrow_mut(|loads| {
            loads.clear();
            if use_token_cost {
                let load = input
                    .load()
                    .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
                let isl_tokens = request.info().isl_tokens();
                let block_size = f64::from(request.block_size());
                for (row_load, row_cache) in load.iter().zip(cache.iter()) {
                    loads.push(RowLoad {
                        token_cost: token_cost(
                            row_load,
                            row_cache,
                            isl_tokens,
                            block_size,
                            self.parameters.kv_weight,
                        ),
                        active_requests: row_load.active_requests() as u64,
                    });
                }
            } else if self.parameters.uses_token_cost() {
                // Settings are on but this request does not track prefill: stock ranking, still
                // reading active requests from the `LOAD` rows the picker declared.
                let load = input
                    .load()
                    .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
                for row_load in load.iter() {
                    loads.push(RowLoad {
                        token_cost: 0.0,
                        active_requests: row_load.active_requests() as u64,
                    });
                }
            } else {
                for row in 0..input.len() {
                    let active_requests = input.active_requests(row).ok_or_else(|| {
                        WorkerSelectionPolicyError::failed("active request counts unavailable")
                    })?;
                    loads.push(RowLoad {
                        token_cost: 0.0,
                        active_requests,
                    });
                }
            }
            select_row(
                &self.parameters,
                cache,
                loads,
                request.request_blocks(),
                use_token_cost,
            )
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
        })
    }
}

/// Build a policy factory with instance overrides taking precedence over router settings.
fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    parameters.validate()?;

    Ok(Arc::new(move |context| {
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            Vec::new(),
            Box::new(TwoTierCostFnPicker {
                parameters: parameters.resolve(context.selection_config()),
            }),
        )
    }))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, registered_policy};
    use dynamo_worker_selection::host::SelectionConfigHostExt;

    use super::*;

    const BLOCK_SIZE: u32 = 16;
    /// Ten blocks, so five overlapping blocks sit exactly on the 0.5 threshold.
    const TEN_BLOCKS: usize = 160;
    const A: u64 = 29;
    const B: u64 = 41;
    const C: u64 = 53;

    fn worker(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::from_worker_id(id)
    }

    /// Select among workers given as `(worker_id, device_overlap_blocks, active_requests)`.
    fn select(workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_with(Parameters::default(), workers)
    }

    /// Apply custom parameters to device-only fixtures by supplying zero host overlap.
    fn select_with(parameters: Parameters, workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_tiers(
            parameters,
            workers.map(|(id, device_blocks, active)| (id, device_blocks, 0, active)),
            SelectionConfig::default(),
        )
    }

    /// Select with `(worker_id, device_blocks, host_blocks, active_requests)` fixtures.
    fn select_tiers(
        parameters: Parameters,
        workers: [(u64, usize, usize, usize); 2],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        let workers = workers.map(|(id, device_blocks, host_blocks, active_requests)| {
            let worker = CaseWorker::new()
                .device_overlap_blocks(device_blocks)
                .host_overlap_blocks(host_blocks)
                .active_requests(active_requests);
            (id, worker)
        });
        select_workers(parameters, workers, config)
    }

    /// Select with booked prefill / decode fixtures.
    ///
    /// Each worker is `(id, device_blocks, active_requests, active_prefill_tokens,
    /// active_decode_blocks)`.
    fn select_costed<const N: usize>(
        parameters: Parameters,
        workers: [(u64, usize, usize, usize, usize); N],
    ) -> WorkerWithDpRank {
        let workers = workers.map(
            |(id, device_blocks, active_requests, prefill_tokens, decode_blocks)| {
                let worker = CaseWorker::new()
                    .device_overlap_blocks(device_blocks)
                    .active_requests(active_requests)
                    .active_prefill_tokens(prefill_tokens)
                    .active_decode_blocks(decode_blocks);
                (id, worker)
            },
        );
        select_workers(parameters, workers, SelectionConfig::default())
    }

    fn select_workers<const N: usize>(
        parameters: Parameters,
        workers: [(u64, CaseWorker); N],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        select_case(
            SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE),
            parameters,
            workers,
            config,
        )
    }

    fn select_case<const N: usize>(
        mut case: SelectionCase,
        parameters: Parameters,
        workers: [(u64, CaseWorker); N],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        for (id, worker) in workers {
            case.set_worker(id, worker.total_kv_blocks(1024));
        }
        let parameters = parameters.resolve(&config);
        let policy = WorkerSelectionPolicy::new(
            "test",
            Vec::new(),
            Box::new(TwoTierCostFnPicker { parameters }),
        );
        case.select(&policy).unwrap()
    }

    fn with_gate(gate: u64) -> Parameters {
        Parameters {
            prefill_gate_tokens: Some(gate),
            ..Parameters::default()
        }
    }

    fn with_gate_and_kv(gate: u64, kv_weight: f64) -> Parameters {
        Parameters {
            prefill_gate_tokens: Some(gate),
            kv_weight,
            ..Parameters::default()
        }
    }

    #[test]
    fn cache_tier_outranks_a_less_loaded_worker() {
        // Six GPU blocks outrank six CPU blocks and clear the 0.5 threshold despite more load.
        assert_eq!(
            select_tiers(
                Parameters::default(),
                [(A, 0, 6, 0), (B, 6, 0, 4)],
                SelectionConfig::default(),
            ),
            worker(B)
        );
    }

    #[test]
    fn cache_tier_threshold_is_strict() {
        // Five of ten blocks is exactly 0.5, so the comparison fails and load decides.
        assert_eq!(select([(A, 0, 0), (B, 5, 4)]), worker(A));
    }

    #[test]
    fn parameters_override_the_upstream_defaults() {
        // Three of ten blocks is 0.3: below the 0.5 default, above a tuned 0.2 threshold.
        let workers = [(A, 0, 0), (B, 3, 4)];
        assert_eq!(select(workers), worker(A));

        let tuned = Parameters {
            cache_threshold: 0.2,
            ..Parameters::default()
        };
        assert_eq!(select_with(tuned, workers), worker(B));
    }

    /// CPU-only and mixed residency both provide six effective blocks at the default weight.
    #[test]
    fn host_overlap_can_win_the_cache_tier() {
        for (device_blocks, host_blocks) in [(0, 8), (3, 4)] {
            assert_eq!(
                select_tiers(
                    Parameters::default(),
                    [(A, 0, 0, 0), (B, device_blocks, host_blocks, 4)],
                    SelectionConfig::default(),
                ),
                worker(B)
            );
        }
    }

    /// The weight is the router's `host_cache_hit_weight`; zero disables CPU cache affinity.
    #[test]
    fn host_cache_weight_follows_router_config() {
        for (router_weight, expected) in [(0.75, B), (0.25, A), (0.0, A)] {
            let config = SelectionConfig::default().with_host_cache_hit_weight(router_weight);
            assert_eq!(
                select_tiers(Parameters::default(), [(A, 0, 0, 0), (B, 0, 8, 4)], config),
                worker(expected)
            );
        }
    }

    #[test]
    fn rejects_out_of_range_parameters() {
        let cache = |v| {
            Parameters {
                cache_threshold: v,
                ..Default::default()
            }
            .validate()
        };
        let ratio = |v| {
            Parameters {
                balance_rel_threshold: v,
                ..Default::default()
            }
            .validate()
        };
        let kv = |v| {
            Parameters {
                kv_weight: v,
                ..Default::default()
            }
            .validate()
        };

        assert!(cache(-0.1).is_err() && cache(1.1).is_err() && cache(f64::NAN).is_err());
        assert!(ratio(0.9).is_err() && ratio(f64::NAN).is_err());
        assert!(kv(-0.1).is_err() && kv(f64::NAN).is_err() && kv(f64::INFINITY).is_err());
        assert!(Parameters::default().validate().is_ok());
        assert!(with_gate(65_536).validate().is_ok());
        assert!(with_gate_and_kv(65_536, 0.25).validate().is_ok());
    }

    #[test]
    fn load_tier_needs_both_gates() {
        // Spread 40 > 32 and 40 > 1.1 * 0: the load tier fires and ignores B's full overlap.
        assert_eq!(select([(A, 0, 0), (B, 10, 40)]), worker(A));
        // Spread 64 > 32, but 704 is not > 1.1 * 640, so the cache tier still decides. This pair
        // straddles the ratio boundary: 705 would clear it and take the load tier.
        assert_eq!(select([(A, 0, 640), (B, 10, 704)]), worker(B));
        assert_eq!(select([(A, 0, 640), (B, 10, 705)]), worker(A));
    }

    #[test]
    fn default_off_matches_stock_two_tier_with_prefill_backlog() {
        // B holds the cache match and a large booked-prefill backlog. With both settings off,
        // the cache tier still wins, matching stock two-tier.
        let workers = [(A, 0, 0, 0, 0), (B, 6, 4, 200_000, 0)];
        assert_eq!(select_costed(Parameters::default(), workers), worker(B));
        assert_eq!(
            select_costed(
                Parameters {
                    kv_weight: 0.0,
                    prefill_gate_tokens: None,
                    ..Parameters::default()
                },
                workers
            ),
            worker(B)
        );
    }

    #[test]
    fn cost_settings_parse_and_select_their_inputs() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();
        let inputs = |parameters| {
            registered_policy(&registry, POLICY_TYPE, parameters, WorkerType::Aggregated)
                .map(|policy| policy.required_worker_inputs())
                .ok()
        };
        let stock = WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS;
        let costed = WorkerInputs::CACHE | WorkerInputs::LOAD;

        assert_eq!(inputs(""), Some(stock));
        assert_eq!(inputs("kv_weight: 0.0"), Some(stock));
        assert_eq!(inputs("prefill_gate_tokens: 65536"), Some(costed));
        assert_eq!(inputs("kv_weight: 0.25"), Some(costed));
        assert_eq!(
            inputs("prefill_gate_tokens: 65536\nkv_weight: 0.25"),
            Some(costed)
        );
        assert_eq!(inputs("prefill_gate_tokens: queued"), None);
        assert_eq!(inputs("kv_weight: -1"), None);
    }

    #[test]
    fn prefill_gate_keeps_a_cache_match_within_the_budget() {
        // B's cache match costs 10_000 (booked) + 64 uncached = 10_064.
        // A's cold cost is 0 + 160 = 160. Gate 20_000 keeps B.
        let workers = [(A, 0, 0, 0, 0), (B, 6, 4, 10_000, 0)];
        assert_eq!(select_costed(with_gate(20_000), workers), worker(B));
    }

    #[test]
    fn prefill_gate_rejects_an_overloaded_cache_match() {
        // Same workers: B costs 10_064, A costs 160. Gate 1_000 trips and fallback picks A.
        let workers = [(A, 0, 0, 0, 0), (B, 6, 4, 10_000, 0)];
        assert_eq!(select_costed(Parameters::default(), workers), worker(B));
        assert_eq!(select_costed(with_gate(1_000), workers), worker(A));
    }

    #[test]
    fn prefill_gate_compares_against_the_lowest_eligible_cost() {
        // C holds the cache match at high cost. A is cheaper than B; the gate compares C
        // against A (the lowest), not against B.
        // C: 50_000 booked + 64 uncached = 50_064
        // A: 0 + 160 = 160
        // B: 5_000 + 160 = 5_160
        let workers = [(A, 0, 1, 0, 0), (B, 0, 2, 5_000, 0), (C, 6, 3, 50_000, 0)];
        assert_eq!(select_costed(with_gate(1_000), workers), worker(A));
        // A wide gate keeps C's cache match.
        assert_eq!(select_costed(with_gate(100_000), workers), worker(C));
    }

    #[test]
    fn kv_weight_scales_the_decode_footprint_term() {
        // Without a KV term, B's cache match stays within a 1_000-token gate:
        // B cost = 500 booked + 64 uncached = 564; A cost = 160.
        // With kv_weight 1.0 and 100 decode blocks * 16 tokens, B gains 1_600 and trips the gate.
        let workers = [(A, 0, 0, 0, 0), (B, 6, 1, 500, 100)];
        assert_eq!(select_costed(with_gate(1_000), workers), worker(B));
        assert_eq!(
            select_costed(with_gate_and_kv(1_000, 1.0), workers),
            worker(A)
        );
        // A fractional weight keeps B: 0.25 * 100 * 16 = 400, total 964 <= 160 + 1_000.
        assert_eq!(
            select_costed(with_gate_and_kv(1_000, 0.25), workers),
            worker(B)
        );
    }

    #[test]
    fn kv_weight_alone_breaks_fallback_ties_by_decode_footprint() {
        // Neither worker clears the cache threshold. With only kv_weight set, fallback ranks
        // by cost: A has the larger decode footprint, so B wins despite equal request counts.
        let workers = [(A, 0, 2, 0, 200), (B, 0, 2, 0, 10)];
        assert_eq!(
            select_costed(
                Parameters {
                    kv_weight: 0.25,
                    ..Parameters::default()
                },
                workers
            ),
            worker(B)
        );
        // Default-off still resolves on row order among equal active-request counts; pin the
        // stock path by giving A fewer requests so A wins without cost ranking.
        assert_eq!(
            select_costed(Parameters::default(), [(A, 0, 1, 0, 200), (B, 0, 2, 0, 10)]),
            worker(A)
        );
    }

    #[test]
    fn cost_ranking_breaks_cache_tier_ties() {
        // B and C share the maximum overlap. Stock two-tier picks the fewer requests (B).
        // With the gate on, cost ranking prefers C's lighter booked prefill.
        let workers = [(A, 0, 0, 0, 0), (B, 6, 4, 40_000, 0), (C, 6, 5, 100, 0)];
        assert_eq!(select_costed(Parameters::default(), workers), worker(B));
        assert_eq!(select_costed(with_gate(65_536), workers), worker(C));
    }

    #[test]
    fn cost_fallback_ranks_by_token_cost_then_active_requests() {
        // No worker clears the cache threshold. With the gate on, A is cheaper on tokens even
        // with more active requests; without it, fewest requests (B) wins.
        let workers = [(A, 0, 5, 100, 0), (B, 0, 1, 50_000, 0)];
        assert_eq!(select_costed(Parameters::default(), workers), worker(B));
        assert_eq!(select_costed(with_gate(65_536), workers), worker(A));
    }

    #[test]
    fn untracked_prefill_keeps_stock_ranking_when_cost_settings_are_on() {
        // Mirror of the overloaded-cache case: with tracking off, the gate must not move the
        // request off B's cache match.
        let booked = |device_blocks, active_requests, prefill_tokens| {
            CaseWorker::new()
                .device_overlap_blocks(device_blocks)
                .active_requests(active_requests)
                .active_prefill_tokens(prefill_tokens)
        };
        let case = SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE).track_prefill_tokens(false);
        let workers = [(A, booked(0, 0, 0)), (B, booked(6, 4, 10_000))];
        assert_eq!(
            select_case(case, with_gate(1_000), workers, SelectionConfig::default()),
            worker(B)
        );
    }

    #[test]
    fn cost_path_counts_only_uncached_prompt_tokens() {
        // Four of ten blocks is below the cache threshold, so fallback decides.
        // A: 1_000 booked + 160 uncached = 1_160
        // B: 1_000 booked + 96 uncached = 1_096  → B wins on cost.
        let workers = [(A, 0, 1, 1_000, 0), (B, 4, 2, 1_000, 0)];
        assert_eq!(select_costed(with_gate(65_536), workers), worker(B));
    }

    #[test]
    fn load_tier_still_gates_and_picks_on_active_requests_with_cost_settings() {
        for parameters in [
            Parameters::default(),
            with_gate(65_536),
            with_gate_and_kv(65_536, 0.25),
        ] {
            // Spread 10 keeps the load tier shut; B's full overlap decides even with a backlog.
            let workers = [(A, 0, 0, 0, 0), (B, 10, 10, 50_000, 0)];
            assert_eq!(select_costed(parameters, workers), worker(B));
            // Spread 40 opens the load tier; it picks fewest requests over A's overlap and B's
            // booked prefill.
            let workers = [(A, 10, 40, 0, 0), (B, 0, 0, 50_000, 0)];
            assert_eq!(select_costed(parameters, workers), worker(B));
        }
    }

    #[test]
    fn weighted_host_overlap_still_wins_with_cost_settings() {
        // Preserve main's weighted CPU/GPU overlap under the opt-in path: eight host blocks at
        // the default 0.75 weight clear the cache threshold and beat a cold peer.
        assert_eq!(
            select_tiers(
                with_gate(65_536),
                [(A, 0, 0, 0), (B, 0, 8, 4)],
                SelectionConfig::default(),
            ),
            worker(B)
        );
        assert_eq!(
            select_tiers(
                with_gate_and_kv(65_536, 0.25),
                [(A, 0, 0, 0), (B, 3, 4, 4)],
                SelectionConfig::default(),
            ),
            worker(B)
        );
    }
}
