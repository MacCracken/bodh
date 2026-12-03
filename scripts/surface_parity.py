#!/usr/bin/env python3
"""Check the port's public surface against Rust 1.1.0's, module by module (port plan §7: every milestone's gate).

    python3 -I -B scripts/surface_parity.py [--write | --check]

From pramana's scripts/surface_parity.py (the logic unchanged). For each ported module of `rust-old/src/` (PORTED),
this lists every public item:
- each `pub fn`, `pub const`, `pub struct`, `pub enum`, `pub trait` and `pub type` outside the tests;
- each `pub fn` in an inherent `impl T` block, and each method of a `pub trait` and of an `impl Trait for T`;
- each derive on a public type (`Debug`, `Clone`, `PartialEq`, `Serialize`, `Deserialize`, and `thiserror::Error` as
  `Error`).

SURFACE maps each one, by key, to the Cyrius symbols that port it (`fn f`, `const C`, `struct S`, `enum E`, `trait T`,
`method S.m`; ADR 0002 row 15's names), or to a note naming the decision that ports it without a symbol. It checks
that every listed Rust item has an entry, that every entry is for an item 1.1.0 has, and that `src/` defines every
symbol named. It prints the table. `--write` records it in docs/development/surface-parity.md, the map that outlives
`rust-old/`; `--check` (the gate) exits 1 on any failure or when that file is stale. Stdlib only.
"""

import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST = ROOT / "rust-old" / "src"
SRC = ROOT / "src"
OUT = ROOT / "docs" / "development" / "surface-parity.md"

# The modules ported so far, in the plan's order. A milestone adds its modules here with their SURFACE entries.
# math.rs has no public item (its shims are crate-private); it is listed so the table shows it.
PORTED = ["error", "math", "psychophysics", "learning", "decision", "irt", "bridge", "cognition", "memory", "attention",
          "bayesian", "perception", "psychometrics", "emotion", "stress", "motivation", "social",
          "development"]
# Modules in progress, part by part: an item without a SURFACE entry is listed as pending, not failed, until the
# module moves to PORTED at its milestone's gate.
PARTIAL = {}

SURFACE = {
    # error.rs (M1 part 1; plan D6, D11; ADR 0002 row 1)
    "error::BodhError": ["enum BdhError", "fn bdh_err_name", "fn bdh_err_message"],
    "error::BodhError#Debug": "plan D11: not carried; bdh_err_name gives the variant's name",
    "error::BodhError#Clone": "a code is a word: copying it clones it",
    "error::BodhError#Error": "thiserror's Display: bdh_err_message gives its text up to the field (ADR 0002 row 1)",
    "error::Result": "the value-form Result, its Err a BDH_ERR_* code (ADR 0002 row 1)",
    "error::BodhError#Serialize": ["fn bdh_err_to_json"],
    "error::BodhError#Deserialize": ["fn bdh_err_from_json"],
    # psychophysics.rs (M2 part 1; the enum and its table generated into src/psychophysics_data.cyr)
    "psychophysics::weber_fechner": ["fn bdh_weber_fechner"],
    "psychophysics::weber_fraction": ["fn bdh_weber_fraction"],
    "psychophysics::stevens_power_law": ["fn bdh_stevens_power_law"],
    "psychophysics::StevensExponent": ["enum BdhStevensExponent", "fn bdh_stevens_exponent_name"],
    "psychophysics::StevensExponent.value": ["fn bdh_stevens_exponent_value"],
    "psychophysics::StevensExponent#Debug": "plan D11: not carried; bdh_stevens_exponent_name gives the variant's name",
    "psychophysics::StevensExponent#Clone": "a member is a word: copying it clones it",
    "psychophysics::StevensExponent#PartialEq": "members compare as integers (`==`)",
    "psychophysics::StevensExponent#Serialize": ["fn bdh_stevens_exponent_to_json"],
    "psychophysics::StevensExponent#Deserialize": ["fn bdh_stevens_exponent_from_json"],
    "psychophysics::fitts_law": ["fn bdh_fitts_law"],
    "psychophysics::fitts_law_shannon": ["fn bdh_fitts_law_shannon"],
    "psychophysics::fitts_law_full": ["fn bdh_fitts_law_full"],
    "psychophysics::fitts_law_shannon_full": ["fn bdh_fitts_law_shannon_full"],
    "psychophysics::hicks_law": ["fn bdh_hicks_law"],
    "psychophysics::hicks_law_full": ["fn bdh_hicks_law_full"],
    # learning.rs (M2 part 2; the enum and its table generated into src/learning_data.cyr)
    "learning::ebbinghaus_forgetting": ["fn bdh_ebbinghaus_forgetting"],
    "learning::ebbinghaus_forgetting_full": ["fn bdh_ebbinghaus_forgetting_full"],
    "learning::spaced_repetition_interval": ["fn bdh_spaced_repetition_interval"],
    "learning::power_law_of_practice": ["fn bdh_power_law_of_practice"],
    "learning::ReinforcementSchedule": ["enum BdhReinforcementSchedule", "fn bdh_reinforcement_schedule_name"],
    "learning::ReinforcementSchedule.extinction_resistance": ["fn bdh_reinforcement_schedule_extinction_resistance"],
    "learning::ReinforcementSchedule#Debug": "plan D11: not carried; bdh_reinforcement_schedule_name gives the name",
    "learning::ReinforcementSchedule#Clone": "a member is a word: copying it clones it",
    "learning::ReinforcementSchedule#PartialEq": "members compare as integers (`==`; `Eq` likewise)",
    "learning::ReinforcementSchedule#Serialize": ["fn bdh_reinforcement_schedule_to_json"],
    "learning::ReinforcementSchedule#Deserialize": ["fn bdh_reinforcement_schedule_from_json"],
    "learning::rescorla_wagner": ["fn bdh_rescorla_wagner"],
    # decision.rs (M2 part 3; its five pub consts are src/constants.cyr's BDH_DECISION_*, generated at M0)
    "decision::TK92_ALPHA": ["const BDH_DECISION_TK92_ALPHA"],
    "decision::TK92_LAMBDA": ["const BDH_DECISION_TK92_LAMBDA"],
    "decision::TK92_GAMMA_GAINS": ["const BDH_DECISION_TK92_GAMMA_GAINS"],
    "decision::TK92_GAMMA_LOSSES": ["const BDH_DECISION_TK92_GAMMA_LOSSES"],
    "decision::PROBABILITY_WEIGHTING_MIN_GAMMA": ["const BDH_DECISION_PROBABILITY_WEIGHTING_MIN_GAMMA"],
    "decision::prospect_theory_value": ["fn bdh_prospect_theory_value"],
    "decision::expected_utility": ["fn bdh_expected_utility"],
    "decision::anchoring_bias": ["fn bdh_anchoring_bias"],
    "decision::satisfice": ["fn bdh_satisfice"],
    "decision::regret": ["fn bdh_regret"],
    "decision::probability_weighting": ["fn bdh_probability_weighting"],
    # irt.rs (M2 part 4; ItemParameters is the port's first struct, ADR 0002 rows 2 and 15)
    "irt::rasch_probability": ["fn bdh_rasch_probability"],
    "irt::two_pl_probability": ["fn bdh_two_pl_probability"],
    "irt::three_pl_probability": ["fn bdh_three_pl_probability"],
    "irt::item_information_2pl": ["fn bdh_item_information_2pl"],
    "irt::item_information_3pl": ["fn bdh_item_information_3pl"],
    "irt::test_information_2pl": ["fn bdh_test_information_2pl"],
    "irt::ability_standard_error": ["fn bdh_ability_standard_error"],
    "irt::ItemParameters": ["struct BdhItemParameters"],
    "irt::ItemParameters.probability": ["method BdhItemParameters.probability"],
    "irt::ItemParameters.information": ["method BdhItemParameters.information"],
    "irt::ItemParameters#Debug": "plan D11: not carried",
    "irt::ItemParameters#Clone": "a struct copy (24 bytes, memcpy or field by field) clones it",
    "irt::ItemParameters#PartialEq": "the tests compare fields (plan §4.2); `memeq` on the 24 bytes where no field is NaN",
    "irt::ItemParameters#Serialize": ["method BdhItemParameters.to_json"],
    "irt::ItemParameters#Deserialize": ["fn BdhItemParameters_from_json"],
    # bridge.rs (M2 part 5; EffectSize generated into src/bridge_data.cyr)
    "bridge::t_statistic_to_d_prime": ["fn bdh_t_statistic_to_d_prime"],
    "bridge::t_statistic_to_cohens_d": ["fn bdh_t_statistic_to_cohens_d"],
    "bridge::variance_explained_to_reliability": ["fn bdh_variance_explained_to_reliability"],
    "bridge::correlation_to_determination": "plan D3, ADR 0002 row 12: not carried (it returned r² twice); "
                                            "bdh_correlation_effect_size gives r² and the category",
    "bridge::EffectSize": ["enum BdhEffectSize", "fn bdh_effect_size_name"],
    "bridge::EffectSize#Debug": "plan D11: not carried; bdh_effect_size_name gives the name",
    "bridge::EffectSize#Clone": "a member is a word: copying it clones it",
    "bridge::EffectSize#PartialEq": "members compare as integers (`==`; Eq, and PartialOrd / Ord in declaration order)",
    "bridge::EffectSize#Serialize": ["fn bdh_effect_size_to_json"],
    "bridge::EffectSize#Deserialize": ["fn bdh_effect_size_from_json"],
    "bridge::correlation_effect_size": ["fn bdh_correlation_effect_size"],
    "bridge::loglog_regression_to_learning_rate": ["fn bdh_loglog_regression_to_learning_rate"],
    "bridge::smoothing_alpha_to_stability": ["fn bdh_smoothing_alpha_to_stability"],
    "bridge::posterior_to_odds": ["fn bdh_posterior_to_odds"],
    "bridge::logistic_coeff_to_odds_ratio": ["fn bdh_logistic_coeff_to_odds_ratio"],
    "bridge::variance_to_arousal": ["fn bdh_variance_to_arousal"],
    "bridge::z_score_to_valence": ["fn bdh_z_score_to_valence"],
    "bridge::f_statistic_to_eta_squared": ["fn bdh_f_statistic_to_eta_squared"],
    # cognition.rs (M3 part 1; the Defaults' values generated into src/cognition_data.cyr, `Bdh<Type>_default(out)`)
    "cognition::WorkingMemory": ["struct BdhWorkingMemory", "fn BdhWorkingMemory_default"],
    "cognition::WorkingMemory.total_capacity": ["method BdhWorkingMemory.total_capacity"],
    "cognition::WorkingMemory.available_capacity": ["method BdhWorkingMemory.available_capacity"],
    "cognition::WorkingMemory#Debug": "plan D11: not carried",
    "cognition::WorkingMemory#Clone": "a struct copy (20 bytes) clones it",
    "cognition::WorkingMemory#PartialEq": "the tests compare fields; `memeq` on the 20 bytes where the load is no NaN",
    "cognition::WorkingMemory#Serialize": ["method BdhWorkingMemory.to_json"],
    "cognition::WorkingMemory#Deserialize": ["fn BdhWorkingMemory_from_json"],
    "cognition::DualProcess": ["struct BdhDualProcess", "fn BdhDualProcess_default"],
    "cognition::DualProcess.speed_ratio": ["method BdhDualProcess.speed_ratio"],
    "cognition::DualProcess#Debug": "plan D11: not carried",
    "cognition::DualProcess#Clone": "a struct copy (16 bytes) clones it",
    "cognition::DualProcess#PartialEq": "the tests compare fields; `memeq` on the 16 bytes where no field is NaN",
    "cognition::DualProcess#Serialize": ["method BdhDualProcess.to_json"],
    "cognition::DualProcess#Deserialize": ["fn BdhDualProcess_from_json"],
    "cognition::cognitive_load": ["fn bdh_cognitive_load"],
    "cognition::attention_bottleneck": ["fn bdh_attention_bottleneck"],
    "cognition::nback_accuracy": ["fn bdh_nback_accuracy"],
    "cognition::complex_span_capacity": ["fn bdh_complex_span_capacity"],
    "cognition::updating_cost": ["fn bdh_updating_cost"],
    # memory.rs (M3 part 2; ProcessingLevel generated into src/memory_data.cyr; ADR 0002 rows 7 and 15)
    "memory::ChunkHistory": ["struct BdhChunkHistory"],
    "memory::ChunkHistory#Debug": "plan D11: not carried",
    "memory::ChunkHistory#Clone": "a borrowed view (ADR 0002 row 7): copy the ages and point a new view at them",
    "memory::ChunkHistory#PartialEq": "the tests compare n and the ages (`memeq` on n · 8 bytes)",
    "memory::ChunkHistory#Serialize": ["method BdhChunkHistory.to_json"],
    "memory::ChunkHistory#Deserialize": ["fn BdhChunkHistory_from_json"],
    "memory::base_level_activation": ["fn bdh_base_level_activation"],
    "memory::spreading_activation": ["fn bdh_spreading_activation"],
    "memory::retrieval_probability": ["fn bdh_retrieval_probability"],
    "memory::retrieval_latency": ["fn bdh_retrieval_latency"],
    "memory::partial_matching": ["fn bdh_partial_matching"],
    "memory::ProcessingLevel": ["enum BdhProcessingLevel", "fn bdh_processing_level_name"],
    "memory::ProcessingLevel.encoding_strength": ["fn bdh_processing_level_encoding_strength"],
    "memory::ProcessingLevel#Debug": "plan D11: not carried; bdh_processing_level_name gives the name",
    "memory::ProcessingLevel#Clone": "a member is a word: copying it clones it",
    "memory::ProcessingLevel#PartialEq": "members compare as integers (`==`; Eq, and PartialOrd / Ord in declaration order)",
    "memory::ProcessingLevel#Serialize": ["fn bdh_processing_level_to_json"],
    "memory::ProcessingLevel#Deserialize": ["fn bdh_processing_level_from_json"],
    "memory::encoding_strength": ["fn bdh_encoding_strength"],
    "memory::generation_effect": ["fn bdh_generation_effect"],
    "memory::testing_effect": ["fn bdh_testing_effect"],
    "memory::encoding_specificity": ["fn bdh_encoding_specificity"],
    # attention.rs (M3 part 3; CueValidity and SearchType generated into src/attention_data.cyr; ADR 0002 rows 8, 17,
    # 21)
    "attention::CueValidity": ["enum BdhCueValidity", "fn bdh_cue_validity_name"],
    "attention::CueValidity#Debug": "plan D11: not carried; bdh_cue_validity_name gives the name",
    "attention::CueValidity#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "attention::CueValidity#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "attention::CueValidity#Serialize": ["fn bdh_cue_validity_to_json"],
    "attention::CueValidity#Deserialize": ["fn bdh_cue_validity_from_json"],
    "attention::posner_cueing_rt": ["fn bdh_posner_cueing_rt"],
    "attention::orienting_effect": ["fn bdh_orienting_effect"],
    "attention::inhibition_of_return": ["fn bdh_inhibition_of_return"],
    "attention::SearchType": ["enum BdhSearchType", "fn bdh_search_type_name"],
    "attention::SearchType#Debug": "plan D11: not carried; bdh_search_type_name gives the name",
    "attention::SearchType#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "attention::SearchType#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "attention::SearchType#Serialize": ["fn bdh_search_type_to_json"],
    "attention::SearchType#Deserialize": ["fn bdh_search_type_from_json"],
    "attention::visual_search_rt": ["fn bdh_visual_search_rt"],
    "attention::search_slope": ["fn bdh_search_slope"],
    "attention::attentional_blink": ["fn bdh_attentional_blink"],
    "attention::capacity_throughput": ["fn bdh_capacity_throughput"],
    # bayesian.rs (M4 part 1; the evidence list a (ptr, n) view, ADR 0002 row 18)
    "bayesian::bayes_posterior": ["fn bdh_bayes_posterior"],
    "bayesian::likelihood_ratio": ["fn bdh_likelihood_ratio"],
    "bayesian::posterior_odds": ["fn bdh_posterior_odds"],
    "bayesian::odds_to_probability": ["fn bdh_odds_to_probability"],
    "bayesian::probability_to_odds": ["fn bdh_probability_to_odds"],
    "bayesian::base_rate_neglect": ["fn bdh_base_rate_neglect"],
    "bayesian::conservative_updating": ["fn bdh_conservative_updating"],
    "bayesian::sequential_update": ["fn bdh_sequential_update"],
    # perception.rs (M4 part 2; GestaltPrinciple generated into src/perception_data.cyr; ADR 0002 rows 2 and 17)
    "perception::SignalDetection": ["struct BdhSignalDetection"],
    "perception::SignalDetection.new": ["fn BdhSignalDetection_new"],
    "perception::SignalDetection#Debug": "plan D11: not carried",
    "perception::SignalDetection#Clone": "a struct copy (16 bytes) clones it",
    "perception::SignalDetection#PartialEq": "the tests compare fields; `memeq` on the 16 bytes where no rate is NaN",
    "perception::SignalDetection#Serialize": ["method BdhSignalDetection.to_json"],
    "perception::SignalDetection#Deserialize": ["fn BdhSignalDetection_from_json"],
    "perception::d_prime": ["fn bdh_d_prime"],
    "perception::criterion_c": ["fn bdh_criterion_c"],
    "perception::GestaltPrinciple": ["enum BdhGestaltPrinciple", "fn bdh_gestalt_principle_name"],
    "perception::GestaltPrinciple.relative_strength": ["fn bdh_gestalt_principle_relative_strength"],
    "perception::GestaltPrinciple#Debug": "plan D11: not carried; bdh_gestalt_principle_name gives the name",
    "perception::GestaltPrinciple#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "perception::GestaltPrinciple#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "perception::GestaltPrinciple#Serialize": ["fn bdh_gestalt_principle_to_json"],
    "perception::GestaltPrinciple#Deserialize": ["fn bdh_gestalt_principle_from_json"],
    # psychometrics.rs (M4 part 3; the f32 item matrix flat and row-major, ADR 0002 row 6; the slices (ptr, n), row 18;
    # BigFiveDimension generated into src/psychometrics_data.cyr)
    "psychometrics::ItemResponse": ["struct BdhItemResponse"],
    "psychometrics::ItemResponse#Debug": "plan D11: not carried",
    "psychometrics::ItemResponse#Clone": "a struct copy (8 bytes) clones it",
    "psychometrics::ItemResponse#PartialEq": "fields compared; `memeq` on the 8 bytes where none is NaN or ±0",
    "psychometrics::ItemResponse#Serialize": ["method BdhItemResponse.to_json"],
    "psychometrics::ItemResponse#Deserialize": ["fn BdhItemResponse_from_json"],
    "psychometrics::BigFiveDimension": ["enum BdhBigFiveDimension", "fn bdh_big_five_dimension_name"],
    "psychometrics::BigFiveDimension#Debug": "plan D11: not carried; bdh_big_five_dimension_name gives the name",
    "psychometrics::BigFiveDimension#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "psychometrics::BigFiveDimension#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "psychometrics::BigFiveDimension#Serialize": ["fn bdh_big_five_dimension_to_json"],
    "psychometrics::BigFiveDimension#Deserialize": ["fn bdh_big_five_dimension_from_json"],
    "psychometrics::cronbachs_alpha": ["fn bdh_cronbachs_alpha"],
    "psychometrics::split_half_reliability": ["fn bdh_split_half_reliability"],
    "psychometrics::likert_midpoint": ["fn bdh_likert_midpoint"],
    "psychometrics::BigFiveProfile": ["struct BdhBigFiveProfile"],
    "psychometrics::BigFiveProfile#Debug": "plan D11: not carried",
    "psychometrics::BigFiveProfile#Clone": "a struct copy (40 bytes) clones it (Copy likewise)",
    "psychometrics::BigFiveProfile#PartialEq": "fields compared; `memeq` on the 40 bytes where none is NaN or ±0",
    "psychometrics::BigFiveProfile#Serialize": ["method BdhBigFiveProfile.to_json"],
    "psychometrics::BigFiveProfile#Deserialize": ["fn BdhBigFiveProfile_from_json"],
    "psychometrics::score_dimension": ["fn bdh_score_dimension"],
    "psychometrics::raw_to_t_score": ["fn bdh_raw_to_t_score"],
    "psychometrics::profile_distance": ["fn bdh_profile_distance"],
    "psychometrics::profile_similarity": ["fn bdh_profile_similarity"],
    # emotion.rs (M5 part 1; BasicEmotion, RegulationStrategy and their tables generated into src/emotion_data.cyr; the
    # Affect results through `out`, ADR 0002 row 2; an Affect passed by pointer, row 20)
    "emotion::Affect": ["struct BdhAffect"],
    "emotion::Affect.new": ["fn BdhAffect_new"],
    "emotion::Affect.distance": ["method BdhAffect.distance"],
    "emotion::Affect.intensity": ["method BdhAffect.intensity"],
    "emotion::Affect.angle": ["method BdhAffect.angle"],
    "emotion::Affect.blend": ["method BdhAffect.blend"],
    "emotion::Affect#Debug": "plan D11: not carried",
    "emotion::Affect#Clone": "a struct copy (16 bytes) clones it (Copy likewise)",
    "emotion::Affect#PartialEq": "the tests compare fields; `memeq` on the 16 bytes where no field is NaN or ±0",
    "emotion::Affect#Serialize": ["method BdhAffect.to_json"],
    "emotion::Affect#Deserialize": ["fn BdhAffect_from_json"],
    "emotion::BasicEmotion": ["enum BdhBasicEmotion", "fn bdh_basic_emotion_name"],
    "emotion::BasicEmotion.canonical_affect": ["fn bdh_basic_emotion_canonical_affect"],
    "emotion::BasicEmotion#Debug": "plan D11: not carried; bdh_basic_emotion_name gives the name",
    "emotion::BasicEmotion#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "emotion::BasicEmotion#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "emotion::BasicEmotion#Serialize": ["fn bdh_basic_emotion_to_json"],
    "emotion::BasicEmotion#Deserialize": ["fn bdh_basic_emotion_from_json"],
    "emotion::classify_emotion": ["fn bdh_classify_emotion"],
    "emotion::AppraisalDimensions": ["struct BdhAppraisalDimensions"],
    "emotion::AppraisalDimensions#Debug": "plan D11: not carried",
    "emotion::AppraisalDimensions#Clone": "a struct copy (40 bytes) clones it (Copy likewise)",
    "emotion::AppraisalDimensions#PartialEq": "fields compared; `memeq` on the 40 bytes where none is NaN or ±0",
    "emotion::AppraisalDimensions#Serialize": ["method BdhAppraisalDimensions.to_json"],
    "emotion::AppraisalDimensions#Deserialize": ["fn BdhAppraisalDimensions_from_json"],
    "emotion::appraise": ["fn bdh_appraise"],
    "emotion::RegulationStrategy": ["enum BdhRegulationStrategy", "fn bdh_regulation_strategy_name"],
    "emotion::RegulationStrategy.effectiveness": ["fn bdh_regulation_strategy_effectiveness"],
    "emotion::RegulationStrategy#Debug": "plan D11: not carried; bdh_regulation_strategy_name gives the name",
    "emotion::RegulationStrategy#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "emotion::RegulationStrategy#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "emotion::RegulationStrategy#Serialize": ["fn bdh_regulation_strategy_to_json"],
    "emotion::RegulationStrategy#Deserialize": ["fn bdh_regulation_strategy_from_json"],
    "emotion::regulate": ["fn bdh_regulate"],
    "emotion::yerkes_dodson": ["fn bdh_yerkes_dodson"],
    "emotion::mood_congruent_bias": ["fn bdh_mood_congruent_bias"],
    # stress.rs (M5 part 2; PrimaryAppraisal, CopingStrategy, the threat levels and the effectiveness table generated
    # into src/stress_data.cyr; the SecondaryAppraisal by pointer, ADR 0002 row 20)
    "stress::PrimaryAppraisal": ["enum BdhPrimaryAppraisal", "fn bdh_primary_appraisal_name"],
    "stress::PrimaryAppraisal#Debug": "plan D11: not carried; bdh_primary_appraisal_name gives the name",
    "stress::PrimaryAppraisal#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "stress::PrimaryAppraisal#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "stress::PrimaryAppraisal#Serialize": ["fn bdh_primary_appraisal_to_json"],
    "stress::PrimaryAppraisal#Deserialize": ["fn bdh_primary_appraisal_from_json"],
    "stress::SecondaryAppraisal": ["struct BdhSecondaryAppraisal"],
    "stress::SecondaryAppraisal#Debug": "plan D11: not carried",
    "stress::SecondaryAppraisal#Clone": "a struct copy (24 bytes) clones it (Copy likewise)",
    "stress::SecondaryAppraisal#PartialEq": "fields compared; `memeq` on the 24 bytes where none is NaN or ±0",
    "stress::SecondaryAppraisal#Serialize": ["method BdhSecondaryAppraisal.to_json"],
    "stress::SecondaryAppraisal#Deserialize": ["fn BdhSecondaryAppraisal_from_json"],
    "stress::stress_intensity": ["fn bdh_stress_intensity"],
    "stress::CopingStrategy": ["enum BdhCopingStrategy", "fn bdh_coping_strategy_name"],
    "stress::CopingStrategy.average_effectiveness": ["fn bdh_coping_strategy_average_effectiveness"],
    "stress::CopingStrategy#Debug": "plan D11: not carried; bdh_coping_strategy_name gives the name",
    "stress::CopingStrategy#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "stress::CopingStrategy#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "stress::CopingStrategy#Serialize": ["fn bdh_coping_strategy_to_json"],
    "stress::CopingStrategy#Deserialize": ["fn bdh_coping_strategy_from_json"],
    "stress::coping_effectiveness": ["fn bdh_coping_effectiveness"],
    "stress::resource_depletion": ["fn bdh_resource_depletion"],
    "stress::stress_performance": ["fn bdh_stress_performance"],
    "stress::burnout_risk": ["fn bdh_burnout_risk"],
    # motivation.rs (M5 part 3; NeedType, MotivationType and FlowChannel generated into src/motivation_data.cyr;
    # BasicNeeds and TaskValue by pointer, a null one read as NaN fields, ADR 0002 row 20)
    "motivation::BasicNeeds": ["struct BdhBasicNeeds"],
    "motivation::BasicNeeds.satisfaction": ["method BdhBasicNeeds.satisfaction"],
    "motivation::BasicNeeds.most_deprived": ["method BdhBasicNeeds.most_deprived"],
    "motivation::BasicNeeds#Debug": "plan D11: not carried",
    "motivation::BasicNeeds#Clone": "a struct copy (24 bytes) clones it (Copy likewise)",
    "motivation::BasicNeeds#PartialEq": "fields compared; `memeq` on the 24 bytes where none is NaN or ±0",
    "motivation::BasicNeeds#Serialize": ["method BdhBasicNeeds.to_json"],
    "motivation::BasicNeeds#Deserialize": ["fn BdhBasicNeeds_from_json"],
    "motivation::NeedType": ["enum BdhNeedType", "fn bdh_need_type_name"],
    "motivation::NeedType#Debug": "plan D11: not carried; bdh_need_type_name gives the name",
    "motivation::NeedType#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "motivation::NeedType#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "motivation::NeedType#Serialize": ["fn bdh_need_type_to_json"],
    "motivation::NeedType#Deserialize": ["fn bdh_need_type_from_json"],
    "motivation::MotivationType": ["enum BdhMotivationType", "fn bdh_motivation_type_name"],
    "motivation::MotivationType#Debug": "plan D11: not carried; bdh_motivation_type_name gives the name",
    "motivation::MotivationType#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "motivation::MotivationType#PartialEq": "members compare as integers (`==`; Eq, and Ord in declaration order)",
    "motivation::MotivationType#Serialize": ["fn bdh_motivation_type_to_json"],
    "motivation::MotivationType#Deserialize": ["fn bdh_motivation_type_from_json"],
    "motivation::predict_motivation": ["fn bdh_predict_motivation"],
    "motivation::relative_autonomy_index": ["fn bdh_relative_autonomy_index"],
    "motivation::expectancy_value": ["fn bdh_expectancy_value"],
    "motivation::TaskValue": ["struct BdhTaskValue"],
    "motivation::TaskValue.net_value": ["method BdhTaskValue.net_value"],
    "motivation::TaskValue#Debug": "plan D11: not carried",
    "motivation::TaskValue#Clone": "a struct copy (32 bytes) clones it (Copy likewise)",
    "motivation::TaskValue#PartialEq": "fields compared; `memeq` on the 32 bytes where none is NaN or ±0",
    "motivation::TaskValue#Serialize": ["method BdhTaskValue.to_json"],
    "motivation::TaskValue#Deserialize": ["fn BdhTaskValue_from_json"],
    "motivation::flow_state": ["fn bdh_flow_state"],
    "motivation::FlowChannel": ["enum BdhFlowChannel", "fn bdh_flow_channel_name"],
    "motivation::FlowChannel#Debug": "plan D11: not carried; bdh_flow_channel_name gives the name",
    "motivation::FlowChannel#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "motivation::FlowChannel#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "motivation::FlowChannel#Serialize": ["fn bdh_flow_channel_to_json"],
    "motivation::FlowChannel#Deserialize": ["fn bdh_flow_channel_from_json"],
    "motivation::classify_flow_channel": ["fn bdh_classify_flow_channel"],
    "motivation::goal_gradient": ["fn bdh_goal_gradient"],
    # social.rs (M5 part 4; AttributionType, ComparisonDirection and the comparison weights generated into
    # src/social_data.cyr; the attribution error through `out`, ADR 0002 row 2; usize counts, row 8)
    "social::asch_conformity": ["fn bdh_asch_conformity"],
    "social::social_impact": ["fn bdh_social_impact"],
    "social::social_impact_diffusion": ["fn bdh_social_impact_diffusion"],
    "social::CovariationInfo": ["struct BdhCovariationInfo"],
    "social::CovariationInfo#Debug": "plan D11: not carried",
    "social::CovariationInfo#Clone": "a struct copy (24 bytes) clones it (Copy likewise)",
    "social::CovariationInfo#PartialEq": "fields compared; `memeq` on the 24 bytes where none is NaN or ±0",
    "social::CovariationInfo#Serialize": ["method BdhCovariationInfo.to_json"],
    "social::CovariationInfo#Deserialize": ["fn BdhCovariationInfo_from_json"],
    "social::AttributionType": ["enum BdhAttributionType", "fn bdh_attribution_type_name"],
    "social::AttributionType#Debug": "plan D11: not carried; bdh_attribution_type_name gives the name",
    "social::AttributionType#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "social::AttributionType#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "social::AttributionType#Serialize": ["fn bdh_attribution_type_to_json"],
    "social::AttributionType#Deserialize": ["fn bdh_attribution_type_from_json"],
    "social::kelley_attribution": ["fn bdh_kelley_attribution"],
    "social::fundamental_attribution_error": ["fn bdh_fundamental_attribution_error"],
    "social::ComparisonDirection": ["enum BdhComparisonDirection", "fn bdh_comparison_direction_name"],
    "social::ComparisonDirection#Debug": "plan D11: not carried; bdh_comparison_direction_name gives the name",
    "social::ComparisonDirection#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "social::ComparisonDirection#PartialEq": "members compare as integers (`==`; Eq likewise)",
    "social::ComparisonDirection#Serialize": ["fn bdh_comparison_direction_to_json"],
    "social::ComparisonDirection#Deserialize": ["fn bdh_comparison_direction_from_json"],
    "social::social_comparison_shift": ["fn bdh_social_comparison_shift"],
    # development.rs (M5 part 5; both enums and their age-range tables generated into src/development_data.cyr; the
    # range through `out`, ADR 0002 row 3; None as −1, row 4)
    "development::PiagetStage": ["enum BdhPiagetStage", "fn bdh_piaget_stage_name"],
    "development::PiagetStage.typical_age_range": ["fn bdh_piaget_stage_typical_age_range"],
    "development::PiagetStage.from_age": ["fn bdh_piaget_stage_from_age"],
    "development::PiagetStage#Debug": "plan D11: not carried; bdh_piaget_stage_name gives the name",
    "development::PiagetStage#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "development::PiagetStage#PartialEq": "members compare as integers (`==`; Eq, and Ord in declaration order)",
    "development::PiagetStage#Serialize": ["fn bdh_piaget_stage_to_json"],
    "development::PiagetStage#Deserialize": ["fn bdh_piaget_stage_from_json"],
    "development::EriksonStage": ["enum BdhEriksonStage", "fn bdh_erikson_stage_name"],
    "development::EriksonStage.typical_age_range": ["fn bdh_erikson_stage_typical_age_range"],
    "development::EriksonStage.from_age": ["fn bdh_erikson_stage_from_age"],
    "development::EriksonStage#Debug": "plan D11: not carried; bdh_erikson_stage_name gives the name",
    "development::EriksonStage#Clone": "a member is a word: copying it clones it (Copy likewise)",
    "development::EriksonStage#PartialEq": "members compare as integers (`==`; Eq, and Ord in declaration order)",
    "development::EriksonStage#Serialize": ["fn bdh_erikson_stage_to_json"],
    "development::EriksonStage#Deserialize": ["fn bdh_erikson_stage_from_json"],
}

DERIVES = {"Debug", "Clone", "PartialEq", "Serialize", "Deserialize", "Error"}


def library_part(text):
    """The module's code before its `#[cfg(test)]` block."""
    at = text.find("#[cfg(test)]")
    return text if at < 0 else text[:at]


def block_end(text, at):
    """The index just past the `}` matching the first `{` at or after at."""
    i = text.index("{", at)
    depth = 0
    while True:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1


def rust_items(module):
    """The public items of rust-old/src/<module>.rs, as SURFACE keys."""
    text = library_part((RUST / f"{module}.rs").read_text(encoding="utf-8"))
    text = re.sub(r"//[^\n]*", "", text)
    items = []
    public_types = set()
    for m in re.finditer(r"((?:#\[[^\]]*\]\s*)*)pub (struct|enum|trait|type) (\w+)", text):
        attrs, kind, name = m.groups()
        items.append(f"{module}::{name}")
        public_types.add(name)
        for d in re.findall(r"#\[derive\(([^)]*)\)\]", attrs):
            for word in re.split(r"[,\s]+", d):
                word = word.split("::")[-1]
                if word in DERIVES:
                    items.append(f"{module}::{name}#{word}")
        if kind == "trait":
            body = text[m.end():block_end(text, m.end())]
            items.extend(f"{module}::{name}.{f}" for f in re.findall(r"\bfn (\w+)", body))
    for m in re.finditer(r"^impl(?:<[^>]*>)?\s+(?:(\w+)(?:<[^>]*>)?\s+for\s+)?(\w+)\s*\{", text, re.M):
        trait, name = m.groups()
        if name not in public_types:
            continue
        body = text[m.end() - 1:block_end(text, m.end() - 1)]
        if trait is None:
            items.extend(f"{module}::{name}.{f}" for f in re.findall(r"\bpub (?:async )?fn (\w+)", body))
        elif trait in public_types or (RUST / f"{module}.rs").read_text(encoding="utf-8").count(f"pub trait {trait}"):
            items.extend(f"{module}::{name}.{f}" for f in re.findall(r"\bfn (\w+)", body))
    depth = 0
    for line in text.splitlines():
        if depth == 0:
            m = re.match(r"pub (?:async )?fn (\w+)|pub const (\w+)", line.strip())
            if m:
                items.append(f"{module}::{m.group(1) or m.group(2)}")
        depth += line.count("{") - line.count("}")
    return sorted(set(items))


def cyrius_symbols():
    """Every symbol src/*.cyr defines: `fn f`, `const C`, `struct S`, `enum E`, `trait T`, `method S.m` (impl
    blocks)."""
    syms = set()
    for path in sorted(SRC.glob("*.cyr")):
        text = re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8"))
        for m in re.finditer(r"^(fn|const|struct|enum|trait) (\w+)", text, re.M):
            syms.add(f"{m.group(1)} {m.group(2)}")
        for m in re.finditer(r"^impl (?:(\w+) for )?(\w+)\s*\{", text, re.M):
            body = text[m.end() - 1:block_end(text, m.end() - 1)]
            for f in re.findall(r"^\s+fn (\w+)[<(]", body, re.M):
                syms.add(f"method {m.group(2)}.{f}")
        for m in re.finditer(r"^trait (\w+)\s*\{", text, re.M):
            body = text[m.end() - 1:block_end(text, m.end() - 1)]
            for f in re.findall(r"\bfn (\w+)[<(]", body):
                syms.add(f"method {m.group(1)}.{f}")
    return syms


def wrap(text, width=116):
    """text filled to width, never breaking inside a `code span`."""
    parts = text.split("`")
    for i in range(1, len(parts), 2):
        parts[i] = parts[i].replace(" ", "\0")
    filled = textwrap.fill("`".join(parts), width=width, break_on_hyphens=False, break_long_words=False)
    return filled.replace("\0", " ").split("\n")


def render(table, done, pending, failures):
    """docs/development/surface-parity.md: the table, a section per module."""
    head = ("Generated by `scripts/surface_parity.py --write`; `--check` is the gate. Every public item of bodh "
            "1.1.0 (`rust-old/src/`), and the Cyrius symbols that port it (ADR 0002 row 15's names) or the decision "
            "that ports it without one.")
    body = (f"1.1.0 has **{done + pending}** public items in **{len(table)}** modules: each `pub fn`, `pub const`, "
            f"type, method and derive. **{done}** are mapped, **{pending}** pending, with **{len(failures)}** "
            "failures. The crate root, `lib.rs`, declares the modules and re-exports `BodhError` (`error::BodhError` "
            "below); it has no public item of its own. A `Bdh<Type>` method `m` is the function `Bdh<Type>_m` (ADR "
            "0002 row 15).")
    lines = ["# The surface-parity map", ""] + ["> " + s for s in wrap(head)] + [""] + wrap(body) + [""]
    for module, rows in table:
        lines += [f"## `{module}.rs`", ""]
        if not rows:
            lines += ["No public item: its shims are crate-private.", ""]
            continue
        lines += ["| Rust item | Cyrius |", "|---|---|"]
        for item, port in rows:
            if port is None:
                cell = "pending"
            elif isinstance(port, str):
                cell = port.replace("|", "\\|")
            else:
                cell = ", ".join(f"`{s}`" for s in port)
            lines.append(f"| `{item}` | {cell} |")
        lines.append("")
    return "\n".join(lines)


def main(argv):
    check = "--check" in argv
    syms = cyrius_symbols()
    failures = []
    seen = set()
    pending = 0
    table = []
    for module in PORTED + list(PARTIAL):
        print(f"== {module}.rs" + (f" (in progress, {PARTIAL[module]})" if module in PARTIAL else ""))
        rows = []
        for item in rust_items(module):
            seen.add(item)
            port = SURFACE.get(item)
            rows.append((item, port))
            if port is None and module in PARTIAL:
                pending += 1
                print(f"  {item:48s} pending ({PARTIAL[module]})")
            elif port is None:
                failures.append(f"{item}: no SURFACE entry")
                print(f"  {item:48s} UNMAPPED")
            elif isinstance(port, str):
                print(f"  {item:48s} {port}")
            else:
                missing = [s for s in port if s not in syms]
                failures.extend(f"{item}: src/ defines no {s}" for s in missing)
                status = "MISSING " + ", ".join(missing) if missing else ", ".join(port)
                print(f"  {item:48s} {status}")
        table.append((module, rows))
    for key in sorted(set(SURFACE) - seen):
        failures.append(f"{key}: SURFACE lists an item 1.1.0 doesn't have")
    done = len(seen) - pending
    text = render(table, done, pending, failures)
    if "--write" in argv:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT)}")
    elif check and (not OUT.exists() or OUT.read_text(encoding="utf-8") != text):
        failures.append(f"{OUT.relative_to(ROOT)} is STALE (run with --write)")
    for msg in failures:
        print("FAILED:", msg)
    print(f"surface parity: {done} items in {len(PORTED) + len(PARTIAL)} modules, {pending} pending, "
          f"{len(failures)} failures")
    return 1 if check and failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
