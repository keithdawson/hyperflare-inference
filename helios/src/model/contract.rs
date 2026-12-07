/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared storage, value sources, and frontend syntax independent of model identity.

use super::VisionCapabilities;
use crate::{
    Result,
    execution::{BufferDescriptor, ExecutionManifest, GraphKind, TunedBinding},
};

#[cfg(kani)]
mod kani_proofs;

macro_rules! contract_enum {
    ($name:ident { $($variant:ident = $value:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(i32)]
        pub enum $name { $($variant = $value),+ }
        impl TryFrom<i32> for $name {
            type Error = crate::Error;
            fn try_from(value: i32) -> Result<Self> {
                match value {
                    $($value => Ok(Self::$variant),)+
                    _ => Err(concat!("unsupported ", stringify!($name)).into()),
                }
            }
        }
        #[cfg(any(feature = "frontend", feature = "runtime-core"))]
        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                serializer.serialize_i32(*self as i32)
            }
        }
        #[cfg(any(feature = "frontend", feature = "runtime-core"))]
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
                let value = <i32 as serde::Deserialize>::deserialize(deserializer)?;
                Self::try_from(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

contract_enum!(HistoryKind {
    PagedKeyValue = 1, PagedLatent = 2, SlidingWindow = 3, RecurrentState = 4, ContinuationState = 5,
});
contract_enum!(ValueSource {
    Constant = 1, RequestSlot = 2, RequestGeneration = 3, LiveRows = 4,
    QueryLength = 5, SampleEnabled = 6, PromptToken = 7, PendingToken = 8,
    PromptAndPendingToken = 9, PromptPosition = 10, ImageFeatureIndex = 11,
    ImageLeftContext = 12, ImageRightContext = 13, PageTable = 14,
    LiveStateRows = 15, LiveStateRow = 16, PrefixStateRow = 17, SnapshotStateRow = 18,
    ConsumedTokens = 19, SnapshotConsumedTokens = 20, PrefillRow = 21,
    SamplingSeed = 22, SamplingParameters = 23, SamplingTopK = 24, MaxNewTokens = 25,
    EosTokenIds = 26, EosCount = 27, PromptHistogram = 28, GrammarMask = 29,
    GrammarEnabled = 30, CopyTokenIds = 31, CopyTokenCount = 32,
    CopyConsumedTokens = 33, CopyGeneration = 34, CopyGrammarMask = 35,
    CopyGrammarCount = 36, ImageTensor = 37, ImageFeatureSlot = 38, PromptTargetToken = 39, SpeculativePrefixLimit = 40,
    PromptLookaheadToken = 41, PromptLookaheadLength = 42, CoreParameter = 43,
});
contract_enum!(InputIndexing { Scalar = 1, SubmissionRow = 2, RequestRow = 3, PackedToken = 4, ActiveRow = 5 });
contract_enum!(StateAccessKind { Read = 1, Write = 2, ReadWrite = 3 });
contract_enum!(ToolParserKind { QwenCoder = 1, GlmArgumentTags = 2, Dsml = 3, Xtml = 4, MiniMaxXml = 5, GemmaCall = 6, Atem = 7, TmlJson = 8, TaggedJson = 9 });
contract_enum!(ReasoningParserKind { ThinkTags = 1, XtmlThink = 2, MmThink = 3, ChannelThought = 4, RecipientHeaders = 5, ContentHeaders = 6 });
contract_enum!(ImagePreparationKind { Qwen = 1, Mimo = 2, Deepseek = 3, Moonvit = 4, Step = 5, Radio = 6, DeepseekRowMajor = 7, Glm = 8, PatchMerge = 9, PaddedGrid = 10 });
contract_enum!(ImageLayoutKind { Qwen = 1, Mimo = 2, Deepseek = 3, Moonvit = 4, Step = 5, Radio = 6, DeepseekRowMajor = 7, Glm = 8, Bracketed = 9, ClassToken = 10 });
contract_enum!(GraphOperation { Init = 1, Restore = 2, Snapshot = 3, Prefill = 4, Decode = 5, Resume = 6, Vision = 7, Speculative = 8, Mixed = 9, ScoredPrefill = 12, TerminalPrefill = 14 });

impl TryFrom<GraphKind> for GraphOperation {
    type Error = crate::Error;

    fn try_from(kind: GraphKind) -> Result<Self> {
        Ok(match kind {
            GraphKind::Init => Self::Init,
            GraphKind::Restore => Self::Restore,
            GraphKind::Snapshot => Self::Snapshot,
            GraphKind::Prefill => Self::Prefill,
            GraphKind::TerminalPrefill => Self::TerminalPrefill,
            GraphKind::ScoredPrefill => Self::ScoredPrefill,
            GraphKind::Decode => Self::Decode,
            GraphKind::Resume => Self::Resume,
            GraphKind::Vision => Self::Vision,
            GraphKind::Speculative => Self::Speculative,
            GraphKind::Mixed => Self::Mixed,
        })
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PreparedContract {
    pub version: u32,
    pub vocabulary: usize,
    pub input_vocabulary: usize,
    pub vision: VisionCapabilities,
    pub cache: CacheContract,
    pub graphs: Vec<GraphContract>,
    pub frontend: FrontendContract,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub core_parameters: Vec<CoreParameter>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub elastic_expert_cache: Option<ElasticExpertCacheContract>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ElasticExpertBandContract {
    pub band_id: u32,
    pub slot_start: u32,
    pub slot_end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ElasticExpertCacheContract {
    pub num_experts: u32,
    pub min_slots: u32,
    pub max_slots: u32,
    pub w13_bytes_per_slot: u64,
    pub w2_bytes_per_slot: u64,
    pub bands: Vec<ElasticExpertBandContract>,
    pub layers: Vec<u32>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")
    )]
    pub layer_w13_bytes_per_slot: std::collections::BTreeMap<u32, u64>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")
    )]
    pub layer_w2_bytes_per_slot: std::collections::BTreeMap<u32, u64>,
}

impl ElasticExpertCacheContract {
    pub fn w13_bytes_per_slot_for_layer(&self, layer: u32) -> u64 {
        self.layer_w13_bytes_per_slot
            .get(&layer)
            .copied()
            .unwrap_or(self.w13_bytes_per_slot)
    }

    pub fn w2_bytes_per_slot_for_layer(&self, layer: u32) -> u64 {
        self.layer_w2_bytes_per_slot
            .get(&layer)
            .copied()
            .unwrap_or(self.w2_bytes_per_slot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CoreParameterRange {
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CoreParameter {
    pub name: String,
    pub default_value: f32,
    pub range: Option<CoreParameterRange>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CodecField {
    pub buffer: String,
    pub offset: u64,
    pub length: u64,
    pub encoding: u32,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CodecLayout {
    pub revision: u32,
    pub fields: Vec<CodecField>,
    #[cfg_attr(
        any(feature = "frontend", feature = "runtime-core"),
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub gpu_module: Option<String>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct CacheContract {
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub codec_layout: Option<CodecLayout>,
    pub page_tokens: usize,
    pub regions: Vec<HistoryRegion>,
    pub page_tables: Vec<PageTableView>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct HistoryRegion {
    pub kind: HistoryKind,
    pub storage: StateView,
    pub tokens_per_record: usize,
    pub window_tokens: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PageTableView {
    pub buffer: String,
    pub page_offset: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ValueBinding {
    pub buffer: String,
    pub source: ValueSource,
    pub indexing: InputIndexing,
    pub value_offset: i64,
    pub padding: i64,
    pub tensor: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub parameter: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct StateView {
    pub buffer: String,
    pub offset: usize,
    pub stride: usize,
    pub nbytes: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct StateAccess {
    pub view: StateView,
    pub access: StateAccessKind,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct CompletionCursor {
    pub state: StateView,
    pub lag_tokens: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct GraphContract {
    pub graph: String,
    pub kind: GraphOperation,
    pub inputs: Vec<ValueBinding>,
    pub state: Vec<StateAccess>,
    pub state_rows_per_request: usize,
    pub draft_cursor: Option<CompletionCursor>,
    pub embedding_tables: Vec<u32>,
    pub pending_token: Option<StateView>,
    pub tuned_bindings: Vec<TunedBinding>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ToolParser {
    pub kind: ToolParserKind,
    pub wrapping_newlines: u32,
    pub tag_separator: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub open: String,
    #[cfg_attr(any(feature = "frontend", feature = "runtime-core"), serde(default))]
    pub close: String,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ReasoningParser {
    pub kind: ReasoningParserKind,
    pub open: String,
    pub close: String,
    pub wrapping_newlines: u32,
    pub terminal_markers: Vec<String>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct PrefixBoundary {
    pub roles: Vec<String>,
    pub append_role: Option<String>,
    pub continue_final_message: bool,
    pub minimum_messages: usize,
    pub required_start: String,
    pub required_end: String,
    pub required_marker: String,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct FrontendContract {
    pub tools: Option<ToolParser>,
    pub reasoning: Option<ReasoningParser>,
    pub image_preparation: Option<ImagePreparationKind>,
    pub image_layout: Option<ImageLayoutKind>,
    pub rejected_tokens: Vec<u32>,
    pub position_dimensions: usize,
    pub assistant_marker: String,
    pub message_end_markers: Vec<String>,
    pub prefix_boundary: Option<PrefixBoundary>,
    pub image_tokens: Option<ImageTokenLayout>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ImageTokenLayout {
    pub feature_token: u32,
    pub span: Option<ImageSpan>,
}

#[derive(Clone, Debug)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
pub struct ImageSpan {
    pub start_token: u32,
    pub end_token: u32,
    pub max_tokens: usize,
    pub interior_tokens: Vec<u32>,
    pub unscoped_tokens: Vec<u32>,
}

impl ImageTokenLayout {
    /// The feature token and every token that the image span writes.
    pub fn token_ids(&self) -> impl Iterator<Item = u32> + '_ {
        let span = self.span.iter().flat_map(|span| {
            [span.start_token, span.end_token]
                .into_iter()
                .chain(span.interior_tokens.iter().copied())
                .chain(span.unscoped_tokens.iter().copied())
        });
        std::iter::once(self.feature_token).chain(span)
    }
}

pub fn canonical_core_parameter(value: f32) -> f32 {
    if value == 0. { 0. } else { value }
}

pub(crate) fn is_text_forward_graph(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Resume
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    )
}

impl CoreParameter {
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty()
            || !self.default_value.is_finite()
            || self.range.is_some_and(|range| {
                !range.min.is_finite()
                    || !range.max.is_finite()
                    || range.min > range.max
                    || !(range.min..=range.max).contains(&self.default_value)
            })
        {
            return Err("invalid core-parameter declaration".into());
        }
        Ok(())
    }

    pub fn resolve_value(&self, requested: Option<f32>) -> Result<f32> {
        let mut value = requested.unwrap_or(self.default_value);
        if !value.is_finite() {
            return Err("core_parameters values must be finite FP32 numbers".into());
        }
        if let Some(range) = self.range {
            value = value.clamp(range.min, range.max);
        }
        Ok(canonical_core_parameter(value))
    }

    pub fn validate_value(&self, value: f32) -> bool {
        value.is_finite()
            && value.to_bits() == canonical_core_parameter(value).to_bits()
            && self
                .range
                .is_none_or(|range| value >= range.min && value <= range.max)
    }
}

pub fn validate_core_parameter_declarations(parameters: &[CoreParameter]) -> Result<()> {
    let mut names = std::collections::HashSet::new();
    for parameter in parameters {
        parameter.validate()?;
        if !names.insert(parameter.name.as_str()) {
            return Err("duplicate core-parameter declaration".into());
        }
    }
    Ok(())
}

pub fn validate_resolved_core_parameters(
    parameters: &[CoreParameter],
    values: &crate::model::CoreParameters,
) -> Result<()> {
    if values.len() != parameters.len()
        || parameters.iter().any(|parameter| {
            values
                .get(&parameter.name)
                .is_none_or(|&value| !parameter.validate_value(value))
        })
    {
        return Err("core_parameters does not match the model core's resolved parameters".into());
    }
    Ok(())
}

impl PreparedContract {
    pub fn graph(&self, name: &str) -> Result<&GraphContract> {
        self.graphs
            .iter()
            .find(|g| g.graph == name)
            .ok_or_else(|| format!("graph {name} has no semantic contract").into())
    }

    pub fn core_parameter(&self, name: &str) -> Option<&CoreParameter> {
        self.core_parameters
            .iter()
            .find(|parameter| parameter.name == name)
    }

    pub fn resolve_core_parameters(
        &self,
        requested: &crate::model::CoreParameters,
    ) -> Result<crate::model::CoreParameters> {
        if requested
            .keys()
            .any(|name| self.core_parameter(name).is_none())
        {
            return Err(
                "core_parameters contains a parameter not declared by the model core".into(),
            );
        }
        let mut resolved = crate::model::CoreParameters::new();
        for parameter in &self.core_parameters {
            let value = parameter.resolve_value(requested.get(&parameter.name).copied())?;
            resolved.insert(parameter.name.clone(), value);
        }
        Ok(resolved)
    }

    pub fn validate_core_parameters(&self, values: &crate::model::CoreParameters) -> Result<()> {
        validate_resolved_core_parameters(&self.core_parameters, values)
    }

    pub fn validate(&self, manifest: &ExecutionManifest) -> Result<()> {
        if !(1..=3).contains(&self.version) {
            return Err("unsupported prepared model contract version; re-export the model core".into());
        }
        if self.vocabulary == 0
            || self.input_vocabulary < self.vocabulary
            || self.input_vocabulary > u32::MAX as usize
            || self.cache.page_tokens == 0
            || !matches!(self.frontend.position_dimensions, 0 | 3)
        {
            return Err("invalid prepared model contract vocabulary or geometry".into());
        }
        self.vision.validate()?;
        validate_core_parameter_declarations(&self.core_parameters)?;
        let mut saw_text_forward = false;
        self.frontend.validate()?;
        if self.vision.enabled() != self.frontend.image_layout.is_some()
            || self.frontend.image_layout.is_some() != self.frontend.image_preparation.is_some()
        {
            return Err("image processing and prepared vision capacities must agree".into());
        }
        for region in &self.cache.regions {
            region.storage.validate(manifest)?;
            if region.tokens_per_record == 0
                || (matches!(
                    region.kind,
                    HistoryKind::PagedKeyValue | HistoryKind::PagedLatent
                ) && (!self
                    .cache
                    .page_tokens
                    .is_multiple_of(region.tokens_per_record)
                    || region.window_tokens != 0))
                || (region.kind == HistoryKind::SlidingWindow && region.window_tokens == 0)
            {
                return Err("invalid attention history storage geometry".into());
            }
        }
        if self.vision.enabled() != self.frontend.image_tokens.is_some()
            || self.frontend.image_tokens.as_ref().is_some_and(|layout| {
                layout.feature_token as usize >= self.input_vocabulary
                    || layout.span.as_ref().is_some_and(|span| {
                        span.max_tokens == 0
                            || span.start_token == span.end_token
                            || [span.start_token, span.end_token]
                                .iter()
                                .chain(&span.interior_tokens)
                                .chain(&span.unscoped_tokens)
                                .any(|id| *id as usize >= self.input_vocabulary)
                    })
            })
        {
            return Err("invalid prepared image-token layout".into());
        }
        let mut views = std::collections::HashSet::new();
        for view in &self.cache.page_tables {
            if !views.insert(&view.buffer) {
                return Err("duplicate page-table view".into());
            }
        }
        let protected: std::collections::HashSet<_> = manifest.tuning_graphs.iter()
            .flat_map(|graph| graph.outputs.iter().chain(std::iter::once(&graph.status_buffer)))
            .collect();
        for name in &protected {
            manifest.buffer(name)?;
            if self.cache.regions.iter().any(|region| &region.storage.buffer == *name)
                || self.cache.page_tables.iter().any(|view| &view.buffer == *name)
                || self.graphs.iter().any(|graph| {
                    graph.inputs.iter().any(|input| &input.buffer == *name)
                        || graph.state.iter().any(|state| &state.view.buffer == *name)
                        || graph.pending_token.as_ref().is_some_and(|view| &view.buffer == *name)
                        || graph.draft_cursor.as_ref().is_some_and(|cursor| &cursor.state.buffer == *name)
                }) {
                return Err("startup tuning storage overlaps request inputs or state".into());
            }
        }
        let mut names = std::collections::HashSet::new();
        for graph in &self.graphs {
            if !names.insert(&graph.graph) || graph.state_rows_per_request == 0 {
                return Err(
                    "duplicate graph contract or invalid continuation-row requirement".into(),
                );
            }
        }
        for descriptor in &manifest.graphs {
            let graph = self.graph(&descriptor.name)?;
            if graph.kind != descriptor.kind.try_into()? {
                return Err("semantic graph operation differs from its execution catalog".into());
            }
            let semantic: std::collections::BTreeMap<_, _> = graph.tuned_bindings.iter()
                .map(|binding| (&binding.buffer, &binding.tuning_graph)).collect();
            let physical: std::collections::BTreeMap<_, _> = descriptor.tuned_bindings.iter()
                .map(|binding| (&binding.buffer, &binding.tuning_graph)).collect();
            if semantic.len() != graph.tuned_bindings.len()
                || physical.len() != descriptor.tuned_bindings.len() || semantic != physical {
                return Err("semantic tuned bindings differ from the execution catalog".into());
            }
            let targets: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptTargetToken).collect();
            if (descriptor.kind == GraphKind::ScoredPrefill && (targets.len() != 1
                || targets[0].indexing != InputIndexing::PackedToken || targets[0].value_offset != 0
                || targets[0].padding != -1 || targets[0].buffer != "prompt_target_tokens"))
                || (descriptor.kind != GraphKind::ScoredPrefill && !targets.is_empty()) {
                return Err("prompt targets belong only to scored prefill graphs".into());
            }
            let la_tokens: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptLookaheadToken).collect();
            let la_lengths: Vec<_> = graph.inputs.iter().filter(|b| b.source == ValueSource::PromptLookaheadLength).collect();
            if !la_tokens.is_empty() || !la_lengths.is_empty() {
                if !matches!(
                    descriptor.kind,
                    GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill | GraphKind::Mixed
                ) {
                    return Err("prompt lookahead inputs belong only to prefill-capable graphs".into());
                }
                if la_tokens.len() != 1
                    || la_lengths.len() != 1
                    || la_tokens[0].buffer != "lookahead_token_ids"
                    || la_tokens[0].indexing != InputIndexing::PackedToken
                    || la_tokens[0].value_offset != 0
                    || la_tokens[0].padding != 0
                    || la_lengths[0].buffer != "lookahead_query_lengths"
                    || la_lengths[0].indexing != InputIndexing::SubmissionRow
                    || la_lengths[0].value_offset != 0
                    || la_lengths[0].padding != 0
                    || manifest.buffer(&la_lengths[0].buffer)?.dtype != crate::execution::Dtype::Int32
                {
                    return Err("prompt lookahead requires paired packed lookahead_token_ids and int32 submission-row lookahead_query_lengths bindings".into());
                }
            }
            let text_forward = is_text_forward_graph(descriptor.kind);
            saw_text_forward |= text_forward;
            let mut graph_parameters = std::collections::HashSet::new();
            let mut destinations = std::collections::HashSet::new();
            for input in &graph.inputs {
                if !destinations.insert(&input.buffer)
                    || !descriptor
                        .input_bindings
                        .iter()
                        .any(|b| b.buffer_name == input.buffer)
                {
                    return Err("semantic input must have one graph transport binding".into());
                }
                let buffer = manifest.buffer(&input.buffer)?;
                let mut stride = 1;
                if buffer
                    .shape
                    .iter()
                    .zip(&buffer.strides)
                    .rev()
                    .any(|(size, actual)| {
                        let mismatch = *actual != stride;
                        stride = stride.saturating_mul(*size);
                        mismatch
                    })
                {
                    return Err("host input bindings require contiguous prepared storage".into());
                }
                let core_parameter = input.source == ValueSource::CoreParameter;
                if core_parameter == input.parameter.is_empty() {
                    return Err("invalid core-parameter graph binding".into());
                }
                if core_parameter {
                    if !text_forward {
                        return Err(
                            "core-parameter bindings belong only to text forward graphs".into(),
                        );
                    }
                    if self.core_parameter(&input.parameter).is_none()
                        || buffer.dtype != crate::execution::Dtype::Float32
                        || buffer.shape.is_empty()
                        || buffer.shape[0] < manifest.request_capacity()
                        || buffer.shape[1..].iter().any(|&extent| extent != 1)
                        || !matches!(
                            input.indexing,
                            InputIndexing::SubmissionRow
                                | InputIndexing::RequestRow
                                | InputIndexing::ActiveRow
                        )
                        || input.value_offset != 0
                        || input.padding != 0
                        || !input.tensor.is_empty()
                    {
                        return Err("invalid core-parameter graph binding".into());
                    }
                    graph_parameters.insert(input.parameter.as_str());
                }
            }
            if text_forward && graph_parameters.len() != self.core_parameters.len() {
                return Err(
                    "every selected text forward graph must bind every declared core parameter"
                        .into(),
                );
            }
            let prefix: Vec<_> = graph.inputs.iter().filter(|input| input.source == ValueSource::SpeculativePrefixLimit).collect();
            let query: Vec<_> = graph.inputs.iter().filter(|input| input.source == ValueSource::QueryLength).collect();
            if descriptor.kind == GraphKind::Speculative {
                let binding = match (prefix.as_slice(), query.as_slice()) {
                    ([binding], []) | ([], [binding]) => binding,
                    _ => return Err("speculative operation requires exact query lengths or prefix ceilings exclusively".into()),
                };
                if binding.indexing != InputIndexing::SubmissionRow
                    || binding.value_offset != 0 || binding.padding != 0
                    || manifest.buffer(&binding.buffer)?.dtype != crate::execution::Dtype::Int32 {
                    return Err("speculative lengths require one int32 submission-row binding".into());
                }
                if !prefix.is_empty() && descriptor.draft_tokens > 0
                    && descriptor.confidence_width != descriptor.draft_tokens {
                    return Err("device prefix allocation requires declared proposal confidence output".into());
                }
            } else if !prefix.is_empty() {
                return Err("speculative prefix ceilings require a speculative operation".into());
            }
            for access in &graph.state {
                access.view.validate(manifest)?;
            }
            if graph.inputs.iter().any(|b| {
                matches!(
                    b.source,
                    ValueSource::CopyTokenIds
                        | ValueSource::CopyTokenCount
                        | ValueSource::CopyConsumedTokens
                        | ValueSource::CopyGeneration
                        | ValueSource::CopyGrammarMask
                        | ValueSource::CopyGrammarCount
                ) && !matches!(descriptor.kind, GraphKind::Speculative | GraphKind::Mixed)
            }) {
                return Err("copy proposals require a verification operation".into());
            }
            if let Some(cursor) = &graph.draft_cursor {
                cursor.state.validate(manifest)?;
                if !graph.state.iter().any(|access| {
                    access.access != StateAccessKind::Read && access.view.contains(&cursor.state)
                }) {
                    return Err("history cursor requires a declared graph state update".into());
                }
            }
            if let Some(pending) = &graph.pending_token {
                pending.validate(manifest)?;
                if !graph
                    .state
                    .iter()
                    .any(|s| s.view.contains(pending) && s.access != StateAccessKind::Write)
                {
                    return Err("pending token requires a declared device-state read".into());
                }
            }
            if let Some(pending) = &graph.pending_token {
                for operation in [
                    GraphOperation::Init,
                    GraphOperation::Restore,
                    GraphOperation::Prefill,
                    GraphOperation::TerminalPrefill,
                    GraphOperation::ScoredPrefill,
                    GraphOperation::Resume,
                    GraphOperation::Decode,
                    GraphOperation::Speculative,
                    GraphOperation::Mixed,
                ] {
                    let mut producers = self
                        .graphs
                        .iter()
                        .filter(|producer| producer.kind == operation)
                        .peekable();
                    let required = matches!(operation, GraphOperation::Init | GraphOperation::Restore | GraphOperation::Prefill);
                    if (required && producers.peek().is_none()) || producers.any(|producer| {
                            !producer.state.iter().any(|s| {
                                s.access != StateAccessKind::Read && s.view.contains(pending)
                            })
                        })
                    {
                        return Err(
                            "device pending-token input lacks an admission or sampling producer"
                                .into(),
                        );
                    }
                }
            }
            if matches!(
                descriptor.kind,
                GraphKind::Decode
                    | GraphKind::Speculative
                    | GraphKind::Mixed
            ) && !graph.inputs.iter().any(|b| {
                matches!(
                    b.source,
                    ValueSource::PendingToken | ValueSource::PromptAndPendingToken
                )
            }) && graph.pending_token.is_none()
            {
                return Err("decode graph must declare its pending token source".into());
            }
        }
        if !self.core_parameters.is_empty() && !saw_text_forward {
            return Err(
                "declared core parameters require at least one selected text forward graph".into(),
            );
        }
        Ok(())
    }
}

impl StateView {
    fn contains(&self, other: &Self) -> bool {
        self.buffer == other.buffer
            && self.stride == other.stride
            && self.offset <= other.offset
            && self
                .offset
                .checked_add(self.nbytes)
                .zip(other.offset.checked_add(other.nbytes))
                .is_some_and(|(outer, inner)| inner <= outer)
    }

    fn validate(&self, manifest: &ExecutionManifest) -> Result<()> {
        let buffer = manifest.buffer(&self.buffer)?;
        if !self.fits_storage(buffer) {
            return Err("persistent state view exceeds its prepared storage".into());
        }
        Ok(())
    }

    fn fits_storage(&self, buffer: &BufferDescriptor) -> bool {
        self.nbytes != 0
            && !buffer.shape.is_empty()
            && buffer
                .strides
                .first()
                .and_then(|stride| stride.checked_mul(buffer.dtype.size()))
                == Some(self.stride)
            && self
                .offset
                .checked_add(self.nbytes)
                .is_some_and(|end| end <= self.stride)
            && buffer.shape[0]
                .checked_mul(self.stride)
                .is_some_and(|end| end <= buffer.nbytes)
    }
}

fn valid_delimiters(open: &str, close: &str, fixed: Option<(&str, &str)>) -> bool {
    match fixed {
        Some((expected_open, expected_close)) => open == expected_open && close == expected_close,
        None => !open.is_empty() && !close.is_empty() && open != close,
    }
}

impl FrontendContract {
    fn validate(&self) -> Result<()> {
        if self.assistant_marker.is_empty() || self.message_end_markers.iter().any(String::is_empty)
        {
            return Err("assistant envelope requires nonempty delimiters".into());
        }
        if let Some(tool) = &self.tools {
            let fixed = (tool.kind != ToolParserKind::TaggedJson).then_some(("", ""));
            if !valid_delimiters(&tool.open, &tool.close, fixed)
                || tool.wrapping_newlines > 1
                || (tool.kind != ToolParserKind::QwenCoder && tool.wrapping_newlines != 0)
                || (tool.kind != ToolParserKind::Dsml && !tool.tag_separator.is_empty())
                || !matches!(tool.tag_separator.as_str(), "" | " ")
            {
                return Err("unsupported tool parser syntax parameters".into());
            }
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::Atem)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::RecipientHeaders)
        {
            return Err("ATEM recipient framing requires recipient-header reasoning syntax".into());
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::TmlJson)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::ContentHeaders)
        {
            return Err("TML JSON framing requires content-header reasoning syntax".into());
        }
        if self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::Xtml)
            != self.reasoning.as_ref().is_some_and(|r| r.kind == ReasoningParserKind::XtmlThink)
        {
            return Err("XTML framing requires XTML think reasoning syntax".into());
        }
        if let Some(reasoning) = &self.reasoning {
            let dsml = self.tools.as_ref().is_some_and(|t| t.kind == ToolParserKind::Dsml);
            if dsml && reasoning.kind != ReasoningParserKind::ThinkTags {
                return Err("DSML tool syntax supports only think-tag reasoning".into());
            }
            let fixed = match reasoning.kind {
                ReasoningParserKind::ThinkTags => dsml.then_some(("<think>", "</think>")),
                ReasoningParserKind::XtmlThink => Some(("<|open|>think<|sep|>", "<|close|>think<|sep|>")),
                ReasoningParserKind::MmThink => Some(("<mm:think>", "</mm:think>")),
                ReasoningParserKind::ChannelThought => Some(("<|channel>thought", "<channel|>")),
                ReasoningParserKind::RecipientHeaders => Some(("<|start|>assistant to=self<|message|>", "<|eom|>")),
                ReasoningParserKind::ContentHeaders => Some(("<|content_thinking|>", "<|end_message|>")),
            };
            let tool_open = self.tools.as_ref().and_then(|tool| match tool.kind {
                ToolParserKind::QwenCoder | ToolParserKind::GlmArgumentTags => Some("<tool_call>"),
                ToolParserKind::GemmaCall => Some("<|tool_call>"),
                ToolParserKind::TaggedJson => Some(tool.open.as_str()),
                _ => None,
            });
            if !valid_delimiters(&reasoning.open, &reasoning.close, fixed)
                || (matches!(
                    reasoning.kind,
                    ReasoningParserKind::XtmlThink
                        | ReasoningParserKind::RecipientHeaders
                        | ReasoningParserKind::ContentHeaders
                ) && (reasoning.wrapping_newlines != 0 || !reasoning.terminal_markers.is_empty()))
                || reasoning.wrapping_newlines > 1
                || reasoning
                    .terminal_markers
                    .iter()
                    .any(|marker| Some(marker.as_str()) != tool_open)
            {
                return Err("unsupported think-tag reasoning parameters".into());
            }
        }
        if self.prefix_boundary.as_ref().is_some_and(|p| {
            p.roles.is_empty()
                || p.roles.iter().any(String::is_empty)
                || p.append_role.as_ref().is_some_and(String::is_empty)
        }) {
            return Err("prefix boundary requires nonempty message roles".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_contract_versions_validate_declared_state_storage() {
        let config = crate::model::tests::config();
        let manifest = crate::model::testing::manifest(&config);
        for version in [1, 2, 3] {
            let mut contract = config.contract.clone();
            contract.version = version;
            contract.validate(&manifest).unwrap();
            contract.graphs[0].state[0].view.buffer = "missing_state".into();
            assert!(contract.validate(&manifest).is_err());
        }
        for version in [0, 4, u32::MAX] {
            let mut contract = config.contract.clone();
            contract.version = version;
            assert!(contract.validate(&manifest).is_err());
        }
    }

    #[test]
    fn state_view_validation_resolves_buffers_and_preserves_storage_errors() {
        use crate::{Error, ExecutionError, execution::Dtype};
        let view = StateView { buffer: "state".into(), offset: 4, stride: 16, nbytes: 12 };
        let buffer = BufferDescriptor {
            name: "state".into(), address: 4096, nbytes: 32,
            dtype: Dtype::Int32, shape: vec![2], strides: vec![4],
        };
        let mut manifest = ExecutionManifest {
            engram: None, collectives: None, cache: None, offload: None, elastic: None,
            abi_version: crate::execution::ABI_VERSION, context: 0, device: 0,
            completion_token_capacity: 8,
            max_active: 1, input_frame_bytes: 8,
            buffers: vec![BufferDescriptor {
                name: "other".into(), shape: vec![], ..buffer.clone()
            }, buffer],
            graphs: vec![], peer_copy_graphs: vec![], tuning_graphs: vec![], persistent_workers: vec![],
        };
        view.validate(&manifest).unwrap();
        let mut missing = view.clone();
        missing.buffer = "missing".into();
        missing.nbytes = 0;
        let error = missing.validate(&manifest).unwrap_err();
        assert!(matches!(&error, Error::Execution(ExecutionError::Manifest(_))));
        assert_eq!(error.to_string(), "unknown buffer \"missing\"");

        type Invalid = (&'static str, fn(&mut StateView, &mut BufferDescriptor));
        let cases: [Invalid; 9] = [
            ("zero extent", |v, _| v.nbytes = 0),
            ("empty shape", |_, b| b.shape.clear()),
            ("missing element stride", |_, b| b.strides.clear()),
            ("mismatched byte stride", |_, b| b.strides[0] = 5),
            ("element stride overflow", |_, b| b.strides[0] = usize::MAX),
            ("view extent overflow", |v, _| v.offset = usize::MAX),
            ("view extends past its row", |v, _| v.offset = 5),
            ("row extent overflow", |_, b| b.shape[0] = usize::MAX),
            ("rows extend past storage", |_, b| b.nbytes = 31),
        ];
        for (name, invalidate) in cases {
            let mut invalid_view = view.clone();
            let saved = manifest.buffers[1].clone();
            invalidate(&mut invalid_view, &mut manifest.buffers[1]);
            let error = invalid_view.validate(&manifest).unwrap_err();
            assert!(matches!(&error, Error::Execution(ExecutionError::State(_))), "{name}");
            assert_eq!(error.to_string(), "persistent state view exceeds its prepared storage", "{name}");
            manifest.buffers[1] = saved;
        }
        let exact = StateView {
            buffer: "state".into(), offset: usize::MAX - 1, stride: usize::MAX, nbytes: 1,
        };
        manifest.buffers[1].dtype = Dtype::Uint8;
        manifest.buffers[1].shape = vec![1];
        manifest.buffers[1].strides = vec![usize::MAX];
        manifest.buffers[1].nbytes = usize::MAX;
        exact.validate(&manifest).unwrap();
    }

    #[test]
    fn recipient_syntax_requires_matching_typed_parsers_and_known_identifiers() {
        assert_eq!(ToolParserKind::try_from(7).unwrap(), ToolParserKind::Atem);
        assert_eq!(ReasoningParserKind::try_from(5).unwrap(), ReasoningParserKind::RecipientHeaders);
        for value in [0, 10, 999] { assert!(ToolParserKind::try_from(value).is_err()); }
        for value in [0, 7, 999] { assert!(ReasoningParserKind::try_from(value).is_err()); }
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {kind: ToolParserKind::Atem, wrapping_newlines: 0, tag_separator: String::new(), open: String::new(), close: String::new() });
        assert!(syntax.validate().is_err());
        syntax.reasoning = Some(ReasoningParser {kind: ReasoningParserKind::ThinkTags, open: "<think>".into(), close: "</think>".into(), wrapping_newlines: 0, terminal_markers: vec![]});
        let reasoning = syntax.reasoning.as_mut().unwrap();
        reasoning.kind = ReasoningParserKind::RecipientHeaders;
        reasoning.open = "<|start|>assistant to=self<|message|>".into();
        reasoning.close = "<|eom|>".into();
        reasoning.wrapping_newlines = 0;
        reasoning.terminal_markers.clear();
        syntax.tools.as_mut().unwrap().wrapping_newlines = 0;
        assert!(syntax.validate().is_ok());
    }

    #[test]
    fn content_header_syntax_requires_matching_json_tools_and_delimiters() {
        assert_eq!(ToolParserKind::try_from(8).unwrap(), ToolParserKind::TmlJson);
        assert_eq!(ReasoningParserKind::try_from(6).unwrap(), ReasoningParserKind::ContentHeaders);
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser { kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0, tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        assert!(syntax.validate().is_err());
        syntax.reasoning = Some(ReasoningParser { kind: ReasoningParserKind::ContentHeaders,
            open: "<|content_thinking|>".into(), close: "<|end_message|>".into(),
            wrapping_newlines: 0, terminal_markers: vec![] });
        assert!(syntax.validate().is_ok());
        syntax.reasoning.as_mut().unwrap().close = "</think>".into();
        assert!(syntax.validate().is_err());
        syntax.reasoning.as_mut().unwrap().close = "<|end_message|>".into();
        syntax.tools = None;
        assert!(syntax.validate().is_err());
    }

    #[test]
    #[cfg(any(feature = "frontend", feature = "runtime-core"))]
    fn inkling2_recipe_frontend_declares_valid_content_header_syntax() {
        // tests/recipes/test_inkling2_frontend.py checks that the recipe declares this fixture.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/support/contracts/inkling2_frontend.json");
        let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for (variant, preparation, layout) in [
            ("text", None, None),
            ("vision", Some(ImagePreparationKind::PaddedGrid), Some(ImageLayoutKind::ClassToken)),
        ] {
            let frontend: FrontendContract = serde_json::from_value(fixture[variant].clone()).unwrap();
            frontend.validate().unwrap();
            assert_eq!(frontend.tools.as_ref().unwrap().kind, ToolParserKind::TmlJson);
            assert_eq!(frontend.reasoning.as_ref().unwrap().kind, ReasoningParserKind::ContentHeaders);
            assert_eq!((frontend.image_preparation, frontend.image_layout), (preparation, layout));
            assert_eq!(frontend.image_tokens.is_some(), layout.is_some());
        }
    }

    #[test]
    fn startup_tuning_bindings_match_transport_and_exclude_request_state() {
        use crate::execution::{BufferDescriptor, Dtype, TuningGraphDescriptor};
        let config = crate::model::tests::config();
        let mut contract = config.contract.clone();
        let mut manifest = crate::model::testing::manifest(&config);
        let base = manifest.buffers.iter().map(|buffer| buffer.address + buffer.nbytes).max().unwrap() + 256;
        for (index, name) in ["tuning_winner", "tuning_status"].into_iter().enumerate() {
            manifest.buffers.push(BufferDescriptor {
                name: name.into(), address: (base + 255) / 256 * 256 + index * 256,
                nbytes: 4, dtype: Dtype::Int32, shape: vec![1], strides: vec![1],
            });
        }
        manifest.tuning_graphs.push(TuningGraphDescriptor {
            name: "startup_tune".into(), handle: 99999, outputs: vec!["tuning_winner".into()],
            status_buffer: "tuning_status".into(),
        });
        let binding = TunedBinding { buffer: "tuning_winner".into(), tuning_graph: "startup_tune".into() };
        manifest.graphs[0].tuned_bindings.push(binding.clone());
        let name = manifest.graphs[0].name.clone();
        contract.graphs.iter_mut().find(|graph| graph.graph == name).unwrap().tuned_bindings.push(binding);
        contract.validate(&manifest).unwrap();
        let mut wrong = contract.clone();
        wrong.graphs.iter_mut().find(|graph| graph.graph == name).unwrap().tuned_bindings.clear();
        assert!(wrong.validate(&manifest).unwrap_err().to_string().contains("semantic tuned bindings"));
        let mut wrong = contract.clone();
        let graph = wrong.graphs.iter_mut().find(|graph| graph.graph == name).unwrap();
        graph.tuned_bindings.push(graph.tuned_bindings[0].clone());
        assert!(wrong.validate(&manifest).unwrap_err().to_string().contains("semantic tuned bindings"));
        for protected in [contract.graphs[0].inputs[0].buffer.clone(),
            contract.graphs[0].state[0].view.buffer.clone()] {
            let mut wrong_manifest = manifest.clone();
            wrong_manifest.tuning_graphs[0].status_buffer = protected;
            assert!(contract.validate(&wrong_manifest).unwrap_err().to_string().contains("overlaps request"));
        }
    }

    #[test]
    fn startup_tuning_outputs_cannot_alias_cache_storage() {
        let config = crate::model::tests::config();
        let mut contract = config.contract.clone();
        let mut manifest = crate::model::testing::manifest(&config);
        let storage = contract.graphs[0].state[0].view.clone();
        contract.cache.regions.push(HistoryRegion {
            kind: HistoryKind::RecurrentState, storage: storage.clone(), tokens_per_record: 1, window_tokens: 0,
        });
        manifest.tuning_graphs.push(crate::execution::TuningGraphDescriptor {
            name: "tune".into(), handle: 99999, outputs: vec![storage.buffer], status_buffer: "frame_index".into(),
        });
        assert!(contract.validate(&manifest).unwrap_err().to_string().contains("overlaps request"));
    }

    #[test]
    fn pending_token_admission_writes_are_distinct_from_generation_reads() {
        let mut config = crate::model::tests::config();
        let manifest = crate::model::testing::manifest(&config);
        let pending = config.contract.graphs.iter()
            .find_map(|graph| graph.pending_token.clone()).unwrap();
        for graph in &mut config.contract.graphs {
            if matches!(graph.kind, GraphOperation::Init | GraphOperation::Restore) {
                graph.pending_token = None;
                for state in &mut graph.state {
                    if state.view.contains(&pending) {
                        state.access = StateAccessKind::Write;
                    }
                }
            }
        }
        config.contract.validate(&manifest).unwrap();
        for operation in [GraphOperation::Init, GraphOperation::Restore] {
            let mut invalid = config.contract.clone();
            invalid.graphs.iter_mut().find(|graph| graph.kind == operation)
                .unwrap().pending_token = Some(pending.clone());
            assert!(invalid.validate(&manifest).unwrap_err().to_string()
                .contains("pending token requires a declared device-state read"));

            let mut missing_producer = config.contract.clone();
            missing_producer.graphs.iter_mut().find(|graph| graph.kind == operation)
                .unwrap().state.retain(|state| !state.view.contains(&pending));
            assert!(missing_producer.validate(&manifest).unwrap_err().to_string()
                .contains("device pending-token input lacks an admission or sampling producer"));
        }
        let mut invalid = config.contract.clone();
        for state in &mut invalid.graphs.iter_mut()
            .find(|graph| graph.kind == GraphOperation::Decode).unwrap().state
        {
            if state.view.contains(&pending) {
                state.access = StateAccessKind::Write;
            }
        }
        assert!(invalid.validate(&manifest).unwrap_err().to_string()
            .contains("pending token requires a declared device-state read"));
    }

    #[test]
    fn reasoning_terminal_markers_follow_the_declared_tool_opener() {
        let think = (ReasoningParserKind::ThinkTags, "<think>", "</think>");
        let channel = (ReasoningParserKind::ChannelThought, "<|channel>thought", "<channel|>");
        let bare = (ReasoningParserKind::ChannelThought, "<|channel>", "<channel|>");
        for (tool, (kind, open, close), marker, valid) in [
            (ToolParserKind::QwenCoder, think, "<tool_call>", true),
            (ToolParserKind::GlmArgumentTags, think, "<tool_call>", true),
            (ToolParserKind::GemmaCall, channel, "<|tool_call>", true),
            (ToolParserKind::GemmaCall, think, "<|tool_call>", true),
            (ToolParserKind::GemmaCall, channel, "<tool_call>", false),
            (ToolParserKind::QwenCoder, think, "<|tool_call>", false),
            (ToolParserKind::MiniMaxXml, think, "<tool_call>", false),
            (ToolParserKind::GemmaCall, bare, "<|tool_call>", false),
        ] {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.tools = Some(ToolParser {
                kind: tool,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
            });
            syntax.reasoning = Some(ReasoningParser {
                kind,
                open: open.into(),
                close: close.into(),
                wrapping_newlines: 1,
                terminal_markers: vec![marker.into()],
            });
            let result = syntax.validate();
            assert_eq!(result.is_ok(), valid, "{tool:?} {open} {marker} {result:?}");
        }
    }

    #[test]
    fn generic_think_tags_and_tagged_json_validate_custom_delimiters() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::TaggedJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<ctrl3>".into(),
            close: "<ctrl4>".into(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<ctrl1>".into(),
            close: "<ctrl2>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<ctrl3>".into()],
        });
        syntax.validate().unwrap();

        // Terminal marker must match the declared TaggedJson opener.
        let mut bad_marker = syntax.clone();
        bad_marker.reasoning.as_mut().unwrap().terminal_markers = vec!["<tool_call>".into()];
        assert!(bad_marker.validate().is_err());

        // Empty or identical delimiters are rejected for both ThinkTags and TaggedJson.
        for (open, close) in [("", "</t>"), ("<t>", ""), ("<t>", "<t>")] {
            let mut bad_reason = syntax.clone();
            bad_reason.reasoning.as_mut().unwrap().open = open.into();
            bad_reason.reasoning.as_mut().unwrap().close = close.into();
            assert!(bad_reason.validate().is_err());

            let mut bad_tool = syntax.clone();
            bad_tool.tools.as_mut().unwrap().open = open.into();
            bad_tool.tools.as_mut().unwrap().close = close.into();
            bad_tool.reasoning = None;
            assert!(bad_tool.validate().is_err());
        }

        // Fixed-tag tool parsers reject custom open/close strings.
        let mut bad_fixed = syntax.clone();
        bad_fixed.reasoning = None;
        bad_fixed.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: "<ctrl3>".into(),
            close: "<ctrl4>".into(),
        });
        assert!(bad_fixed.validate().is_err());

        // Tool-free outputs accept custom ThinkTags delimiters.
        let mut tool_free = syntax.clone();
        tool_free.tools = None;
        tool_free.reasoning.as_mut().unwrap().terminal_markers.clear();
        tool_free.validate().unwrap();

        // DSML accepts fixed <think>/</think> or no reasoning, and rejects custom ThinkTags or other kinds.
        let dsml_tool = ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        };
        let mut dsml_default = syntax.clone();
        dsml_default.tools = Some(dsml_tool.clone());
        dsml_default.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        dsml_default.validate().unwrap();

        let mut dsml_none = dsml_default.clone();
        dsml_none.reasoning = None;
        dsml_none.validate().unwrap();

        let mut dsml_custom = dsml_default.clone();
        dsml_custom.reasoning.as_mut().unwrap().open = "<ctrl1>".into();
        dsml_custom.reasoning.as_mut().unwrap().close = "<ctrl2>".into();
        assert!(dsml_custom.validate().is_err());

        let mut dsml_mm = dsml_default.clone();
        dsml_mm.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::MmThink,
            open: "<mm:think>".into(),
            close: "</mm:think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        assert!(dsml_mm.validate().is_err());

        // XTML and XTML_THINK require each other bidirectionally.
        let xtml_tool = ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        };
        let xtml_reason = ReasoningParser {
            kind: ReasoningParserKind::XtmlThink,
            open: "<|open|>think<|sep|>".into(),
            close: "<|close|>think<|sep|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        };
        let mut xtml_valid = syntax.clone();
        xtml_valid.tools = Some(xtml_tool.clone());
        xtml_valid.reasoning = Some(xtml_reason.clone());
        xtml_valid.validate().unwrap();

        let mut xtml_with_think = xtml_valid.clone();
        xtml_with_think.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<ctrl1>".into(),
            close: "<ctrl2>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        assert!(xtml_with_think.validate().is_err());

        let mut xtml_without_reason = xtml_valid.clone();
        xtml_without_reason.reasoning = None;
        assert!(xtml_without_reason.validate().is_err());

        let mut xtml_reason_without_tool = xtml_valid.clone();
        xtml_reason_without_tool.tools = None;
        assert!(xtml_reason_without_tool.validate().is_err());
    }
}
