//! Request-wide deferred chunk token accumulator coalescing cross-message BPE counts into one pass.
//!
//! Enables harness, tool, and protocol extractors to schedule text, slice, side-text, and multi-file
//! primary token recipes and resolve them via a single `count_tokens_batch` call.

use crate::tokenizer::TokenCounter;
use crate::types::media_scope::MediaElideScope;
use crate::types::{ChunkBody, ExtractedChunk};

#[derive(Debug)]
enum TokenRecipe {
    Content {
        chunk_idx: usize,
        min_text: u64,
        offset: u64,
        min_total: u64,
    },
    ContentSlice {
        chunk_idx: usize,
        start: usize,
        end: usize,
        min_text: u64,
        offset: u64,
        min_total: u64,
    },
    SideText {
        chunk_idx: usize,
        text: String,
        span_id: Option<u32>,
        min_text: u64,
        offset: u64,
        min_total: u64,
    },
    TwoTexts {
        chunk_idx: usize,
        a: String,
        b: String,
        offset: u64,
        min_total: u64,
    },
    MultiFilePrimary {
        first_chunk_idx: usize,
        file_count: usize,
        min_text: u64,
        offset: u64,
    },
    MultiFileSideText {
        first_chunk_idx: usize,
        file_count: usize,
        text: String,
        span_id: Option<u32>,
        min_text: u64,
        offset: u64,
    },
}

/// Request-wide deferred chunk token accumulator coalescing all chunk BPE counts into one batch pass.
#[derive(Debug, Default)]
pub(crate) struct ChunkTokenBatch {
    recipes: Vec<TokenRecipe>,
}

#[derive(Clone, Copy)]
enum SlotSource {
    Zero,
    Precomputed(u64),
    Batch(usize),
}

fn push_slice<'a>(slices: &mut Vec<&'a str>, s: &'a str) -> SlotSource {
    if s.is_empty() {
        SlotSource::Zero
    } else {
        let idx = slices.len();
        slices.push(s);
        SlotSource::Batch(idx)
    }
}

fn chunk_source<'a>(
    chunks: &'a [ExtractedChunk],
    chunk_idx: usize,
    scope: MediaElideScope<'_>,
    slices: &mut Vec<&'a str>,
) -> SlotSource {
    let Some(chunk) = chunks.get(chunk_idx) else {
        return SlotSource::Zero;
    };
    match &chunk.content {
        ChunkBody::ElidedSummary { tokens, .. } => SlotSource::Precomputed(*tokens),
        ChunkBody::Text(text) => {
            if let Some(tok) = chunk
                .precomputed_span_id
                .and_then(|id| scope.span_tokens(id))
            {
                SlotSource::Precomputed(tok)
            } else {
                push_slice(slices, text)
            }
        }
    }
}

fn side_source<'a>(
    text: &'a str,
    span_id: Option<u32>,
    scope: MediaElideScope<'_>,
    slices: &mut Vec<&'a str>,
) -> SlotSource {
    if let Some(tok) = span_id.and_then(|id| scope.span_tokens(id)) {
        SlotSource::Precomputed(tok)
    } else {
        push_slice(slices, text)
    }
}

impl ChunkTokenBatch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push_content(
        &mut self,
        chunk_idx: usize,
        min_text: u64,
        offset: u64,
        min_total: u64,
    ) {
        self.recipes.push(TokenRecipe::Content {
            chunk_idx,
            min_text,
            offset,
            min_total,
        });
    }

    pub(crate) fn push_content_slice(
        &mut self,
        chunk_idx: usize,
        start: usize,
        end: usize,
        min_text: u64,
        offset: u64,
        min_total: u64,
    ) {
        self.recipes.push(TokenRecipe::ContentSlice {
            chunk_idx,
            start,
            end,
            min_text,
            offset,
            min_total,
        });
    }

    pub(crate) fn push_side_text(
        &mut self,
        chunk_idx: usize,
        text: String,
        min_text: u64,
        offset: u64,
        min_total: u64,
    ) {
        self.push_side_text_with_span(chunk_idx, text, None, min_text, offset, min_total);
    }

    pub(crate) fn push_side_text_with_span(
        &mut self,
        chunk_idx: usize,
        text: String,
        span_id: Option<u32>,
        min_text: u64,
        offset: u64,
        min_total: u64,
    ) {
        self.recipes.push(TokenRecipe::SideText {
            chunk_idx,
            text,
            span_id,
            min_text,
            offset,
            min_total,
        });
    }

    pub(crate) fn push_two_texts(
        &mut self,
        chunk_idx: usize,
        a: String,
        b: String,
        offset: u64,
        min_total: u64,
    ) {
        self.recipes.push(TokenRecipe::TwoTexts {
            chunk_idx,
            a,
            b,
            offset,
            min_total,
        });
    }

    pub(crate) fn push_multifile_primary(
        &mut self,
        first_chunk_idx: usize,
        file_count: usize,
        min_text: u64,
        offset: u64,
    ) {
        self.recipes.push(TokenRecipe::MultiFilePrimary {
            first_chunk_idx,
            file_count,
            min_text,
            offset,
        });
    }

    pub(crate) fn push_multifile_side_text(
        &mut self,
        first_chunk_idx: usize,
        file_count: usize,
        text: String,
        min_text: u64,
        offset: u64,
    ) {
        self.recipes.push(TokenRecipe::MultiFileSideText {
            first_chunk_idx,
            file_count,
            text,
            span_id: None,
            min_text,
            offset,
        });
    }

    /// Evaluates all deferred text slices in at most one [`TokenCounter::count_tokens_batch`] call
    /// and writes back exact `raw_tokens` across `chunks`.
    #[cfg(test)]
    pub(crate) fn resolve(&self, chunks: &mut [ExtractedChunk], tokenizer: &dyn TokenCounter) {
        self.resolve_scoped(chunks, tokenizer, MediaElideScope::NONE);
    }

    /// Evaluates deferred recipes, reusing [`ChunkBody::ElidedSummary`] and Stage-0 `span_id`
    /// token counts before batching remaining misses into a single `count_tokens_batch` call.
    pub(crate) fn resolve_scoped(
        &self,
        chunks: &mut [ExtractedChunk],
        tokenizer: &dyn TokenCounter,
        scope: MediaElideScope<'_>,
    ) {
        if self.recipes.is_empty() {
            return;
        }
        let mut slices: Vec<&str> = Vec::with_capacity(self.recipes.len());
        let mut slot_sources: Vec<(SlotSource, SlotSource)> =
            Vec::with_capacity(self.recipes.len());

        for recipe in &self.recipes {
            let pair = match recipe {
                TokenRecipe::Content { chunk_idx, .. } => (
                    chunk_source(chunks, *chunk_idx, scope, &mut slices),
                    SlotSource::Zero,
                ),
                TokenRecipe::ContentSlice {
                    chunk_idx,
                    start,
                    end,
                    ..
                } => {
                    let s = chunks
                        .get(*chunk_idx)
                        .and_then(|c| c.content.as_str().get(*start..*end))
                        .unwrap_or("");
                    (push_slice(&mut slices, s), SlotSource::Zero)
                }
                TokenRecipe::SideText { text, span_id, .. } => (
                    side_source(text, *span_id, scope, &mut slices),
                    SlotSource::Zero,
                ),
                TokenRecipe::TwoTexts { a, b, .. } => {
                    (push_slice(&mut slices, a), push_slice(&mut slices, b))
                }
                TokenRecipe::MultiFilePrimary {
                    first_chunk_idx, ..
                } => (
                    chunk_source(chunks, *first_chunk_idx, scope, &mut slices),
                    SlotSource::Zero,
                ),
                TokenRecipe::MultiFileSideText { text, span_id, .. } => (
                    side_source(text, *span_id, scope, &mut slices),
                    SlotSource::Zero,
                ),
            };
            slot_sources.push(pair);
        }

        let counts = if slices.is_empty() {
            Vec::new()
        } else {
            tokenizer.count_tokens_batch(&slices)
        };
        let tok_of = |src: SlotSource| -> u64 {
            match src {
                SlotSource::Zero => 0,
                SlotSource::Precomputed(tok) => tok,
                SlotSource::Batch(idx) => counts.get(idx).copied().unwrap_or(0),
            }
        };

        for (recipe, (s1, s2)) in self.recipes.iter().zip(slot_sources) {
            match *recipe {
                TokenRecipe::Content {
                    chunk_idx,
                    min_text,
                    offset,
                    min_total,
                }
                | TokenRecipe::ContentSlice {
                    chunk_idx,
                    min_text,
                    offset,
                    min_total,
                    ..
                }
                | TokenRecipe::SideText {
                    chunk_idx,
                    min_text,
                    offset,
                    min_total,
                    ..
                } => {
                    if let Some(chunk) = chunks.get_mut(chunk_idx) {
                        chunk.raw_tokens = tok_of(s1)
                            .max(min_text)
                            .saturating_add(offset)
                            .max(min_total);
                    }
                }
                TokenRecipe::TwoTexts {
                    chunk_idx,
                    offset,
                    min_total,
                    ..
                } => {
                    if let Some(chunk) = chunks.get_mut(chunk_idx) {
                        chunk.raw_tokens = tok_of(s1)
                            .saturating_add(tok_of(s2))
                            .saturating_add(offset)
                            .max(min_total);
                    }
                }
                TokenRecipe::MultiFilePrimary {
                    first_chunk_idx,
                    file_count,
                    min_text,
                    offset,
                }
                | TokenRecipe::MultiFileSideText {
                    first_chunk_idx,
                    file_count,
                    min_text,
                    offset,
                    ..
                } => {
                    if file_count == 0 {
                        continue;
                    }
                    let total = tok_of(s1).max(min_text).saturating_add(offset);
                    let fc = file_count as u64;
                    let base = total / fc;
                    let rem = total % fc;
                    for j in 0..file_count {
                        if let Some(chunk) = chunks.get_mut(first_chunk_idx + j) {
                            chunk.raw_tokens = base + u64::from((j as u64) < rem);
                        }
                    }
                }
            }
        }
    }
}
