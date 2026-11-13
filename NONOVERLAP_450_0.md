# Non-overlapping 450-token summarization code

This implementation adapts the submitted PEGASUS hierarchical summarization
pipeline to **450-token chunks with zero overlap (450/0)**.

## What changed from the attached 450/50 code

- `CHUNK_SIZE = 450`
- `OVERLAP = 0`
- Chunk stride is therefore 450 tokens.
- Output folder and ZIP names identify the 450/0 experiment.
- Topic group IDs are generated using `enumerate`.
- Each topic-group record includes its chunk IDs, token boundaries, and generated topic summary.
- The primary hierarchical summary includes both topic labels and topic summaries.
- Metadata records the chunking strategy and configuration.

## Method details

1. Upload one cleaned lecture transcript (`.txt`).
2. Tokenize with `google/pegasus-cnn_dailymail`.
3. Segment into consecutive 450-token windows without overlap.
4. Generate each chunk summary using PEGASUS with four-beam deterministic decoding.
5. Group adjacent chunk summaries in groups of two.
6. Generate KeyBERT keyword labels and a PEGASUS summary for each group.
7. Save chunk-level, topic-level, and metadata outputs.

**Important methodological note:** The topic grouping is chronological grouping of adjacent chunks.
KeyBERT supplies keyword labels; this is a heuristic topic-aware hierarchy, not a learned
topic segmentation model or ground-truth topic annotation.

## Outputs

- `chunking_details.csv`
- `chunk_summaries.csv`
- `topic_group_summaries.csv`
- `topic_based_hierarchical_summary.txt`
- `optional_global_abstract.txt`
- `metadata.json`
- `nonoverlap_450_0_topic_hierarchical_outputs.zip`

Review generated summaries for factual accuracy before using them in experiments or publication.
