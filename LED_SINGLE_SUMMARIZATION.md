# LED Single Summarization

## Purpose
Fine-tune LED (`allenai/led-base-16384`) to generate one abstractive summary
from each complete lecture transcript.

## Dataset schema
Each train, validation, and test CSV must contain:

- `lecture_id`
- `transcript`
- `reference_summary`

The notebook removes rows with missing/empty required values and verifies
that lecture IDs are disjoint across the three splits.

## Model and configuration
- Model: `allenai/led-base-16384`
- Maximum source length: 1,024 tokens (as configured in the supplied code)
- Maximum target length: 256 tokens
- Batch size: 1
- Gradient accumulation: 8
- Epochs: 5
- Learning rate: 2e-5
- Generation beams: 2
- Global attention: first token in each input sequence

## Outputs
- Fine-tuned model and tokenizer in `OUTPUT_DIR`
- `led_single_summarization_test_predictions.csv`
- `led_single_summarization_metrics.json`

## Important implementation note
The supplied code ended after defining the LED global-attention data collator.
The notebook adds tokenization, trainer configuration, training, test generation,
and ROUGE-1/ROUGE-2/ROUGE-L evaluation so that the experiment is runnable as a
complete baseline workflow. Confirm the installed Transformers version's
`Seq2SeqTrainingArguments` parameter names and run a small smoke test before
full training.

This is **single-document summarization**, not chunk-based hierarchical
summarization. It belongs under the same NPTEL Lecture Summarization repository.
