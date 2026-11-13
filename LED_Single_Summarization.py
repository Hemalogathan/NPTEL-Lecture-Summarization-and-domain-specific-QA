# ============================================================
# LED SINGLE-LECTURE SUMMARIZATION
# NPTEL lecture transcript -> one abstractive summary
# Model: allenai/led-base-16384
# ============================================================

# CELL 1 — Install dependencies (run only if required)
# !pip install -q transformers datasets accelerate rouge-score sentencepiece

# CELL 2 — Imports
import os
import gc
import time
import json
import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    LEDTokenizer,
    LEDForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
)
from rouge_score import rouge_scorer

# CELL 3 — Reproducibility and GPU
set_seed(42)
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
else:
    raise RuntimeError("Please enable GPU in Google Colab.")

# CELL 4 — Configuration
MODEL_NAME = "allenai/led-base-16384"

TRAIN_FILE = "/content/flat_t5_train.csv"
VAL_FILE = "/content/flat_t5_validation.csv"
TEST_FILE = "/content/flat_t5_test.csv"

OUTPUT_DIR = "/content/led_nptel_model"

MAX_SOURCE_LENGTH = 1024
MAX_TARGET_LENGTH = 256
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
EPOCHS = 5
LEARNING_RATE = 2e-5
NUM_BEAMS = 2

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_NAME)
print("Source length:", MAX_SOURCE_LENGTH)
print("Target length:", MAX_TARGET_LENGTH)

# CELL 5 — Validate and clean train/validation/test datasets
REQUIRED_COLUMNS = [
    "lecture_id",
    "transcript",
    "reference_summary",
]

def clean_dataframe(df, name):
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )

    df = df.dropna(
        subset=["lecture_id", "transcript", "reference_summary"]
    ).copy()

    df["lecture_id"] = df["lecture_id"].astype(str)
    df["transcript"] = df["transcript"].astype(str)
    df["reference_summary"] = df["reference_summary"].astype(str)

    df = df[
        (df["lecture_id"].str.strip() != "") &
        (df["transcript"].str.strip() != "") &
        (df["reference_summary"].str.strip() != "")
    ]

    return df.reset_index(drop=True)

train_df = clean_dataframe(pd.read_csv(TRAIN_FILE), "Train")
val_df = clean_dataframe(pd.read_csv(VAL_FILE), "Validation")
test_df = clean_dataframe(pd.read_csv(TEST_FILE), "Test")

# Ensure that no lecture appears in more than one split.
train_ids = set(train_df["lecture_id"])
val_ids = set(val_df["lecture_id"])
test_ids = set(test_df["lecture_id"])

assert train_ids.isdisjoint(val_ids), "Train/validation lecture leakage detected."
assert train_ids.isdisjoint(test_ids), "Train/test lecture leakage detected."
assert val_ids.isdisjoint(test_ids), "Validation/test lecture leakage detected."

print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))
print("Training lectures:", len(train_ids))
print("Validation lectures:", len(val_ids))
print("Testing lectures:", len(test_ids))
print("Lecture-level separation verified.")

# CELL 6 — Load LED tokenizer and model
tokenizer = LEDTokenizer.from_pretrained(MODEL_NAME)

model = LEDForConditionalGeneration.from_pretrained(MODEL_NAME)

model.gradient_checkpointing_enable()
model.config.use_cache = False

print("LED model loaded successfully.")

# CELL 7 — Tokenize datasets
def preprocess_function(examples):
    model_inputs = tokenizer(
        examples["transcript"],
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        padding=False,
    )

    labels = tokenizer(
        text_target=examples["reference_summary"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
val_dataset = Dataset.from_pandas(val_df, preserve_index=False)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

tokenized_train = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=train_dataset.column_names,
)

tokenized_val = val_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=val_dataset.column_names,
)

tokenized_test = test_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=test_dataset.column_names,
)

print("Tokenization completed.")
print("Training examples:", len(tokenized_train))
print("Validation examples:", len(tokenized_val))
print("Testing examples:", len(tokenized_test))

# CELL 8 — LED data collator with global attention on the first token
base_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8,
)

def led_data_collator(features):
    features = [dict(feature) for feature in features]

    # The global attention mask is created for the padded batch below.
    for feature in features:
        feature.pop("global_attention_mask", None)

    batch = base_collator(features)

    global_mask = torch.zeros_like(batch["attention_mask"])
    global_mask[:, 0] = 1
    batch["global_attention_mask"] = global_mask

    return batch

print("LED global-attention data collator configured.")

# CELL 9 — Training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    predict_with_generate=True,
    generation_max_length=MAX_TARGET_LENGTH,
    generation_num_beams=NUM_BEAMS,
    fp16=torch.cuda.is_available(),
    logging_steps=10,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    seed=42,
)

# CELL 10 — Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    processing_class=tokenizer,
    data_collator=led_data_collator,
)

print("LED trainer created.")
print("Training examples:", len(tokenized_train))
print("Validation examples:", len(tokenized_val))

# CELL 11 — Train
train_result = trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training completed.")
print("Training loss:", train_result.training_loss)
print("Model saved to:", OUTPUT_DIR)

# CELL 12 — Test-set generation
prediction_output = trainer.predict(
    tokenized_test,
    max_length=MAX_TARGET_LENGTH,
    num_beams=NUM_BEAMS,
)

predicted_ids = prediction_output.predictions
if isinstance(predicted_ids, tuple):
    predicted_ids = predicted_ids[0]

generated_summaries = tokenizer.batch_decode(
    predicted_ids,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=True,
)

references = test_df["reference_summary"].tolist()
sources = test_df["transcript"].tolist()

# CELL 13 — ROUGE evaluation
rouge = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)

rouge_rows = []
for lecture_id, prediction, reference in zip(
    test_df["lecture_id"], generated_summaries, references
):
    scores = rouge.score(reference, prediction)
    rouge_rows.append({
        "lecture_id": lecture_id,
        "generated_summary": prediction,
        "reference_summary": reference,
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    })

results_df = pd.DataFrame(rouge_rows)
os.makedirs(OUTPUT_DIR, exist_ok=True)

results_path = os.path.join(OUTPUT_DIR, "led_single_summarization_test_predictions.csv")
results_df.to_csv(results_path, index=False)

summary_metrics = {
    "test_examples": int(len(results_df)),
    "rouge1_mean": float(results_df["rouge1"].mean()),
    "rouge2_mean": float(results_df["rouge2"].mean()),
    "rougeL_mean": float(results_df["rougeL"].mean()),
    "model_name": MODEL_NAME,
    "max_source_length": MAX_SOURCE_LENGTH,
    "max_target_length": MAX_TARGET_LENGTH,
    "num_beams": NUM_BEAMS,
}

metrics_path = os.path.join(OUTPUT_DIR, "led_single_summarization_metrics.json")
with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(summary_metrics, file, indent=2)

print("Test predictions saved:", results_path)
print("Metrics:", summary_metrics)

# Note:
# This notebook implements LED single-document summarization:
# one full transcript is provided as the source and one reference summary
# is used as the target. It is not the PEGASUS chunk-level hierarchy.
