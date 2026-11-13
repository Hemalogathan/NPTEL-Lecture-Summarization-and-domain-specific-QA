\#PEGASUS Hierarchical Topic-based Abstractive Summarization System

\# ============================================================

\# COMPLETE COLAB CODE

\# 450-token chunks + 50-token overlap

\# PEGASUS chunk summaries + topic-based hierarchical summary

\# ============================================================

\# Upload ONE cleaned lecture transcript (.txt).

\# Output ZIP includes chunking details, chunk summaries, topic summaries,

\# optional global abstract, and model-loading metadata.

\#

\# Model-loading note:

\# PEGASUS uses sinusoidal positional embeddings. Depending on Transformers

\# version, the loading report may list encoder/decoder embed_positions.weight

\# as missing because these are generated deterministically. This script allows

\# ONLY those two expected keys. Any other missing/unexpected/mismatched keys

\# stop the run.

\# ============================================================



\# CELL 1 — Optional installation (run only if required; restart runtime after)

\# %pip install -q transformers==4.57.6 sentence-transformers keybert sentencepiece nltk



\# CELL 2 — Imports

import re, json, csv, zipfile, warnings

from pathlib import Path



import torch

import nltk

from google.colab import files

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from sentence_transformers import SentenceTransformer

from keybert import KeyBERT



nltk.download("punkt", quiet=True)

try:

    nltk.download("punkt_tab", quiet=True)

except Exception:

    pass



\# ---------------- SETTINGS ----------------

MODEL_NAME = "google/pegasus-cnn_dailymail"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 450

OVERLAP = 50

MAX_INPUT_TOKENS = 900

CHUNK_SUMMARY_MAX_NEW_TOKENS = 350

TOPIC_SUMMARY_MAX_NEW_TOKENS = 380

GLOBAL_ABSTRACT_MAX_NEW_TOKENS = 160

TOPIC_GROUP_SIZE = 2

NUM_BEAMS = 4

SEED = 42



torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")



\# ---------------- UPLOAD TRANSCRIPT ----------------

uploaded = files.upload()

txt_files = [n for n in uploaded if n.lower().endswith(".txt")]

if not txt_files:

    raise ValueError("Upload one cleaned lecture transcript (.txt).")

transcript_file = txt_files[0]

transcript = Path(transcript_file).read_text(encoding="utf-8", errors="ignore")

transcript = re.sub(r"\s+", " ", transcript).strip()

if not transcript:

    raise ValueError("The uploaded transcript is empty.")

print(f"Transcript file: {transcript_file}")

print(f"Words: {len(transcript.split())}")



\# ---------------- LOAD MODEL + VALIDATE LOADING REPORT ----------------

print("\nLoading PEGASUS checkpoint...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model, info = AutoModelForSeq2SeqLM.from_pretrained(

    MODEL_NAME, output_loading_info=True

)



missing_keys = set(info.get("missing_keys", []))

unexpected_keys = info.get("unexpected_keys", [])

mismatched_keys = info.get("mismatched_keys", [])



expected_missing = {

    "model.encoder.embed_positions.weight",

    "model.decoder.embed_positions.weight",

}

other_missing = missing_keys - expected_missing



print("Missing keys:", sorted(missing_keys))

print("Unexpected keys:", unexpected_keys)

print("Mismatched keys:", mismatched_keys)



if other_missing or unexpected_keys or mismatched_keys:

    raise RuntimeError(

        "Unexpected PEGASUS checkpoint loading issue. "

        f"Other missing={sorted(other_missing)}, unexpected={unexpected_keys}, "

        f"mismatched={mismatched_keys}. Stop and resolve this before using outputs."

    )



if missing_keys & expected_missing:

    print(

        "Note: only the expected encoder/decoder positional embedding keys are missing. "

        "PEGASUS uses sinusoidal positional embeddings; inspect outputs carefully."

    )

else:

    print("No missing PEGASUS keys reported.")



model = model.to(device).eval()

\# Use max_new_tokens in generate() calls; avoid conflicting generation length settings.

try:

    model.generation_config.min_length = 0

except Exception:

    pass



\# ---------------- CREATE TOKEN CHUNKS ----------------

def make_token_chunks(text, chunk_size=450, overlap=50):

    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]

    step = chunk_size - overlap

    if step <= 0:

        raise ValueError("Overlap must be smaller than chunk size.")

    results = []

    for start in range(0, len(ids), step):

        piece = ids[start:start + chunk_size]

        if not piece:

            break

        results.append({

            "chunk_id": len(results) + 1,

            "token_start": start + 1,

            "token_end": start + len(piece),

            "token_count": len(piece),

            "source_text": tokenizer.decode(piece, skip_special_tokens=True),

        })

        if start + chunk_size >= len(ids):

            break

    return results



chunks = make_token_chunks(transcript, CHUNK_SIZE, OVERLAP)

print(f"\nNumber of chunks: {len(chunks)}")

for c in chunks:

    print(

        f"Chunk {c['chunk_id']}: tokens {c['token_start']}-{c['token_end']} "

        f"({c['token_count']} tokens)"

    )



\# ---------------- PEGASUS SUMMARIZATION FUNCTION ----------------

def summarize(text, max_new_tokens, min_new_tokens=20):

    encoded = tokenizer(

        text,

        max_length=MAX_INPUT_TOKENS,

        truncation=True,

        return_tensors="pt",

    ).to(device)

    with torch.inference_mode():

        output = model.generate(

            \*\*encoded,

            max_new_tokens=max_new_tokens,

            min_new_tokens=min(min_new_tokens, max_new_tokens // 2),

            num_beams=NUM_BEAMS,

            do_sample=False,

            no_repeat_ngram_size=3,

            length_penalty=1.0,

        )

    return tokenizer.decode(output[0], skip_special_tokens=True).strip()



\# ---------------- SUMMARIZE EVERY CHUNK ----------------

print("\nGenerating chunk-level summaries...")

for c in chunks:

    print(f"Summarizing chunk {c['chunk_id']}/{len(chunks)}...")

    c["chunk_summary"] = summarize(

        c["source_text"], CHUNK_SUMMARY_MAX_NEW_TOKENS, min_new_tokens=20

    )



\# ---------------- TOPIC LABELING + HIERARCHICAL SUMMARIZATION ----------------

print("\nLoading sentence embedding model and KeyBERT...")

embedder = SentenceTransformer(EMBED_MODEL, device=device)

kw_model = KeyBERT(model=embedder)



def get_topic_label(text):

    try:

        pairs = kw_model.extract_keywords(

            text,

            keyphrase_ngram_range=(1, 2),

            stop_words="english",

            top_n=3,

        )

        return ", ".join(term for term, \_ in pairs) if pairs else "Lecture topic"

    except Exception as exc:

        print("Keyword extraction warning:", exc)

        return "Lecture topic"



\# Group adjacent chunks in chronological order. This is heuristic topic-based grouping,

\# not a ground-truth topic model. All topic summaries remain in the primary output.

topic_groups = []

for start in range(0, len(chunks), TOPIC_GROUP_SIZE):

    members = chunks[start:start + TOPIC_GROUP_SIZE]

    group_source = " ".join(c["source_text"] for c in members)

    group_input = "\n".join(

        f"Chunk {c['chunk_id']} summary: {c['chunk_summary']}" for c in members

    )

    label = get_topic_label(group_source)

    topic_summary = summarize(

        group_input, TOPIC_SUMMARY_MAX_NEW_TOKENS, min_new_tokens=25

    )

    topic_groups.append({

        "topic_id": topic_num,

        "topic_label": label,

,

    })



\# Primary output: preserve every topic group. Do not collapse all topics into one summary.

topicwise_summary = "\n\n".join(

    f"Topic {t['topic_id']}: {t['topic_label']}\n"

        for t in topic_groups

)



\# Optional global abstract is secondary and may omit details.

print("\nGenerating optional global abstract...")

global_abstract = summarize(

    topicwise_summary, GLOBAL_ABSTRACT_MAX_NEW_TOKENS, min_new_tokens=20

)



\# ---------------- SAVE OUTPUTS ----------------

out_dir = Path("overlap_450_50_topic_hierarchical_outputs")

out_dir.mkdir(exist_ok=True)



with (out_dir / "chunking_details.csv").open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(

        f, fieldnames=["chunk_id", "token_start", "token_end", "token_count", "source_text"]

    )

    writer.writeheader()

    for c in chunks:

        writer.writerow({k: c[k] for k in writer.fieldnames})



with (out_dir / "chunk_summaries.csv").open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(

        f, fieldnames=[

            "chunk_id", "token_start", "token_end", "token_count",

            "source_text", "chunk_summary"

        ]

    )

    writer.writeheader()

    for c in chunks:

        writer.writerow({k: c[k] for k in writer.fieldnames})



with (out_dir / "topic_group_summaries.csv").open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(

        f, fieldnames=[

            "topic_id", "topic_label", "chunk_ids", "token_start",

            "token_end", "topic_summary"

        ]

    )

    writer.writeheader()

    writer.writerows(topic_groups)



(out_dir / "topic_based_hierarchical_summary.txt").write_text(

    "PRIMARY OUTPUT: TOPIC-BASED HIERARCHICAL SUMMARY\n\n"

    + topicwise_summary + "\n",

    encoding="utf-8",

)

metadata = {

    "transcript_file": transcript_file,

    "model": MODEL_NAME,

    "embedding_model": EMBED_MODEL,

    "device": device,

    "torch_version": torch.\_\_version\_\_,

    "transformers_version": \_\_import\_\_("transformers").\_\_version\_\_,

    "transcript_token_count": len(tokenizer(transcript, add_special_tokens=False)["input_ids"]),

    "chunk_size_tokens": CHUNK_SIZE,

    "overlap_tokens": OVERLAP,

    "number_of_chunks": len(chunks),

    "topic_group_size_in_chunks": TOPIC_GROUP_SIZE,

    "number_of_topic_groups": len(topic_groups),

    "missing_keys": sorted(missing_keys),

    "unexpected_keys": unexpected_keys,

    "mismatched_keys": mismatched_keys,

    "note": (

        "Topic labels are KeyBERT keyword suggestions; groups are adjacent chronological chunks. "

        "Inspect outputs for factual accuracy. The optional global abstract may be lossy."

    ),

}

(out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")



zip_name = "overlap_450_50_topic_hierarchical_outputs.zip"

with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:

    for path in out_dir.iterdir():

        zf.write(path, arcname=path.name)



\# ---------------- DISPLAY OUTPUTS ----------------

print("\n================ CHUNK SUMMARIES ================")

for c in chunks:

    print(f"\nChunk {c['chunk_id']} (tokens {c['token_start']}-{c['token_end']})")

    print(c["chunk_summary"])



print("\n================ PRIMARY TOPIC-BASED HIERARCHICAL SUMMARY ================")

print(topicwise_summary)

print("\n================ OPTIONAL GLOBAL ABSTRACT ================")

print(global_abstract)

print("\nSaved ZIP:", zip_name)

files.download(zip_name)





Fine tuning of 1024-250&#x20;

from google.colab import drive, files

import os

import shutil



\# Mount Google Drive

drive.mount('/content/drive')



\# Upload the 1024/250 CSV

uploaded = files.upload()



\# Google Drive destination

drive_folder = "/content/drive/MyDrive/PEGASUS_1024_250_Finetuning"

os.makedirs(drive_folder, exist_ok=True)



\# Copy uploaded dataset to Drive

for filename in uploaded.keys():

    source = os.path.join("/content", filename)

    destination = os.path.join(drive_folder, filename)



    shutil.copy2(source, destination)



    print("Uploaded successfully!")

    print("Google Drive path:", destination)

    print("File size:", os.path.getsize(destination), "bytes")



// Dataset load

import pandas as pd

import os



file_path = (

    "/content/drive/MyDrive/PEGASUS_1024_250_Finetuning/"

    "summary_dataset_train_all_lectures_1024_250_cut_hierarchical.csv"

)



df = pd.read_csv(file_path)



print("Dataset loaded successfully!")

print("Shape:", df.shape)



print("\nColumns:")

print(df.columns.tolist())



print("\nFirst 5 records:")

display(df.head())



print("\nUnique lectures:", df["lecture_id"].nunique())



print("\nMissing values:")

print(df.isnull().sum())



print("\nExisting split distribution:")

print(df["split"].value_counts(dropna=False))



//Dataset Split



import numpy as np

import pandas as pd



\# Get unique lecture IDs

lecture_ids = np.array(sorted(df["lecture_id"].unique()))



\# Reproducible shuffle

rng = np.random.RandomState(42)

rng.shuffle(lecture_ids)



\# 80:10:10 split

n_train = round(len(lecture_ids) \* 0.80)

n_val = round(len(lecture_ids) \* 0.10)



train_ids = lecture_ids[:n_train]

val_ids = lecture_ids[n_train:n_train + n_val]

test_ids = lecture_ids[n_train + n_val:]



\# Assign lecture-level splits

split_map = {}



for lecture_id in train_ids:

    split_map[lecture_id] = "train"



for lecture_id in val_ids:

    split_map[lecture_id] = "validation"



for lecture_id in test_ids:

    split_map[lecture_id] = "test"



df["split"] = df["lecture_id"].map(split_map)



\# Verify split

print("Lecture-level distribution:")

print(df.groupby("split")["lecture_id"].nunique())



print("\nChunk-level distribution:")

print(df["split"].value_counts())



\# Verify no lecture leakage

assert df.groupby("lecture_id")["split"].nunique().max() == 1



\# Save split dataset

split_path = (

    "/content/drive/MyDrive/PEGASUS_1024_250_Finetuning/"

    "summary_dataset_1024_250_80_10_10.csv"

)



df.to_csv(split_path, index=False)



print("\nDataset split saved successfully!")

print(split_path)

//Lora Version

from peft import LoraConfig, get_peft_model, TaskType

import peft



print("PEFT version:", peft.\_\_version\_\_)

print("LoRA modules imported successfully!")

//PEGASUS&#x20;

import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM



BASE_MODEL = "google/pegasus-cnn_dailymail"



tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)



model = AutoModelForSeq2SeqLM.from_pretrained(

    BASE_MODEL,

    torch_dtype=torch.float32

)



model = model.to("cuda")



print("Model loaded successfully!")

print("Model device:", next(model.parameters()).device)

print("Model dtype:", next(model.parameters()).dtype)

print("Maximum input positions:", model.config.max_position_embeddings)





\# Inspect PEGASUS attention layer names



for name, module in model.named_modules():

    if "q_proj" in name or "v_proj" in name:

        print(name)



!pip uninstall -y torchao





//PEGASUS trainable parameters

from peft import LoraConfig, get_peft_model, TaskType



lora_config = LoraConfig(

    task_type=TaskType.SEQ_2_SEQ_LM,

    r=8,

    lora_alpha=16,

    lora_dropout=0.1,

    target_modules=["q_proj", "v_proj"],

    bias="none"

)



model = get_peft_model(model, lora_config)



model.print_trainable_parameters()





from datasets import Dataset



MAX_SOURCE_LENGTH = 1024

MAX_TARGET_LENGTH = 256



train_df = df[df["split"] == "train"].copy()

val_df = df[df["split"] == "validation"].copy()

test_df = df[df["split"] == "test"].copy()



train_dataset = Dataset.from_pandas(train_df, preserve_index=False)

val_dataset = Dataset.from_pandas(val_df, preserve_index=False)

test_dataset = Dataset.from_pandas(test_df, preserve_index=False)



\#Preprocess function

def preprocess_function(examples):

    model_inputs = tokenizer(

        examples["context"],

        max_length=MAX_SOURCE_LENGTH,

        truncation=True

    )



    labels = tokenizer(

        text_target=examples["chunk_summary"],

        max_length=MAX_TARGET_LENGTH,

        truncation=True

    )



    model_inputs["labels"] = labels["input_ids"]

    return model_inputs



tokenized_train = train_dataset.map(

    preprocess_function, batched=True,

    remove_columns=train_dataset.column_names

)



tokenized_val = val_dataset.map(

    preprocess_function, batched=True,

    remove_columns=val_dataset.column_names

)



tokenized_test = test_dataset.map(

    preprocess_function, batched=True,

    remove_columns=test_dataset.column_names

)



print("Tokenization completed!")

print("Training:", len(tokenized_train))

print("Validation:", len(tokenized_val))

print("Testing:", len(tokenized_test))



\#Training Arguments



from transformers import (

    Seq2SeqTrainingArguments,

    DataCollatorForSeq2Seq,

    Seq2SeqTrainer

)



training_args = Seq2SeqTrainingArguments(

    output_dir="/content/PEGASUS_1024_250_LoRA",

    eval_strategy="epoch",

    save_strategy="epoch",



    learning_rate=2e-4,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=8,



    num_train_epochs=5,

    weight_decay=0.01,

    warmup_steps=10,



    predict_with_generate=True,

    generation_max_length=128,

    generation_num_beams=4,



    fp16=False,

    logging_steps=10,

    save_total_limit=2,



    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,



    report_to="none",

    seed=42

)



data_collator = DataCollatorForSeq2Seq(

    tokenizer=tokenizer,

    model=model,

    padding=True

)



print("Training arguments configured successfully!")



\#PEGASUS-Lora Trainer

trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_train,

    eval_dataset=tokenized_val,

    processing_class=tokenizer,

    data_collator=data_collator

)



print("PEGASUS LoRA Trainer created successfully!")

print("Training examples:", len(tokenized_train))

print("Validation examples:", len(tokenized_val))



\#Trainer&#x20;

train_result = trainer.train()



print("\nTraining completed!")

print("Training loss:", train_result.training_loss)

print("Training steps:", train_result.global_step)





\#Rouge

!pip install -q transformers datasets evaluate rouge_score bert_score summac accelerate



\#Predictions

import pandas as pd

import torch

from tqdm.auto import tqdm



\# Test contexts and reference summaries

test_contexts = test_df["context"].astype(str).tolist()

reference_summaries = test_df["chunk_summary"].astype(str).tolist()



generated_summaries = []



model.eval()



for context in tqdm(test_contexts):



    inputs = tokenizer(

        context,

        max_length=1024,

        truncation=True,

        return_tensors="pt"

    ).to("cuda")



    with torch.no_grad():

        outputs = model.generate(

            \*\*inputs,

            max_length=128,

            num_beams=4,

            early_stopping=True

        )



    summary = tokenizer.decode(

        outputs[0],

        skip_special_tokens=True

    )



    generated_summaries.append(summary)



print("Test predictions generated:", len(generated_summaries))

print("\nGenerated summary:", generated_summaries[0])

print("\nReference summary:", reference_summaries[0])



\#BERTSCORE

import importlib.metadata as md



packages = [

    "transformers",

    "huggingface-hub",

    "tokenizers",

    "peft",

    "bert-score",

    "rouge-score",

    "torch"

]



for package in packages:

    try:

        print(package, ":", md.version(package))

    except:

        print(package, ": Not installed")





\#BERTSCore Predictions

import os

import glob



print("Prediction files in current directory:")

for f in glob.glob("/content/\*\*/\*prediction\*.csv", recursive=True):

    print(f)



print("\nFiles in experiment folder:")

folder = "/content/drive/MyDrive/PEGASUS_1024_250_Finetuning/"



for f in os.listdir(folder):

    print(f)





\#SummaCConv Evaluation

import pandas as pd



\# Load the aligned evaluation dataset

input_path = (

    "/content/drive/MyDrive/PEGASUS_1024_250_Finetuning/"

    "PEGASUS_1024_250_SummaCConv_Input.csv"

)



df = pd.read_csv(input_path)



\# Prepare source documents and generated summaries

documents = df["source"].fillna("").astype(str).tolist()

summaries = df["generated_summary"].fillna("").astype(str).tolist()



print("Documents:", len(documents))

print("Generated summaries:", len(summaries))

print("First source:", documents[0][:200])

print("First generated summary:", summaries[0][:200])



assert len(documents) == 54

assert len(summaries) == 54

assert all(documents)

assert all(summaries)



print("\nReady for SummaCConv evaluation!")



Error Analysis



\# ============================================================

\# LECTURE-LEVEL SUMMACCONV EVALUATION

\# 450-50 SLIDING WINDOW DATASET

\# 31 LECTURES

\# ============================================================



!pip -q install summac transformers nltk pandas



import os

import tarfile

import pandas as pd

import numpy as np

import torch

import nltk



from transformers import AutoTokenizer

from summac.model_summac import SummaCConv



\# ---------------- CONFIGURATION ----------------



TAR_FILE = "/content/VinOVerlap450-50_FULLY_UNCOMPRESSED (1).tar"



EXTRACT_DIR = "/content/450_50_LECTURE_EVAL_EXTRACTED"



CHUNK_ANALYSIS = (

    "/content/450_50_ERROR_ANALYSIS/"

    "chunk_level_error_analysis.csv"

)



OUTPUT_DIR = "/content/450_50_LECTURE_LEVEL_ANALYSIS"



MODEL_NAME = "google/pegasus-cnn_dailymail"



os.makedirs(EXTRACT_DIR, exist_ok=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)



\# ---------------- DOWNLOAD RESOURCES ----------------



nltk.download("punkt")

nltk.download("punkt_tab")



\# ---------------- DEVICE ----------------



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)



\# ---------------- LOAD TOKENIZER ----------------



tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)



\# ---------------- EXTRACT TAR ----------------



if not os.path.exists(

    os.path.join(EXTRACT_DIR, "VinOVerlap450-50_FULLY_UNCOMPRESSED")

):

    with tarfile.open(TAR_FILE, "r") as tar:

        tar.extractall(EXTRACT_DIR)



print("Archive extracted.")



\# ---------------- LOAD LECTURE IDs ----------------



chunk_df = pd.read_csv(CHUNK_ANALYSIS)



lecture_ids = sorted(chunk_df["lecture_id"].dropna().unique())



print("Total lectures:", len(lecture_ids))



\# ---------------- INITIALIZE SUMMACCONV ----------------



summac_model = SummaCConv(

    models=["vitc"],

    bins="percentile",

    granularity="sentence",

    nli_labels="e",

    device=DEVICE,

    start_file="default",

    agg="mean"

)



\# ---------------- RECONSTRUCT TRANSCRIPT ----------------



def reconstruct_transcript(chunk_csv):



    chunks = pd.read_csv(chunk_csv)



    chunks["chunk_id"] = pd.to_numeric(

        chunks["chunk_id"], errors="coerce"

    )



    chunks = chunks.sort_values("chunk_id")



    max_position = int(chunks["token_end"].max())



    full_tokens = [None] \* max_position



    conflicts = 0



    for \_, row in chunks.iterrows():



        start = int(row["token_start"]) - 1

        end = int(row["token_end"])



        token_ids = tokenizer.encode(

            str(row["source_text"]),

            add_special_tokens=False

        )



        expected_length = end - start



        if len(token_ids) != expected_length:

            raise ValueError(

                f"Token mismatch in chunk {row['chunk_id']}: "

                f"expected {expected_length}, "

                f"got {len(token_ids)}"

            )



        for i, token in enumerate(token_ids):



            position = start + i



            if full_tokens[position] is None:

                full_tokens[position] = token



            elif full_tokens[position] != token:

                conflicts += 1



    missing = sum(token is None for token in full_tokens)



    if missing > 0:

        raise ValueError(

            f"Transcript reconstruction has {missing} missing tokens."

        )



    transcript = tokenizer.decode(

        full_tokens,

        skip_special_tokens=True,

        clean_up_tokenization_spaces=True

    )



    return transcript, conflicts





\# ---------------- EVALUATE ALL LECTURES ----------------



results = []



for index, lecture_id in enumerate(lecture_ids, start=1):



    print(f"\nProcessing lecture {index}/{len(lecture_ids)}")

    print(lecture_id)



    lecture_dir = os.path.join(

        EXTRACT_DIR,

        lecture_id

    )



    chunk_csv = os.path.join(

        lecture_dir,

        "chunk_summaries.csv"

    )



    final_summary_file = os.path.join(

        lecture_dir,

        "final_header_free_summary.txt"

    )



    if not os.path.exists(chunk_csv):

        print("Missing chunk CSV. Skipping.")

        continue



    if not os.path.exists(final_summary_file):

        print("Missing final summary. Skipping.")

        continue



    # Reconstruct complete lecture transcript

    transcript, conflicts = reconstruct_transcript(

        chunk_csv

    )



    # Load final combined lecture summary

    with open(

        final_summary_file,

        "r",

        encoding="utf-8"

    ) as f:

        final_summary = f.read().strip()



    if not transcript.strip() or not final_summary:

        print("Empty transcript or summary. Skipping.")

        continue



    # Calculate lecture-level SummaCConv

    score_result = summac_model.score(

        [transcript],

        [final_summary]

    )



    score = float(score_result["scores"][0])



    results.append({

        "lecture_id": lecture_id,

        "summacconv_score": score,

        "transcript_words": len(transcript.split()),

        "summary_words": len(final_summary.split()),

        "transcript_tokens": len(

            tokenizer.encode(

                transcript,

                add_special_tokens=False

            )

        ),

        "summary_tokens": len(

            tokenizer.encode(

                final_summary,

                add_special_tokens=False

            )

        ),

        "chunk_count": len(

            pd.read_csv(chunk_csv)

        ),

        "overlap_token_conflicts": conflicts

    })



    print("SummaCConv:", round(score, 4))

    print("Transcript words:", len(transcript.split()))

    print("Summary words:", len(final_summary.split()))



    # Save reconstructed transcript for verification

    safe_name = (

        lecture_id.split("New folder (2)/")[-1]

        .replace("/", "\_")

        .replace(" ", "\_")

    )



    with open(

        os.path.join(

            OUTPUT_DIR,

            safe_name + "\_reconstructed_transcript.txt"

        ),

        "w",

        encoding="utf-8"

    ) as f:

        f.write(transcript)





\# ---------------- SAVE RESULTS ----------------



results_df = pd.DataFrame(results)



results_path = os.path.join(

    OUTPUT_DIR,

    "lecture_level_direct_summacconv.csv"

)



results_df.to_csv(results_path, index=False)



print("\n======================================")

print("LECTURE-LEVEL SUMMACCONV RESULTS")

print("======================================")



print(results_df.to_string(index=False))



if len(results_df) > 0:



    scores = results_df["summacconv_score"]



    print("\nNumber of evaluated lectures:", len(scores))

    print("Mean:", round(scores.mean(), 4))

    print("Standard deviation:", round(scores.std(), 4))

    print("Minimum:", round(scores.min(), 4))

    print("Maximum:", round(scores.max(), 4))



    print("\nSaved:", results_path)



else:

    print("No lectures were successfully evaluated.")



\#Individual Lecture Level Extracted



import os

import pandas as pd

import hashlib



ROOT_DIR = "/content/450_50_LECTURE_EVAL_EXTRACTED"



lecture_dirs = []



for root, dirs, files in os.walk(ROOT_DIR):

    if (

        "chunk_summaries.csv" in files

        and "final_header_free_summary.txt" in files

    ):

        lecture_dirs.append(root)



print("Total lecture folders:", len(lecture_dirs))



records = []



for folder in sorted(lecture_dirs):

    csv_path = os.path.join(folder, "chunk_summaries.csv")



    with open(csv_path, "rb") as f:

        file_hash = hashlib.md5(f.read()).hexdigest()



    df = pd.read_csv(csv_path)



    records.append({

        "lecture_name": os.path.basename(folder),

        "folder_path": folder,

        "chunks": len(df),

        "csv_hash": file_hash

    })



inventory = pd.DataFrame(records)



print("\nALL LECTURE FOLDERS")

display(inventory[["lecture_name", "chunks", "folder_path"]])



print("\nPOSSIBLE DUPLICATE CSV FILES")

duplicates = inventory[

    inventory.duplicated("csv_hash", keep=False)

]



display(duplicates)



import os

import pandas as pd

import hashlib



ROOT_DIR = "/content/450_50_LECTURE_EVAL_EXTRACTED"



lecture_dirs = []



for root, dirs, files in os.walk(ROOT_DIR):

    if (

        "chunk_summaries.csv" in files

        and "final_header_free_summary.txt" in files

    ):

        lecture_dirs.append(root)



print("Total lecture folders:", len(lecture_dirs))



records = []



for folder in sorted(lecture_dirs):

    csv_path = os.path.join(folder, "chunk_summaries.csv")



    with open(csv_path, "rb") as f:

        file_hash = hashlib.md5(f.read()).hexdigest()



    df = pd.read_csv(csv_path)



    records.append({

        "lecture_name": os.path.basename(folder),

        "folder_path": folder,

        "chunks": len(df),

        "csv_hash": file_hash

    })



inventory = pd.DataFrame(records)



print("\nALL LECTURE FOLDERS")

display(inventory[["lecture_name", "chunks", "folder_path"]])



print("\nPOSSIBLE DUPLICATE CSV FILES")

duplicates = inventory[

    inventory.duplicated("csv_hash", keep=False)

]



display(duplicates)



SUMMACConv, Median, SD values



!pip install -q summac nltk



import torch

import pandas as pd

import numpy as np

import os



import nltk

nltk.download("punkt")

nltk.download("punkt_tab")



from summac.model_summac import SummaCConv



\# ==========================================

\# DEVICE

\# ==========================================



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



print("Evaluation device:", DEVICE)



\# ==========================================

\# INITIALIZE SUMMACCONV

\# ==========================================



summac_model = SummaCConv(

    models=["vitc"],

    bins="percentile",

    granularity="sentence",

    nli_labels="e",

    device=DEVICE,

    start_file="default",

    agg="mean"

)



print("SummaCConv model loaded successfully.")



\# ==========================================

\# LECTURE-LEVEL EVALUATION

\# ==========================================



results = []



for index, row in reconstructed_df.iterrows():



    lecture_id = row["lecture_id"]



    source_transcript = row["transcript"]

    candidate_summary = row["final_summary"]



    try:



        output = summac_model.score(

            [source_transcript],

            [candidate_summary]

        )



        score = float(output["scores"][0])



        results.append({

            "lecture_id": lecture_id,

            "summacconv_score": score,

            "transcript_characters": len(source_transcript),

            "summary_characters": len(candidate_summary),

            "chunk_count": row["chunk_count"]

        })



        print(

            f"{index + 1}/{len(reconstructed_df)} "

            f"| {lecture_id} "

            f"| SummaCConv: {score:.4f}"

        )



    except Exception as e:



        print(f"ERROR: {lecture_id} | {e}")





\# ==========================================

\# SAVE RESULTS

\# ==========================================



results_df = pd.DataFrame(results)



csv_path = os.path.join(

    OUTPUT_DIR,

    "450_50_Lecture_Level_SummaCConv.csv"

)



results_df.to_csv(csv_path, index=False)



\# ==========================================

\# STATISTICAL SUMMARY

\# ==========================================



scores = results_df["summacconv_score"].dropna()



statistics = pd.DataFrame({

    "Metric": [

        "Number of evaluated lectures",

        "Mean",

        "Standard deviation",

        "Minimum",

        "Maximum",

        "Median"

    ],

    "Value": [

        len(scores),

        scores.mean(),

        scores.std(),

        scores.min(),

        scores.max(),

        scores.median()

    ]

})



print("\n========== LECTURE-LEVEL SUMMACCONV RESULTS ==========")



display(results_df)

display(statistics)



statistics.to_csv(

    os.path.join(

        OUTPUT_DIR,

        "450_50_Lecture_Level_SummaCConv_Statistics.csv"

    ),

    index=False

)



\# ==========================================

\# EXPORT EXCEL

\# ==========================================



excel_path = os.path.join(

    OUTPUT_DIR,

    "450_50_Lecture_Level_SummaCConv_Results.xlsx"

)



with pd.ExcelWriter(excel_path) as writer:

    results_df.to_excel(

        writer, sheet_name="Lecture Scores", index=False

    )

    statistics.to_excel(

        writer, sheet_name="Statistics", index=False

    )



print("\nSaved evaluation files:")

print(csv_path)

print(excel_path)



print("\nSuccessfully evaluated lectures:", len(results_df))










