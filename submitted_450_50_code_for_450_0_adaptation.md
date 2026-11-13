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
