"""
PEGASUS hierarchical topic-based abstractive summarization
Non-overlapping configuration: 450-token chunks, 0-token overlap.

Run in Google Colab. Upload one cleaned lecture transcript (.txt).
Outputs are written to:
    nonoverlap_450_0_topic_hierarchical_outputs/
"""

# If required, run this in a separate Colab cell and restart the runtime:
# %pip install -q transformers==4.57.6 sentence-transformers keybert sentencepiece nltk

import csv
import json
import re
import zipfile
from pathlib import Path

import nltk
import torch
from google.colab import files
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT

# ---------------- CONFIGURATION ----------------
MODEL_NAME = "google/pegasus-cnn_dailymail"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 450
OVERLAP = 0                         # Non-overlapping configuration
MAX_INPUT_TOKENS = 900
CHUNK_SUMMARY_MAX_NEW_TOKENS = 350
TOPIC_SUMMARY_MAX_NEW_TOKENS = 380
GLOBAL_ABSTRACT_MAX_NEW_TOKENS = 160
TOPIC_GROUP_SIZE = 2
NUM_BEAMS = 4
SEED = 42

OUTPUT_DIR = Path("nonoverlap_450_0_topic_hierarchical_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- REPRODUCIBILITY / DEVICE ----------------
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

nltk.download("punkt", quiet=True)
try:
    nltk.download("punkt_tab", quiet=True)
except Exception:
    pass

# ---------------- UPLOAD TRANSCRIPT ----------------
uploaded = files.upload()
txt_files = [name for name in uploaded if name.lower().endswith(".txt")]
if len(txt_files) != 1:
    raise ValueError(f"Please upload exactly one cleaned .txt transcript; found {len(txt_files)}.")

transcript_file = txt_files[0]
transcript = Path(transcript_file).read_text(encoding="utf-8", errors="ignore")
transcript = re.sub(r"\s+", " ", transcript).strip()

if not transcript:
    raise ValueError("The uploaded transcript is empty.")

print(f"Transcript: {transcript_file}")
print(f"Words: {len(transcript.split())}")

# ---------------- LOAD PEGASUS ----------------
print("\nLoading PEGASUS checkpoint...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model, loading_info = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    output_loading_info=True
)

missing_keys = set(loading_info.get("missing_keys", []))
unexpected_keys = loading_info.get("unexpected_keys", [])
mismatched_keys = loading_info.get("mismatched_keys", [])

# Keep this allow-list narrow. Verify against the actual Transformers version
# and checkpoint loading report before relying on generated outputs.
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
        f"Other missing={sorted(other_missing)}, "
        f"unexpected={unexpected_keys}, mismatched={mismatched_keys}"
    )

if missing_keys & expected_missing:
    print(
        "Note: only the allow-listed positional embedding keys are missing. "
        "Confirm model behavior for the installed Transformers version."
    )

model = model.to(device).eval()

# ---------------- TOKEN-BASED NON-OVERLAPPING CHUNKING ----------------
def make_token_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    if overlap != 0:
        raise ValueError("This script is specifically configured for zero overlap.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    token_ids = tokenizer(
        text, add_special_tokens=False, truncation=False
    )["input_ids"]

    chunks = []
    for start in range(0, len(token_ids), chunk_size):
        piece = token_ids[start:start + chunk_size]
        if not piece:
            continue

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "token_start": start + 1,          # 1-based inclusive
            "token_end": start + len(piece),   # 1-based inclusive
            "token_count": len(piece),
            "source_text": tokenizer.decode(
                piece,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            ),
        })

    return chunks

chunks = make_token_chunks(transcript)
print(f"\nNumber of non-overlapping chunks: {len(chunks)}")
for chunk in chunks:
    print(
        f"Chunk {chunk['chunk_id']}: tokens "
        f"{chunk['token_start']}-{chunk['token_end']} "
        f"({chunk['token_count']} tokens)"
    )

# ---------------- SUMMARIZATION FUNCTION ----------------
def summarize(text, max_new_tokens, min_new_tokens=20):
    encoded = tokenizer(
        text,
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min(min_new_tokens, max_new_tokens // 2),
            num_beams=NUM_BEAMS,
            do_sample=False,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
        )

    return tokenizer.decode(
        output[0], skip_special_tokens=True
    ).strip()

# ---------------- CHUNK-LEVEL SUMMARIZATION ----------------
print("\nGenerating chunk-level summaries...")
for chunk in chunks:
    print(f"Summarizing chunk {chunk['chunk_id']}/{len(chunks)}...")
    chunk["chunk_summary"] = summarize(
        chunk["source_text"],
        CHUNK_SUMMARY_MAX_NEW_TOKENS,
        min_new_tokens=20,
    )

# ---------------- TOPIC LABELS AND HIERARCHICAL SUMMARIZATION ----------------
print("\nLoading sentence embedding model and KeyBERT...")
embedder = SentenceTransformer(EMBED_MODEL, device=device)
keyword_model = KeyBERT(model=embedder)

def get_topic_label(text):
    try:
        pairs = keyword_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=3,
        )
        return ", ".join(term for term, _ in pairs) if pairs else "Lecture topic"
    except Exception as exc:
        print("Keyword extraction warning:", exc)
        return "Lecture topic"

# Adjacent chunks are grouped in chronological order. This is a heuristic
# grouping strategy; it is not a ground-truth topic segmentation algorithm.
topic_groups = []
for group_index, start in enumerate(range(0, len(chunks), TOPIC_GROUP_SIZE), start=1):
    members = chunks[start:start + TOPIC_GROUP_SIZE]
    group_source = " ".join(item["source_text"] for item in members)
    group_input = "\n".join(
        f"Chunk {item['chunk_id']} summary: {item['chunk_summary']}"
        for item in members
    )

    topic_label = get_topic_label(group_source)
    topic_summary = summarize(
        group_input,
        TOPIC_SUMMARY_MAX_NEW_TOKENS,
        min_new_tokens=25,
    )

    topic_groups.append({
        "topic_id": group_index,
        "topic_label": topic_label,
        "chunk_ids": ",".join(str(item["chunk_id"]) for item in members),
        "token_start": members[0]["token_start"],
        "token_end": members[-1]["token_end"],
        "topic_summary": topic_summary,
    })

# Retain both topic labels and topic summaries in the primary hierarchical output.
topicwise_summary = "\n\n".join(
    f"Topic {item['topic_id']}: {item['topic_label']}\n"
    f"{item['topic_summary']}"
    for item in topic_groups
)

# Optional secondary abstract. It may omit details, so retain topicwise_summary
# as the primary output.
print("\nGenerating optional global abstract...")
global_abstract = summarize(
    topicwise_summary,
    GLOBAL_ABSTRACT_MAX_NEW_TOKENS,
    min_new_tokens=20,
) if topicwise_summary.strip() else ""

# ---------------- SAVE CSV / TXT / JSON OUTPUTS ----------------
with (OUTPUT_DIR / "chunking_details.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "chunk_id", "token_start", "token_end",
            "token_count", "source_text"
        ],
    )
    writer.writeheader()
    for chunk in chunks:
        writer.writerow({key: chunk[key] for key in writer.fieldnames})

with (OUTPUT_DIR / "chunk_summaries.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "chunk_id", "token_start", "token_end", "token_count",
            "source_text", "chunk_summary"
        ],
    )
    writer.writeheader()
    for chunk in chunks:
        writer.writerow({key: chunk[key] for key in writer.fieldnames})

with (OUTPUT_DIR / "topic_group_summaries.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "topic_id", "topic_label", "chunk_ids",
            "token_start", "token_end", "topic_summary"
        ],
    )
    writer.writeheader()
    writer.writerows(topic_groups)

(OUTPUT_DIR / "topic_based_hierarchical_summary.txt").write_text(
    "PRIMARY OUTPUT: TOPIC-BASED HIERARCHICAL SUMMARY\n\n"
    + topicwise_summary + "\n",
    encoding="utf-8",
)

(OUTPUT_DIR / "optional_global_abstract.txt").write_text(
    global_abstract + "\n",
    encoding="utf-8",
)

metadata = {
    "transcript_file": transcript_file,
    "model": MODEL_NAME,
    "embedding_model": EMBED_MODEL,
    "device": device,
    "torch_version": torch.__version__,
    "transformers_version": __import__("transformers").__version__,
    "transcript_token_count": len(
        tokenizer(transcript, add_special_tokens=False)["input_ids"]
    ),
    "chunk_size_tokens": CHUNK_SIZE,
    "overlap_tokens": OVERLAP,
    "chunking_strategy": "non-overlapping fixed token windows",
    "number_of_chunks": len(chunks),
    "topic_group_size_in_chunks": TOPIC_GROUP_SIZE,
    "number_of_topic_groups": len(topic_groups),
    "num_beams": NUM_BEAMS,
    "seed": SEED,
    "missing_keys": sorted(missing_keys),
    "unexpected_keys": unexpected_keys,
    "mismatched_keys": mismatched_keys,
    "note": (
        "Topic labels are KeyBERT keyword suggestions. Topic groups combine "
        "adjacent chronological chunks and are heuristic, not ground-truth topics. "
        "Inspect generated outputs for factual accuracy. The optional global "
        "abstract may omit details."
    ),
}
(OUTPUT_DIR / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

# ---------------- ZIP OUTPUTS ----------------
zip_name = "nonoverlap_450_0_topic_hierarchical_outputs.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as archive:
    for output_file in OUTPUT_DIR.iterdir():
        if output_file.is_file():
            archive.write(output_file, arcname=output_file.name)

# ---------------- DISPLAY RESULTS ----------------
print("\n================ CHUNK SUMMARIES ================")
for chunk in chunks:
    print(
        f"\nChunk {chunk['chunk_id']} "
        f"(tokens {chunk['token_start']}-{chunk['token_end']})"
    )
    print(chunk["chunk_summary"])

print("\n================ TOPIC-BASED HIERARCHICAL SUMMARY ================")
print(topicwise_summary)
print("\n================ OPTIONAL GLOBAL ABSTRACT ================")
print(global_abstract)
print("\nSaved ZIP:", zip_name)

files.download(zip_name)
