QA

For Context Selection:

from pathlib import Path



transcript_path = Path("/content/lec5 (1)\_cleaned.txt")



if transcript_path.exists():

    text = transcript_path.read_text(encoding="utf-8")

    print("Transcript loaded successfully.")

    print("Characters:", len(text))

    print("\nFirst 1,500 characters:\n")

    print(text[:1500])

else:

    print("Transcript is not at this path.")

    print("Please upload the transcript to Colab or copy it to /content.")



\#Context Selecting# Display all prepared context passages with their IDs



for item in contexts:

    print("=" \* 80)

    print(f"Context ID: {item['context_id']}")

    print(f"Word range: {item['start_word']}–{item['end_word']}")

    print(item["context"][:350])

    print()



 Passages:

text = transcript_path.read_text(encoding="utf-8")



from google.colab import files

from pathlib import Path



uploaded = files.upload()



txt_files = [

    name for name in uploaded

    if name.lower().endswith(".txt")

]



if not txt_files:

    raise ValueError("Please upload the cleaned Lecture 05 .txt transcript.")



transcript_path = Path("/content") / txt_files[0]

text = transcript_path.read_text(encoding="utf-8")



print("Transcript loaded:", transcript_path)

print("Characters:", len(text))

print("\nPreview:\n", text[:500])



# #Candidate selection



import pandas as pd

from pathlib import Path



candidate12_path = Path(

    "/content/drive/MyDrive/QA_Lecture05_Work/"

    "lecture05_qa_candidate12_20261028_103247.csv"

)



if candidate12_path.exists():

    candidate12_df = pd.read_csv(candidate12_path)



    print("File found:", candidate12_path)

    print("Number of rows:", len(candidate12_df))

    print("\nColumns:")

    print(candidate12_df.columns.tolist())



    print("\nFirst 5 rows:")

    display(candidate12_df.head())



    print("\nMissing values by column:")

    print(candidate12_df.isna().sum())

else:

    print("Candidate 12 CSV was not found at the expected path.")





\#Creating  NounPhrase Question Generation and Context based Question Selection based on SBERT, Cosine Similarity





from pathlib import Path

from datetime import datetime

import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity



\# 1. Locate the saved dataset

from google.colab import drive

drive.mount("/content/drive", force_remount=False)



input_path = Path(

    "/content/drive/MyDrive/QA_Lecture05_Work/"

    "lecture05_qa_consolidated_20261028_132013_229690.csv"

)



if not input_path.exists():

    raise FileNotFoundError(f"Saved QA dataset not found: {input_path}")



df = pd.read_csv(input_path)



required_columns = {"question", "reference_answer", "evidence_quote", "context_id"}

missing_columns = required_columns - set(df.columns)



if missing_columns:

    raise ValueError(f"Missing columns: {missing_columns}")



if len(df) != 83:

    raise ValueError(f"Expected 83 candidates, found {len(df)}")



questions = df["question"].fillna("").astype(str).tolist()



print("Dataset loaded:", len(df), "QA candidates")

print("\nLoading SBERT model...")



\# 2. Generate semantic embeddings

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")



embeddings = model.encode(

    questions,

    convert_to_numpy=True,

    normalize_embeddings=True,

    show_progress_bar=True,

    batch_size=16,

)



\# 3. Calculate pairwise cosine similarities

similarity_matrix = cosine_similarity(embeddings)



THRESHOLD = 0.85

pairs = []



for i in range(len(questions)):

    for j in range(i + 1, len(questions)):

        score = float(similarity_matrix[i, j])



        if score >= THRESHOLD:

            pairs.append({

                "question_id_1": i + 1,

                "context_id_1": df.iloc[i]["context_id"],

                "question_1": questions[i],

                "answer_1": df.iloc[i]["reference_answer"],

                "question_id_2": j + 1,

                "cosine_similarity": round(score, 4),

                "review_decision": "PENDING_MANUAL_REVIEW",

            })



review_columns = [

    "question_id_1", "context_id_1", "question_1", "answer_1",    "question_id_2", "context_id_2", "question_2", "answer_2",

    "cosine_similarity", "review_decision",



]



review_df = pd.DataFrame(pairs, columns=review_columns)



\# 4. Save a new report without overwriting existing files

output_dir = input_path.parent

timestamp = datetime.now().strftime("%Y%m%d\_%H%M%S\_%f")



review_path = output_dir / f"lecture05_sbert_duplicate_review\_{timestamp}.csv"



while review_path.exists():

    timestamp = datetime.now().strftime("%Y%m%d\_%H%M%S\_%f")

    review_path = output_dir / f"lecture05_sbert_duplicate_review\_{timestamp}.csv"



review_df.sort_values(

    "cosine_similarity", ascending=False

).to_csv(review_path, index=False, encoding="utf-8-sig")



\# 5. Display results

print("\n" + "=" \* 60)

print("SBERT SIMILARITY ANALYSIS")

print("=" \* 60)

print("QA candidates analysed:", len(df))

print("Similarity threshold:", THRESHOLD)

print("Potentially similar pairs:", len(review_df))

print("Report saved to:", review_path)



if not review_df.empty:

    print("\nTop 20 pairs for manual review:")

    print(

        review_df.sort_values(

            "cosine_similarity", ascending=False

        ).head(20).to_string(index=False)

    )

else:

    print("\nNo pairs reached the selected threshold.")



print("\nNo QA candidates were deleted or modified.")



\#Factuality verification

        from pathlib import Path

import pandas as pd

import re

from collections import Counter



folder = Path("/content/drive/MyDrive/QA_Lecture05_Work")



qa_path = folder / "lecture05_qa_final_80_pairs.csv"

transcript_path = Path("/content/lec5 (1)\_cleaned (1).txt")



qa = pd.read_csv(qa_path).fillna("")

transcript = transcript_path.read_text(

    encoding="utf-8", errors="replace"

)



def normalize(text):

    text = str(text).lower()

    text = re.sub(r"\s+", " ", text)

    return text.strip()



def content_words(text):

    stopwords = {

        "the", "a", "an", "is", "are", "was", "were", "be",

        "to", "of", "in", "on", "for", "and", "or", "that",

        "this", "it", "as", "by", "with", "what", "which",

        "how", "does", "do", "can", "may", "also", "according",

        "lecturer", "lecture", "statement", "example"

    }

    words = re.findall(r"[a-zA-Z0-9\_]+", str(text).lower())

    return {w for w in words if w not in stopwords and len(w) > 1}



normalized_transcript = normalize(transcript)



results = []



for idx, row in qa.iterrows():

    question = str(row["question"])

    answer = str(row["reference_answer"])

    evidence = str(row["evidence_quote"])



    evidence_norm = normalize(evidence)

    evidence_found = (

        bool(evidence_norm)

        and evidence_norm in normalized_transcript

    )



    answer_words = content_words(answer)

    evidence_words = content_words(evidence)



    overlap = (

        len(answer_words & evidence_words) / len(answer_words)

        if answer_words else 0.0

    )



    if not evidence.strip():

        status = "MISSING_EVIDENCE"

    elif not evidence_found:

        status = "QUOTE_NOT_FOUND"

    elif not answer.strip() or not question.strip():

        status = "MISSING_QUESTION_OR_ANSWER"

    elif overlap < 0.30:

        status = "MANUAL_SUPPORT_REVIEW"

    else:

        status = "TEXT_CHECK_PASSED_MANUAL_CHECK_STILL_REQUIRED"



    results.append({

        "question_id": idx + 1,

        "question": question,

        "reference_answer": answer,

        "evidence_quote": evidence,

        "evidence_found_in_transcript": evidence_found,

        "answer_evidence_word_overlap": round(overlap, 3),

        "factuality_screening_status": status

    })



report = pd.DataFrame(results)



output_path = folder / "lecture05_factuality_screening_report.csv"

report.to_csv(output_path, index=False)



print("Total QA pairs screened:", len(report))

print("\nScreening results:")

print(report["factuality_screening_status"].value_counts().to_string())

print("\nSaved report:", output_path)



print("\nFirst 10 records requiring attention:")

needs_review = report[

    report["factuality_screening_status"].isin([

        "MISSING_EVIDENCE",

        "QUOTE_NOT_FOUND",

        "MISSING_QUESTION_OR_ANSWER",

        "MANUAL_SUPPORT_REVIEW"

    ])

]

print(

    needs_review[

        [

            "question_id",

            "question",

            "factuality_screening_status"

        ]

    ].head(10).to_string(index=False)

)

# Answer Verification based on the summary and score is calculated

from pathlib import Path

import pandas as pd

import re



folder = Path("/content/drive/MyDrive/QA_Lecture05_Work")



audit_path = folder / "lecture05_actual_transcript_summary_comparison_audit.csv"

transcript_path = folder / "lecture05_source_extracted.txt"

summary_path = folder / "lecture05_actual_summary_extracted.txt"



df = pd.read_csv(audit_path)

transcript = transcript_path.read_text(encoding="utf-8", errors="replace")

summary = summary_path.read_text(encoding="utf-8", errors="replace")



def clean(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()



def find_passage(quote, source, window=350):

    q = clean(quote)

    s = clean(source)



    if not q:

        return "NO EVIDENCE QUOTE"



    pos = s.find(q)

    if pos >= 0:

        start = max(0, pos - window)

        end = min(len(s), pos + len(q) + window)

        return s[start:end]



    # If the exact normalized quote is absent, locate the best

    # matching source window for manual inspection.

    words = q.split()

    if not words:

        return "NO EVIDENCE QUOTE"



    best_score = 0

    best_window = ""



    source_words = s.split()

    width = max(len(words), 40)



    for i in range(0, max(1, len(source_words) - width + 1), 10):

        candidate = source_words[i:i + width]

        score = len(set(words) & set(candidate)) / len(set(words))



        if score > best_score:

            best_score = score

            best_window = " ".join(candidate)



    if best_score >= 0.4:

        return f"APPROXIMATE MATCH ({best_score:.2f}): {best_window}"



    return "NO CLEAR PASSAGE FOUND"



df["transcript_evidence_passage"] = df["evidence_quote"].apply(

    lambda q: find_passage(q, transcript)

)

df["summary_evidence_passage"] = df["evidence_quote"].apply(

    lambda q: find_passage(q, summary)

)



output_path = folder / "lecture05_evidence_passages_for_manual_review\.csv"

df.to_csv(output_path, index=False)



print("Rows prepared:", len(df))

print("Saved:", output_path)



display(df[[

    "question",

    "reference_answer",

    "evidence_quote",

    "transcript_evidence_passage",

    "summary_evidence_passage"

]].head(5))



Manually supported:



    from pathlib import Path

import pandas as pd



folder = Path("/content/drive/MyDrive/QA_Lecture05_Work")



audit_path = folder / "lecture05_actual_transcript_summary_comparison_audit.csv"

df = pd.read_csv(audit_path)



decisions = {

    0: (

        "SUPPORTED",

        "PARTIALLY_SUPPORTED",

        "Transcript explicitly states both components; summary does not clearly state the complete general form."

    ),

    1: (

        "SUPPORTED",

        "NOT_SUPPORTED",

        "Transcript explicitly states double quotes; this detail is absent from the summary."

    ),

    2: (

        "SUPPORTED",

        "SUPPORTED",

        "Both sources discuss printf and scanf."

    ),

    3: (

        "SUPPORTED",

        "PARTIALLY_SUPPORTED",

        "Transcript states the purpose directly; summary covers printf and format specifiers but not the complete explanation."

    ),

    4: (

        "SUPPORTED",

        "PARTIALLY_SUPPORTED",

        "Transcript explicitly identifies number and types of variables; summary preserves format-specifier/type information but not the number detail."

    ),

}



\# Create a separate checkpoint file; do not overwrite the audit.

review = df.iloc[:5].copy()



review["manual_transcript_decision"] = [

    decisions[i][0] for i in range(5)

]

review["manual_summary_decision"] = [

    decisions[i][1] for i in range(5)

]

review["manual_review_notes"] = [

    decisions[i][2] for i in range(5)

]



out = folder / "lecture05_manual_source_review_q1_q5.csv"

review\.to_csv(out, index=False)



print("Questions reviewed:", len(review))

print("Saved:", out)

print("\nTranscript decisions:")

print(review["manual_transcript_decision"].value_counts())

print("\nSummary decisions:")

print(review["manual_summary_decision"].value_counts())



Manual review Column:

import pandas as pd

from pathlib import Path



folder = Path("/content/drive/MyDrive/QA_Lecture05_Work")

main_path = folder / "lecture05_qa_80_pairs_review_merged.csv"



df = pd.read_csv(main_path)



print("Columns:", df.columns.tolist())



\# Identify the existing manual-review status column

status_col = next(

    (

        c for c in df.columns

        if ("manual" in c.lower() or "review" in c.lower())

        and ("status" in c.lower() or "decision" in c.lower())

    ),

    None

)



if status_col is None:

    raise ValueError(

        "Could not identify the review-status column. "

        "Check the printed column names."

    )



status = df[status_col].fillna("").astype(str).str.upper()



\# Exclude records already marked as manually reviewed

pending = df[

    \~status.str.contains("MANUAL_REVIEW_SUPPORTED")

].copy()



print("Total QA pairs:", len(df))

print("Pending QA pairs:", len(pending))



batch3 = pending.head(10).copy()



if len(batch3) == 0:

    print("No pending records found.")

else:

    output_path = folder / "lecture05_batch3_pending_review\.csv"

    batch3.to_csv(output_path, index=False)



    print("\nBatch 3 saved to:", output_path)

    display(batch3)





\# ONE-CELL: SBERT + Cosine Similarity + T5 QA Evaluation



!pip -q install sentence-transformers transformers rouge-score



import os, json, re, glob, string

import numpy as np

import pandas as pd

import torch

from collections import Counter

from sentence_transformers import SentenceTransformer

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from rouge_score import rouge_scorer



\# --------------------------------------------------

\# 1. Locate the uploaded JSON and QA model

\# --------------------------------------------------

json_candidates = [

    "/content/place ur dataset.json",

    "/content/Place ur dataset.json",

    "/content/place ur dataset.json"

]

json_candidates += glob.glob("/content/TransQA_train_corrected_v7.json",

                             recursive=True)



JSON_PATH = next((p for p in json_candidates if os.path.isfile(p)), None)

if JSON_PATH is None:

    raise FileNotFoundError(

        "/content/TransQA_train_corrected_v7.json"

    )



MODEL_PATH = "/content/final_t5_lecture_qa"

if not os.path.isdir(MODEL_PATH):

    MODEL_PATH = "google/Vanilla T5-base"

    print("Fine-tuned checkpoint not found; using google/Vanilla T5-base.")

    print("For final research results, use your trained QA checkpoint.")



with open(JSON_PATH, "r", encoding="utf-8") as f:

    records = json.load(f)



print("JSON:", JSON_PATH)

print("QA records:", len(records))

print("QA model:", MODEL_PATH)



\# --------------------------------------------------

\# 2. Extract question, context, and reference answer

\# --------------------------------------------------

rows = []

for r in records:

    text = r["input_text"]

    match = re.search(

        r"question:\s\*(.\*?)\s+context:\s\*(.\*)",

        text, flags=re.I | re.S

    )

    if not match:

        print("Skipping unrecognized record:", r.get("id"))

        continue



    rows.append({

        "id": r.get("id", ""),

        "lecture_id": r.get("lecture_id", ""),

        "chunk_id": str(r.get("chunk_id", "")),

        "question": match.group(1).strip(),

        "original_context": match.group(2).strip(),

        "reference": r["target_text"].strip()

    })



df = pd.DataFrame(rows)

if df.empty:

    raise ValueError("No valid question-context-answer records found.")



\# Use unique chunk contexts as the retrieval pool.

\# The uploaded JSON is the pool here, not the full lecture transcripts.

passages = (

    df[["lecture_id", "chunk_id", "original_context"]]

    .drop_duplicates()

    .reset_index(drop=True)

)

print("Unique context passages:", len(passages))



\# --------------------------------------------------

\# 3. SBERT embeddings and cosine-similarity retrieval

\# --------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

sbert = SentenceTransformer(

    "sentence-transformers/all-MiniLM-L6-v2", device=device

)



passage_embeddings = sbert.encode(

    passages["original_context"].tolist(),

    convert_to_numpy=True,

    normalize_embeddings=True,

    show_progress_bar=True

)

question_embeddings = sbert.encode(

    df["question"].tolist(),

    convert_to_numpy=True,

    normalize_embeddings=True,

    show_progress_bar=True

)



selected_contexts, similarities = [], []



for i, row in df.iterrows():

    # Restrict retrieval to the lecture associated with this evaluation item.

    candidate_idx = np.where(

        passages["lecture_id"].values == row["lecture_id"]

    )[0]



    if len(candidate_idx) == 0:

        candidate_idx = np.arange(len(passages))



    scores = passage_embeddings[candidate_idx] @ question_embeddings[i]

    order = np.argsort(scores)[::-1]



    # Retrieve the top 2 distinct chunk contexts.

    top_idx = candidate_idx[order[:min(2, len(order))]]

    selected_contexts.append(

        "\n".join(passages.iloc[j]["original_context"] for j in top_idx)

    )

    similarities.append(float(scores[order[0]]))



df["retrieval_cosine_similarity"] = similarities

df["retrieved_context"] = selected_contexts



\# --------------------------------------------------

\# 4. Generate answers using the QA model

\# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

model.to(device)

model.eval()



predictions = []

for i, row in df.iterrows():

    prompt = (

        "question: " + row["question"]

        + " context: " + row["retrieved_context"]

    )

    inputs = tokenizer(

        prompt, return_tensors="pt",

        truncation=True, max_length=512

    ).to(device)



    with torch.no_grad():

        output = model.generate(

            \*\*inputs, max_new_tokens=100, num_beams=4

        )



    predictions.append(

        tokenizer.decode(output[0], skip_special_tokens=True).strip()

    )



    if (i + 1) % 10 == 0 or i + 1 == len(df):

        print(f"Generated answers: {i+1}/{len(df)}")



df["predicted_answer"] = predictions



\# --------------------------------------------------

\# 5. Calculate EM, Precision, Recall, F1, and ROUGE-L

\# --------------------------------------------------

def normalize_answer(s):

    s = s.lower()

    s = "".join(ch for ch in s if ch not in string.punctuation)

    s = re.sub(r"\b(a|an|the)\b", " ", s)

    return " ".join(s.split())



def token_scores(prediction, reference):

    p = normalize_answer(prediction).split()

    r = normalize_answer(reference).split()

    common = Counter(p) & Counter(r)

    overlap = sum(common.values())



    precision = overlap / len(p) if p else 0.0

    recall = overlap / len(r) if r else 0.0

    f1 = (

        2 \* precision \* recall / (precision + recall)

        if precision + recall else 0.0

    )

    em = float(" ".join(p) == " ".join(r))

    return em, precision, recall, f1



rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

scores = [

    token_scores(p, r)

    for p, r in zip(df["predicted_answer"], df["reference"])

]

df["EM"] = [x[0] for x in scores]

df["Precision"] = [x[1] for x in scores]

df["Recall"] = [x[2] for x in scores]

df["F1"] = [x[3] for x in scores]

df["ROUGE_L"] = [

    rouge.score(ref, pred)["rougeL"].fmeasure

    for pred, ref in zip(df["predicted_answer"], df["reference"])

]



metric_cols = ["EM", "Precision", "Recall", "F1", "ROUGE_L"]

results = (df[metric_cols].mean() \* 100).round(2)



print("\n========== QA-CONTEXT EVALUATION ==========")

print("Number of evaluated questions:", len(df))

print("Metrics are percentages.")

print(results.to_string())



\# --------------------------------------------------

\# 6. Save predictions and summary

\# --------------------------------------------------

output_dir = "/content/QA_Context_Evaluation"

os.makedirs(output_dir, exist_ok=True)



pred_path = os.path.join(output_dir, "qa_context_predictions.csv")

metric_path = os.path.join(output_dir, "qa_context_metrics.csv")



df.to_csv(pred_path, index=False)

results.rename("Score_Percent").to_csv(metric_path)



print("\nSaved predictions:", pred_path)

print("Saved metrics:", metric_path)

print("\nSample predictions:")

display(df[[

    "id", "question", "retrieval_cosine_similarity",

    "predicted_answer", "reference", "EM", "F1"

]].head(10))



\#train



from transformers import (

    Seq2SeqTrainer,

    Seq2SeqTrainingArguments

)



OUTPUT_DIR = (

    "/content/drive/MyDrive/QA_Research_Backup/"

    "T5_QA_evaluation/fine_tuned_t5_qa"

)



os.makedirs(OUTPUT_DIR, exist_ok=True)



training_args = Seq2SeqTrainingArguments(

    output_dir=OUTPUT_DIR,



    eval_strategy="epoch",

    save_strategy="epoch",



    learning_rate=3e-5,

    per_device_train_batch_size=4,

    per_device_eval_batch_size=4,



    num_train_epochs=10,



    weight_decay=0.01,

    predict_with_generate=True,



    generation_max_length=64,

    generation_num_beams=4,



    logging_steps=10,



    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,



    save_total_limit=2,



    fp16=torch.cuda.is_available(),



    report_to="none"

)



trainer = Seq2SeqTrainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_train,

    eval_dataset=tokenized_val,

    processing_class=tokenizer,

    data_collator=data_collator

)



trainer.train()





Rouge, BERTSCore Calculation:





 import os

import json

import torch

import pandas as pd



from transformers import (

    AutoTokenizer,

    AutoModelForSeq2SeqLM

)

from tqdm.auto import tqdm



MODEL_DIR = (

    "/content/drive/MyDrive/QA_Research_Backup/"

    "T5_QA_evaluation/t5_regularized_best"

)



TEST_PATH = (

    "/content/drive/MyDrive/QA_Research_Backup/"

    "backup_20261028_221754/"

    "Vintranqatest_t5fixed1 (1).json"

)



OUTPUT_DIR = (

    "/content/drive/MyDrive/QA_Research_Backup/"

    "T5_QA_evaluation/regularized_test"

)



os.makedirs(OUTPUT_DIR, exist_ok=True)



tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)



device = torch.device(

    "cuda" if torch.cuda.is_available() else "cpu"

)



model.to(device)

model.eval()



with open(TEST_PATH, "r", encoding="utf-8") as f:

    test_data = json.load(f)



predictions = []



for item in tqdm(test_data):



    inputs = tokenizer(

        item["input_text"],

        return_tensors="pt",

        max_length=512,

        truncation=True

    ).to(device)



    with torch.no_grad():

        outputs = model.generate(

            \*\*inputs,

            max_new_tokens=64,

            num_beams=4,

            early_stopping=True

        )



    answer = tokenizer.decode(

        outputs[0],

        skip_special_tokens=True

    )



    predictions.append(answer)



results = pd.DataFrame({

    "id": [x["id"] for x in test_data],

    "lecture_id": [x["lecture_id"] for x in test_data],

    "question": [

        x["input_text"].split(" context: ")[0].replace(

            "question: ", ""

        )

        for x in test_data

    ],

    "reference_answer": [

        x["target_text"] for x in test_data

    ],

    "predicted_answer": predictions

})



csv_path = os.path.join(

    OUTPUT_DIR,

    "t5_regularized_test_predictions.csv"

)



results.to_csv(csv_path, index=False)



print("Test questions:", len(results))

print("Non-empty predictions:",

      sum(bool(x.strip()) for x in predictions))

print("Saved:", csv_path)



display(results.head(15))





import pandas as pd

import numpy as np

import re

import string

import evaluate



CSV_PATH = (

    "/content/drive/MyDrive/QA_Research_Backup/"

    "T5_QA_evaluation/regularized_test/"

    "t5_regularized_test_predictions.csv"

)



df = pd.read_csv(CSV_PATH)



predictions = df["predicted_answer"].fillna("").astype(str).tolist()

references = df["reference_answer"].fillna("").astype(str).tolist()



\# Exact Match and token-level F1

def normalize_answer(text):

    text = text.lower()

    text = "".join(

        ch for ch in text if ch not in string.punctuation

    )

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    return " ".join(text.split())



def calculate_em(pred, ref):

    return float(normalize_answer(pred) == normalize_answer(ref))



def calculate_f1(pred, ref):

    pred_tokens = normalize_answer(pred).split()

    ref_tokens = normalize_answer(ref).split()



    if not pred_tokens or not ref_tokens:

        return float(pred_tokens == ref_tokens)



    common = {}

    for token in pred_tokens:

        common[token] = common.get(token, 0) + 1



    overlap = 0

    for token in ref_tokens:

        if common.get(token, 0) > 0:

            overlap += 1

            common[token] -= 1



    if overlap == 0:

        return 0.0



    precision = overlap / len(pred_tokens)

    recall = overlap / len(ref_tokens)



    return 2 \* precision \* recall / (precision + recall)



em = np.mean([

    calculate_em(p, r) for p, r in zip(predictions, references)

])



f1 = np.mean([

    calculate_f1(p, r) for p, r in zip(predictions, references)

])



\# ROUGE

rouge = evaluate.load("rouge")



rouge_results = rouge.compute(

    predictions=predictions,

    references=references

)



\# BERTScore

bertscore = evaluate.load("bertscore")



bert_results = bertscore.compute(

    predictions=predictions,

    references=references,

    lang="en",

    batch_size=8

)



print("\n===== T5 REGULARIZED QA RESULTS =====")

print(f"Test questions: {len(df)}")

print(f"Exact Match: {em:.4f}")

print(f"Token Precision/Recall F1: {f1:.4f}")



for key, value in rouge_results.items():

    print(f"{key}: {value:.4f}")



print(f"BERTScore Precision: {np.mean(bert_results['precision']):.4f}")

print(f"BERTScore Recall: {np.mean(bert_results['recall']):.4f}")

print(f"BERTScore F1: {np.mean(bert_results['f1']):.4f}"),



\#Error Analysis code



import pandas as pd

import re

import string

from collections import Counter



\# =====================================================

\# 1. CONFIGURATION

\# =====================================================



INPUT_FILE = "/content/SummaryQA_450_50_Top3_Test_Predictions.csv"



OUTPUT_DETAIL = "/content/Lec09_Quantitative_Error_Analysis.csv"

OUTPUT_SUMMARY = "/content/Lec09_Error_Category_Summary.csv"



LECTURE_ID = "lec09"



\# =====================================================

\# 2. LOAD DATA

\# =====================================================



df = pd.read_csv(INPUT_FILE)



\# Expected columns:

\# lecture_id, question, reference_answer, predicted_answer



required_columns = [

    "lecture_id",

    "question",

    "reference_answer",

    "predicted_answer"

]



missing = [c for c in required_columns if c not in df.columns]



if missing:

    raise ValueError(f"Missing columns: {missing}")



\# Filter Lec09

df = df[

    df["lecture_id"].astype(str).str.lower().str.strip()

    == LECTURE_ID

].copy()



df = df.reset_index(drop=True)



print("Lec09 QA records:", len(df))



if len(df) == 0:

    raise ValueError("No Lec09 records found. Check lecture_id values.")



\# =====================================================

\# 3. TEXT NORMALIZATION

\# =====================================================



def normalize_answer(text):

    text = str(text).lower()

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    text = " ".join(text.split())

    return text



\# =====================================================

\# 4. EXACT MATCH

\# =====================================================



df["normalized_reference"] = df["reference_answer"].apply(

    normalize_answer

)



df["normalized_prediction"] = df["predicted_answer"].apply(

    normalize_answer

)



df["exact_match"] = (

    df["normalized_reference"] == df["normalized_prediction"]

).astype(int)



\# =====================================================

\# 5. TOKEN PRECISION, RECALL AND F1

\# =====================================================



def calculate_token_metrics(reference, prediction):



    ref_tokens = normalize_answer(reference).split()

    pred_tokens = normalize_answer(prediction).split()



    ref_counter = Counter(ref_tokens)

    pred_counter = Counter(pred_tokens)



    common = sum((ref_counter & pred_counter).values())



    precision = (

        common / len(pred_tokens) if len(pred_tokens) > 0 else 0

    )



    recall = (

        common / len(ref_tokens) if len(ref_tokens) > 0 else 0

    )



    f1 = (

        2 \* precision \* recall / (precision + recall)

        if precision + recall > 0 else 0

    )



    return precision, recall, f1





metrics = df.apply(

    lambda row: calculate_token_metrics(

        row["reference_answer"],

        row["predicted_answer"]

    ),

    axis=1

)



df[["token_precision", "token_recall", "token_f1"]] = pd.DataFrame(

    metrics.tolist(), index=df.index

)



\# =====================================================

\# 6. AUTOMATIC ERROR FLAGS

\# =====================================================



df["answer_status"] = df["exact_match"].map({

    1: "Exact match",

    0: "Non-exact match"

})



\# Repeated prediction flag

df["repeated_prediction"] = (

    df["normalized_prediction"].duplicated(keep=False)

)



\# Priority for manual review

df["review_priority"] = df.apply(

    lambda row:

        "High" if (

            row["exact_match"] == 0

            and (

                row["token_f1"] < 0.25

                or row["repeated_prediction"]

            )

        )

        else (

            "Medium" if row["exact_match"] == 0

            else "Low"

        ),

    axis=1

)



\# =====================================================

\# 7. MANUAL ERROR CATEGORY ANNOTATION

\# =====================================================



\# Categories based on your Lec09 error observations.

\# These are NOT automatically assigned by the code.



categories = [

    "Question-answer mismatch",

    "Information omission",

    "Incomplete answer",

    "Contextual mismatch",

    "No error / Acceptable paraphrase",

    "Other"

]



\# Initially leave the category blank for manual annotation.

df["error_category"] = ""



\# Add annotation columns

df["factual_correct"] = ""

df["answer_complete"] = ""

df["supported_by_summary"] = ""

df["hallucination"] = ""

df["annotator_comments"] = ""



\# =====================================================

\# 8. OVERALL QUANTITATIVE METRICS

\# =====================================================



total = len(df)



exact_count = int(df["exact_match"].sum())

non_exact_count = total - exact_count



overall_results = pd.DataFrame([{

    "Lecture": LECTURE_ID,

    "Total_QA_Pairs": total,

    "Exact_Matches": exact_count,

    "Non_Exact_Matches": non_exact_count,

    "Normalized_EM_Percentage": round(

        exact_count / total \* 100, 2

    ),

    "Non_Exact_Percentage": round(

        non_exact_count / total \* 100, 2

    ),

    "Macro_Token_Precision": round(

        df["token_precision"].mean(), 4

    ),

    "Macro_Token_Recall": round(

        df["token_recall"].mean(), 4

    ),

    "Macro_Token_F1": round(

        df["token_f1"].mean(), 4

    ),

    "High_Priority_Reviews": int(

        (df["review_priority"] == "High").sum()

    )

}])



print("\n========== OVERALL QA EVALUATION ==========")

print(overall_results.to_string(index=False))



\# =====================================================

\# 9. SAVE DETAILED ANNOTATION FILE

\# =====================================================



df.to_csv(OUTPUT_DETAIL, index=False)



print("\nDetailed annotation file saved:", OUTPUT_DETAIL)



\# =====================================================

\# 10. CATEGORY-WISE QUANTITATIVE ANALYSIS

\# =====================================================



\# Run this section AFTER filling error_category

\# in the detailed annotation CSV.



annotated = pd.read_csv(OUTPUT_DETAIL)



category_counts = (

    annotated[

        annotated["error_category"].fillna("").str.strip() != ""

    ]["error_category"]

    .value_counts()

    .rename_axis("Error_Category")

    .reset_index(name="Count")

)



category_total = category_counts["Count"].sum()



if category_total > 0:

    category_counts["Percentage"] = (

        category_counts["Count"] / category_total \* 100

    ).round(2)

else:

    category_counts["Percentage"] = []



category_counts.to_csv(OUTPUT_SUMMARY, index=False)



print("\n========== ERROR CATEGORY DISTRIBUTION ==========")

print(category_counts.to_string(index=False))



print("\nCategory summary saved:", OUTPUT_SUMMARY)






















