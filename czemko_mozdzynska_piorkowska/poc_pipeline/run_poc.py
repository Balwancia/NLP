from data_loader import load_qasper_data
from pipeline import rag_pipeline
from evaluations import max_token_f1
import time
import json

docs, qas = load_qasper_data(num_questions=50, seed=42)
pipe = rag_pipeline(docs, top_matching=5)
records = []
counter = 0

for qa in qas:

    start = time.perf_counter()
    
    question = qa["question"]
    gold_answers = qa["gold_answers"]
    result = pipe.run({"retriever": {"query": question}, "prompt_builder": {"question": question}}, include_outputs_from={"retriever"})
    
    end = time.perf_counter()

    answer_time = end - start
    reply = result["llm"]["replies"][0].text
    token_f1 = max_token_f1(reply, gold_answers)

    retrieved_docs = result["retriever"]["documents"]
    paper_hit = any(doc.meta["paper_id"] == qa["paper_id"] for doc in retrieved_docs)

    record = {
        "question" : question,
        "reply" : reply,
        "gold_answers" : gold_answers,
        "reply_time" : answer_time,
        "token_f1" : token_f1,
        "paper_hit" : paper_hit
    }

    records.append(record)

    counter += 1
    if counter % 10 == 0:
        print(f"Done with {counter} questions...")


with open("poc_predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


f1_sum = 0
reply_time_sum = 0
hit_sum = 0

for record in records:
    f1_sum += record["token_f1"]
    reply_time_sum += record["reply_time"]
    if record["paper_hit"]:
        hit_sum += 1

mean_f1 = f1_sum / len(records)
mean_reply_time = reply_time_sum / len(records)
hit_rate = hit_sum / len(records)

print(f"Mean Token F1: {mean_f1:.4f}")
print(f"Mean Reply Time: {mean_reply_time:.2f}s")
print(f"Hit Rate: {hit_rate:.4f}")