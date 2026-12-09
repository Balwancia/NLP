from data_loader import load_qasper_data
from pipeline import rag_pipeline
import time
import json

docs, qas = load_qasper_data(num_questions=50, seed=42)
pipe = rag_pipeline(docs, top_matching=5)
records = []
counter = 0

for qa in qas:

    start = time.perf_counter()
    
    question = qa["question"]
    result = pipe.run({"retriever": {"query": question}, "prompt_builder": {"question": question}})
    
    end = time.perf_counter()

    answer_time = end - start
    reply = result["llm"]["replies"][0].text

    record = {
        "question" : question,
        "reply" : reply,
        "gold_answers" : qa["gold_answers"],
        "reply_time" : answer_time,
    }

    records.append(record)

    counter += 1
    if counter % 10 == 0:
        print(f"Done with {counter} questions...")

with open("poc_predictions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
