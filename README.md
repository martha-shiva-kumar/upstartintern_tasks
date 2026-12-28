# UpStartInterns — AI & Generative AI Internship Projects

**Intern:** Martha Shiva Kumar | **Track:** Artificial Intelligence & Generative AI (3 Dec 2026 – 2 Jan 2027)

## Tasks

| Task | Topic | Folder |
| :--- | :--- | :--- |
| Task 02 | Structured Output (Pydantic v2 Validation + Repair Loop) | [`task02-structured-output/`](./task02-structured-output/) |
| Task 03 | Retrieval-Augmented Answers (Chunking, Embeddings, Citations & Honest Refusal) | [`task03-rag-answers/`](./task03-rag-answers/) |
| Task 04 | Capstone: Grounded Assistant | Upcoming |

## Quick Run

```bash
# Task 02
cd task02-structured-output
python3 -m pip install -r requirements.txt
python3 parser.py
python3 -m unittest -v

# Task 03
cd ../task03-rag-answers
python3 rag.py index
python3 rag.py demo
python3 -m unittest -v
```
