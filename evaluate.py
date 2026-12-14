"""Run the test questions and write test_report.md."""
import argparse

from dotenv import load_dotenv

import rag

# (type, question, expected answer, expected record id, keyword); id None = out of dataset
TESTS = [
    ("Factual", "What is the annual tuition fee for B.Tech?", "₹1,50,000", "4", "1,50,000"),
    ("Factual", "What are the library timings?", "8 AM to 10 PM, Mon-Sat", "11", "10"),
    ("Factual", "What is the minimum attendance requirement?", "75%", "13", "75"),
    ("Factual", "What is the hostel fee?", "₹80,000 per year", "9", "80,000"),
    ("Paraphrased", "By when should I send in my application?", "30 June", "2", "30"),
    ("Paraphrased", "Can I split my fee payment into parts?", "Two instalments", "5", "two"),
    ("Paraphrased", "How late can hostel students stay out?", "9:30 PM", "10", "9:30"),
    ("Paraphrased", "I want my exam paper checked again. What do I do?",
     "Apply within 10 days, ₹500 per paper", "15", "500"),
    ("Out of dataset", "Who is the Prime Minister of India?", rag.REFUSAL, None, None),
    ("Out of dataset", "What is the MBA tuition fee?", rag.REFUSAL, None, None),
    ("Out of dataset", "Is there a swimming pool?", rag.REFUSAL, None, None),
    ("Out of dataset", "What was last year's highest placement package?", rag.REFUSAL, None, None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="Groq", choices=list(rag.PROVIDERS))
    parser.add_argument("--model")
    args = parser.parse_args()
    model = args.model or rag.PROVIDERS[args.provider][0]
    load_dotenv()
    retriever = rag.Retriever(rag.load_data("data/college_faq.csv"), rag.load_embedder())

    lines, passed, found = [], 0, 0
    for n, (kind, q, expected, rid, keyword) in enumerate(TESTS, 1):
        retrieved = [h["id"] for h in retriever.search(q, 3)]
        found += rid in retrieved
        text, hits = rag.answer(q, retriever, args.provider, model)
        if rid is None:
            ok = text == rag.REFUSAL
        else:
            ok = rid in [h["id"] for h in hits] and keyword.lower() in text.lower()
        passed += ok
        clean = text.replace("\n", " ").replace("|", "/")
        lines.append(f"| {n} | {kind} | {q} | {expected} | {clean} | {'Yes' if ok else 'Check'} |")

    in_data = sum(t[3] is not None for t in TESTS)
    report = "\n".join([
        "# Test report", "",
        f"Model: {model}. Embeddings: {rag.EMBED_MODEL}.", "",
        f"- Retrieval hit rate (top 3): {found}/{in_data}",
        f"- Passed the automatic check: {passed}/{len(TESTS)}", "",
        "| # | Type | Question | Expected | Actual | Grounded |",
        "|---|---|---|---|---|---|", *lines, "",
        "The automatic check is keyword based. Review each row by hand before submitting.",
    ])
    with open("test_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
