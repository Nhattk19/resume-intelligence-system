# How I used AI

## Tools and scope

- I used OpenAI Codex to help write code, run tests, review logs, investigate failures, and prepare documentation.
- I used AI to help create synthetic data and then reviewed the data myself.
- The default retrieval-augmented generation (RAG) chatbot calls Gemini 3.5 Flash-Lite to classify each question and generate an answer from retrieved resume excerpts.
- During evaluation, a separate Gemini 3.5 Flash-Lite call scores each answer against the [evaluation criteria](prompts/evaluation/qa_judge.txt).

## Main requests I made to Codex

- Read text-based PDFs with PyMuPDF and scanned PDFs and images with PaddleOCR. Preserve page numbers and text coordinates so I can verify the output against the original resumes.
- Extract eight fields using section headings, regular expressions, and layout rules. Validate the output with Pydantic and JSON Schema.
- Calculate precision, recall, and F1 for each field using the matching rules I proposed.
- Review my proposed RAG architecture against the assignment, explain the recommended changes, and implement the system.
- Diagnose API failures, limit retries, and save checkpoints so interrupted evaluations can resume.
- Measure retrieval with Recall@3 and MRR. Use Gemini to score answers from 0 to 100 and prepare review sheets for manual validation.
- For Experiment 1, run Qwen3.5-4B Q6_K locally with llama.cpp b9500 for intent classification and answer generation. Keep Gemini as the judge.
- For Experiment 2, split resumes at section headings. Use token windows when a section is too long or a page has no recognizable heading.
- Configure local models to prefer the GPU, test CPU fallback, and verify the devices used in the logs.
- Check the four required commands and update `eval` to reuse extracted records and indexes when the inputs and settings match.
- Consolidate the dependency files, test the system in Docker Desktop, and shorten the setup instructions.
- Translate the report, setup guide, job description, and AI disclosure into English. Check the document links and report length.

## An AI mistake I caught

- After inspecting the reference labels, Codex changed the rules for correcting OCR errors, joining text fragments, and filtering repeated names. It then reported a perfect match with the labels.
- I found that Codex had used the same data to tune and evaluate those rules. The perfect score could reflect overfitting.
- I asked Codex to restore the rules used before it inspected the labels.
- I kept the original evaluation results as the baseline in the [report](REPORT.md).

## What I checked manually

- I checked the extraction results for all eight resume fields.
- I reviewed the information extraction (IE) labels for all 30 resumes and the question-answering (QA) labels for all 35 questions.
- I reviewed every sample on the three evaluation sheets covering the Gemini baseline, the local Qwen experiment, and the section-based chunking experiment. I agreed with Gemini’s judgments on the samples I reviewed. I did not record independent numerical scores.
