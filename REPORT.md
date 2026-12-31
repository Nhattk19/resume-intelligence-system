# Resume Intelligence System

## 1. From raw resumes to structured records

**Workflow**

1. `data/raw/` → read each page → extract eight fields → `data/extracted/` → build a Qdrant index.
2. Question → classify intent → retrieve and rerank passages → answer with citations → `answers.jsonl`.
3. Compare extracted records, page rankings, and answers with reference labels → `metrics.json`.

Each resume has two representations. The **information extraction (IE) record** supports structured lookups. **Page text** lets the chatbot cite details the extractor missed.

### Dataset and reference labels

I selected 30 of 865 eligible English profiles from [candidate-matching-synthetic](https://huggingface.co/datasets/BrainResearchGroup/candidate-matching-synthetic) (MIT license). The backend, full-stack, and software engineering groups each have five junior and five mid-level candidates with one to three years of experience. Names, contact details, employers, projects, and achievements are synthetic.

The [dataset](data/README.md) contains **34 files, 30 resumes, and 45 pages** across eight templates, evenly split between one and two columns. I derived IE labels from the records used to generate the resumes and reviewed all 30 records and 35 questions. Thirty questions have cited answers. Five lack enough evidence.

### Command 1 · Read documents and extract fields

```bash
python run.py extract --input data/raw --output data/extracted
```

The parser groups images by filename and orders them by `_p1`, `_p2`, and subsequent page numbers. Kai Nguyen’s two images form one record, `Kai_Nguyen`. It checks each PDF page separately to handle mixed text and scans.

| Input | How the system reads text and coordinates |
| --- | --- |
| Text PDFs · 15 pages | PyMuPDF reads lines and bounding boxes directly to preserve the original characters. |
| Simulated scans · 16 pages | PyMuPDF renders the page at 200 DPI for OCR if text is missing, sparse over a large image, or contains too many invalid characters. |
| JPG and PNG · 14 pages | Pillow applies EXIF orientation and fills transparent areas with white before OCR. |

**OCR and reading order.** OpenCV resizes images and adjusts contrast when needed. PaddleOCR uses the PP-OCRv5 mobile detector to locate text and an English recognizer to read it. The system uses line coordinates to detect column gaps, preserve headings that span columns, and restore reading order.

**Eight fields.** Rules look for `name` in the first eight lines of page one. Regular expressions search the full resume for `email` and `phone`. Headings separate `education`, `experience`, `skills`, `projects`, and `certifications`. The extractor joins descriptions to jobs, splits skill lists, and removes duplicate skills. Missing values become `null` or `[]`.

Pydantic and [JSON Schema](resume.schema.json) validate one JSON record per resume. `data/.extracted.sources/` stores page text, page numbers, coordinates, and checksums.

<div style="page-break-after: always"></div>

## 2. From the index to a cited answer

### Command 2 · Build the search index

```bash
python run.py index --input data/extracted
```

The indexer checks each JSON record against its source data. It stores names, IE records, and page text in `catalog.json`. It splits **each page** into chunks of up to 256 tokens with a 48-token overlap to preserve context at the boundaries. Each chunk carries a resume ID, page number, and start and end character offsets.

BGE-M3 encodes each chunk as a 1,024-dimensional vector. Qdrant Local stores the vectors with source metadata, filters by resume ID, and searches by cosine similarity. The baseline index contains **79 chunks across 45 pages**.

### Command 3 · Route questions and assemble evidence

```bash
python run.py ask --questions data/questions.jsonl --output answers.jsonl
```

Each line contains an `id` and a `question`. Gemini 3.5 Flash-Lite returns the intent, names, and response language. The chatbot checks names against the catalog and resume text. It declines ambiguous requests to avoid mixing candidates.

| Intent | Example | Action |
| --- | --- | --- |
| `single_candidate` | Which technologies has Kai used? | Search only the identified resume. |
| `multi_candidate` | Who lists Java as a skill? | Search each named candidate separately, or all resumes if no names appear. |
| `comparison` | How do Kai and Maya differ? | Group evidence by candidate and require citations for each named person. |
| `job_matching` | Who fits this role best? | Read required and preferred criteria from the [job description (JD)](job_description.md). Search each criterion, interleave results, and remove duplicate chunks. |
| `out_of_domain` | What is the weather today? | Decline before retrieving any resume content. |

The baseline routed 18 questions to one candidate, 2 to multiple candidates, 12 to comparisons, and 3 to job matching. All five unanswerable questions were in scope. No question tested the out-of-domain route.

**Retrieval and reranking.** BGE-M3 encodes the question or each job criterion. Qdrant returns up to 20 chunks per resume. BGE reranker v2 M3 scores each query–chunk pair. The system keeps up to five chunks per resume for one or two candidates. For larger groups, it keeps two per resume so more candidates fit in the context.

**Evidence and citations.** The system groups adjacent lines, removes duplicate spans, and assigns evidence IDs such as `E1` and `E2`. Gemini must link each claim to evidence IDs. The system verifies the IDs, copies the exact text from the page using character offsets, and removes duplicate citations. If evidence is insufficient, it returns `answerable=false` and `citations=[]`.

Each line in `answers.jsonl` preserves the input `id` and contains `answer`, `answerable`, and `citations`. Each citation provides the `resume_id`, a one-based `page` number, and the verbatim `quote`.

<div style="page-break-after: always"></div>

## 3. Evaluation and error analysis

### Command 4 · Evaluate against the reference labels

```bash
python run.py eval --labels labels/ --output metrics.json
```

`eval` reuses a compatible index or extraction, falling back to `data/raw/` when needed. It runs retrieval and generation again to capture page rankings alongside answers. The system uses reference labels only for scoring extraction, retrieval, and answers.

### Extraction results across 30 resumes

The evaluator matches each scalar or list item one-to-one within the same resume and field. It normalizes Unicode, case, whitespace, and phone separators. A job matches only if all attributes, including its description, match. TP counts matched items, FP counts extra predictions, and FN counts missing items.

Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Micro scores use pooled counts. Macro scores average the eight field scores.

| Field | Precision | Recall | F1 | Exact field matches |
| --- | ---: | ---: | ---: | ---: |
| Name | 96.67% | 96.67% | 96.67% | 29/30 |
| Email | 100% | 100% | 100% | 30/30 |
| Phone | 100% | 100% | 100% | 30/30 |
| Education | 93.18% | 95.35% | 94.25% | 28/30 |
| Experience | 80.00% | 80.00% | 80.00% | 21/30 |
| Skills | 95.61% | 97.13% | 96.37% | 19/30 |
| Projects | 98.28% | 98.28% | 98.28% | 29/30 |
| Certifications | 95.00% | 95.00% | 95.00% | 29/30 |
| **Micro** | **94.78%** | **95.78%** | **95.28%** | |
| **Macro** | **94.84%** | **95.30%** | **95.07%** | |

The [current IE results](experiments/ie_current.json) contain 545 TP, 30 FP, and 24 FN. Only **12 of 30 resumes** matched all eight fields. **Experience had the lowest F1 at 80%**. Skills contributed 305 TP and heavily influenced micro F1. The [original combined run](metrics.json) recorded 91.53% micro F1 and supplied the RAG baseline for both experiments.

### Five failure cases

| Case | What went wrong |
| --- | --- |
| Vivian Shah · name | The extractor returned only `n Shah`, making name lookup harder. |
| Aisha Khan · experience | Reading `CI/CD` as `Cl/CD` cost a whole job match, adding one FP and one FN. |
| Alice Stone · skills | OCR read `REST APIs` as `REST APls`, causing a skill mismatch. |
| Q19 · false refusal | The two relevant pages ranked first and second, yet the chatbot declined to answer and scored 0/100. |
| Q25 · job matching | The top three results covered only half the reference pages. Four of eight citations were valid. |

<div style="page-break-after: always"></div>

## 4. Two experiments against the Gemini baseline

Baseline Recall@3 was **98.33%**, yet only **75 of 86 citations** were valid. All runs used the same 35 questions, 45 pages, BGE models, Gemini 3.5 Flash-Lite judge, and original Vietnamese JD. The English JD may change job-matching results.

- **[Experiment 1 · Qwen](experiments/01_qwen_local/benchmark.json)** used local Qwen3.5-4B Q6_K via llama.cpp for routing and generation. The index stayed fixed to measure the cost and quality of switching models.
- **[Experiment 2 · Sections](experiments/02_section_chunking/benchmark.json)** kept Gemini and split at headings to keep topics together. Long or unmarked sections used 256-token windows with 48-token overlap. The limit rose to ten chunks per resume for one or two candidates and stayed at two for larger groups.

| Metric | Gemini baseline | Exp. 1 · Qwen | Exp. 2 · Sections |
| --- | ---: | ---: | ---: |
| Indexed chunks | 79 | 79 | 232 |
| Recall@3 | 98.33% | 98.33% | 98.33% |
| MRR | 0.9833 | 0.9833 | 0.9000 |
| Answer correctness / 100 | **93.67** | 89.50 | 93.17 |
| Citation accuracy | 87.21% | 84.03% | **88.37%** |
| Valid citations / total | 75/86 | 100/119 | 76/86 |
| Questions with a valid citation | 29/30 | 30/30 | 29/30 |
| Correct refusals | 5/5 | 5/5 | 5/5 |
| Mean / P95 latency (seconds) | 19.04 / 31.05 | 12.50 / 38.58 | 18.01 / 31.30 |
| API calls for QA + judging | 71 + 30 | 0 + 30 | 70 + 30 |
| API cost including judging (USD) | 0.054698 | 0.027682 | 0.051664 |

**Scoring.** For 30 answerable questions, we rank unique resume–page pairs after reranking, before limiting evidence. Recall@3 averages the share of reference pages in the top three. MRR averages the reciprocal rank of the first relevant page, or zero for a miss. Citations must quote a reference page verbatim. Correct refusals require `answerable=false`, no citations, and no generation error.

### Judge validation

Gemini [scored](prompts/evaluation/qa_judge.txt) all 30 answers from 0 to 100, including false refusals in the mean. I agreed with the 12 judgments I reviewed per configuration. I recorded no independent scores.

Latency includes routing, waits, retries, and generation. P95 is the 34th of 35 sorted times. API costs use USD 0.30 per million input tokens and USD 2.50 per million output tokens.

**Qwen** cut API costs by 49.39% but lost 4.17 points. P95 rose 7.53 seconds. It routed 17/35 questions differently and credited Amara Okafor with Maya Chen’s achievement on Q07.

**Section splitting** added one valid citation (+1.16 percentage points). Q19 scored 90/100, but the model declined Q24. On Q27, a relevant page fell to fourth place.

**Conclusion.** Gemini with token windows scored highest. Experiment 2 changed both chunking and the evidence limit after error review, so their effects overlap. Each setup ran once on synthetic resumes and one JD. Gemini may favor its own model family.
