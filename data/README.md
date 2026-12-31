# Resume dataset and question answering

The evaluation dataset contains **30 English resumes, 45 pages, and 35 questions**. Each of the three roles (Backend Engineer, Full Stack Engineer, and Software Engineer) includes five junior and five mid-level candidates. Of the 18 candidates with two years of experience, nine are junior and nine are mid-level. The remaining candidates are six junior engineers with one year of experience and six mid-level engineers with three years.

## Using the dataset

- Read the original resumes from [data/raw/](raw/). Each resume ID maps to one record in [ie_gold.json](../labels/ie_gold.json). Each record follows [resume.schema.json](../resume.schema.json).
- Pass [questions.jsonl](questions.jsonl) to the chatbot. For questions about job fit, the chatbot uses the [Software Engineer job description](../job_description.md).
- Qdrant stores vectors for chunks of resume text, each tied to a single page. The file `catalog.json` stores page text and information extraction (IE) records. The chatbot reads the job description when it routes a question to `job_matching`. The `extract`, `index`, and `ask` commands do not read reference answers from [labels/](../labels/).

### Generated directories

| Path under `data/` | Contents |
| --- | --- |
| `processed/` | Page text, reading order, coordinates, and extraction method. Run `process` or add `--processed-dir data/processed` to `extract` to save these files. |
| `extracted/` | One JSON record per resume, including resumes supplied as multiple images. |
| `.extracted.sources/` | Source metadata, checksums, and page text. The `extract` command writes these alongside the output directory so the indexer can verify the source of each passage. |
| `index/` | The local Qdrant index and `catalog.json` used by `ask`. If the main index is missing or incompatible, `eval` builds or reuses a separate index under `index/evaluation/` based on the resume contents and processing settings. |

Git ignores all four directories. To recreate them after cloning the repository, follow the [run instructions](../README.md) from the project root. Include `raw/` and `questions.jsonl` in the submission. If you move `extracted/` to another machine, copy `.extracted.sources/` alongside it or build the index directly from the original resumes.

### File formats and page counts

| Input | One-page resumes | Two-page resumes | Resumes | Files | Pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text PDFs | 5 | 5 | 10 | 10 | 15 |
| Simulated scanned PDFs | 4 | 6 | 10 | 10 | 16 |
| JPG | 1 | 4 | 5 | 9 | 9 |
| PNG | 5 | 0 | 5 | 5 | 5 |
| **Total** | **15** | **15** | **30** | **34** | **45** |

### Filenames and page order

Filenames use the candidate’s full name with underscores in place of spaces. For example, [Maya_Chen.pdf](raw/Maya_Chen.pdf) has the resume ID `Maya_Chen` in both IE labels and question-answering (QA) citations.

For a resume supplied as several images, remove the page suffix to obtain the resume ID. For example, Kai Nguyen’s [first page](raw/Kai_Nguyen_p1.jpg) and [second page](raw/Kai_Nguyen_p2.jpg) share the ID `Kai_Nguyen`. The parser sorts the images by page number and produces **one JSON record per candidate**. A single image uses the filename stem as its ID and counts as page 1. PDF page numbers follow the document order, starting at 1.

## Data source and labeling conventions

I filtered the MIT-licensed [BrainResearchGroup/candidate-matching-synthetic](https://huggingface.co/datasets/BrainResearchGroup/candidate-matching-synthetic) dataset to 865 English profiles across the three roles and two seniority levels. I selected 30 profiles with one to three years of experience so the questions could compare candidates with similar experience levels.

I retained the original job titles, seniority levels, industries, years of experience, education levels, and skills. I added contact information, education details, skills, projects, and certifications where appropriate and rewrote each candidate’s work history. Names, contact details, schools, employers, projects, certifications, and performance figures are synthetic.

The resumes use eight templates, including graphical layouts. Fifteen resumes have one column and fifteen have two. The simulated PDF scans cover three image quality levels.

- **Names and contact details.** Each name contains only English letters and spaces. Each resume provides at least one contact method. Three resumes omit email (`"email": null`) and three omit a phone number (`"phone": null`).
- **Projects.** Three resumes have no projects section (`"projects": []`). Activities described as part of a job belong in `experience`.
- **Employment dates.** When both dates are available, `start_date` and `end_date` use `YYYY-MM`. Duration includes both the first and last month. Check for overlapping jobs only when both jobs have complete dates.
- **Internships.** Three of six internships list only a duration. For “Software Engineering Intern / 5 months,” the label records `"start_date": null, "end_date": null, "duration_months": 5`. Set `duration_months` only when the resume states a duration. Count those months once toward total experience.
- **Skills.** Preserve spelling from the skills section, including variants such as Postgres and PostgreSQL. Include technologies mentioned in job or project descriptions in `skills` only if the skills section also lists them.
- **Certifications.** Use an empty list for `certifications` when the resume lists none.
- **Validation.** The IE labels come from the same records used to generate the resumes. AI-assisted checks covered JSON structure, PDF text, pixel comparisons against the original renderings, and page citations. I manually reviewed the labels for all 30 resumes and 35 questions.

## Question answering

The [QA reference labels](../labels/qa_gold.jsonl) cover 30 answerable questions with 69 citations across 30 candidates and five questions with insufficient evidence. Each line in `questions.jsonl` contains only `id` and `question`. The labels add a reference answer, an answerability flag, and source citations.

The questions, answers, and [job description (JD)](../job_description.md) were originally written in English. I temporarily translated the JD into Vietnamese for ease of reading and returned it to English for submission.

For a citation to count as accurate, its `(resume_id, page)` pair must match a reference page for the question. The `quote` must appear verbatim in the extracted page text, including whitespace. The judge separately assesses whether the citation supports the answer. QA evaluation generates local review sheets. See the [manual review of 12 samples per configuration](../REPORT.md#judge-validation).

| Questions | Task |
| --- | --- |
| Q01–Q05 | Look up facts stated directly in a resume. |
| Q06–Q10 | Draw conclusions from a single resume. |
| Q11–Q14 | Combine evidence from two pages of one resume. |
| Q15–Q20 | Compare multiple candidates. |
| Q21–Q24 | Distinguish listed skills from examples of applying them. |
| Q25–Q30 | Compare candidates against the responsibilities and requirements in the JD. |
| Q31–Q35 | Recognize insufficient evidence and return `answerable=false` and `citations=[]`. |

