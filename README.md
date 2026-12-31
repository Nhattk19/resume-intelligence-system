# Resume Intelligence System

## 1. Clone the repository and install dependencies

Install Git and 64-bit Python 3.11. Open PowerShell in the folder where you want to save the project.

```powershell
git clone https://github.com/Nhattk19/resume-intelligence-system.git
Set-Location resume-intelligence-system
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python install.py
Copy-Item .env.example .env
notepad .env
```

Set `GEMINI_API_KEY` in `.env`, save the file, and close the editor. Stay online for the first download of BGE-M3 and BGE reranker v2 M3 (about 1.17 GB total). The repository includes the PP-OCRv5 models.

## 2. Run the four required commands

Back up the [original results](metrics.json) before running the evaluation. For 35 questions, the estimated Gemini 3.5 Flash-Lite API cost is **$0.034** for `ask` and **$0.055** for `eval`, including judging.

```powershell
Copy-Item metrics.json metrics_original.json
python run.py extract --input data/raw --output data/extracted
python run.py index --input data/extracted
python run.py ask --questions data/questions.jsonl --output answers.jsonl
python run.py eval --labels labels/ --output metrics.json
```

## 3. Run the two experiments (optional)

On Windows x64, run the following commands after `eval` finishes. Allow an additional 3.53 GB for Qwen3.5-4B Q6_K. Both experiments use the new baseline and overwrite their previous results.

```powershell
python -m src.chatbot.setup_llama
python experiments/01_qwen_local/run_experiment.py
python experiments/02_section_chunking/run_experiment.py
```

[Report](REPORT.md) · [Experiment 1 results](experiments/01_qwen_local/benchmark.json) · [Experiment 2 results](experiments/02_section_chunking/benchmark.json)
