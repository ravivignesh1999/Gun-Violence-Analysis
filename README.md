# Gun Violence NLP Pipeline
MSML641 Homework 5 \
**Author** - Ravi Vignesh LNU (UID 121322302)

## Folder Structure
- `data/`: raw input and everything produced by the pipeline  
  - `data/raw/`: input articles by outlet  
  - `data/processed/`: resolved text 
  - `data/contexts/`: victim/shooter sentences + an aggregated CSV  
  - `data/descriptions/`: extracted phrases  
  - `data/clusters/`: embeddings, cluster assignments, summaries, plots  
  - `data/analysis/`: frequency tables, chi-squared results, heatmaps  
- `src/`: scripts for each task  
- `run_pipeline.py`: runs Tasks 1–6 in order

## Quickstart (Docker, GPU)
1) Build the image (CUDA 12.1 base, installs PyTorch/spaCy/etc.):
   ```bash
   docker build -t gv-nlp .
   ```
2) Run the full pipeline (mount repo for outputs; add `--gpus all` if you want GPU):
   ```bash
   docker run --rm -it -v ${PWD}:/app --gpus all gv-nlp python run_pipeline.py
   ```

## Running locally
```bash
python -m venv .venv && source .venv/bin/activate  # or use Conda
pip install -r requirements.txt
python run_pipeline.py
```

Run tasks individually if you’re iterating:
- Task 1: `python -m src.coref_extraction`
- Task 2: `python -m src.description_extraction`
- Task 3: `python -m src.clustering`
- Task 4: `python cluster_evaluation.py`
- Task 5: `python -m src.outlet_analysis`
- Task 6: `python -m src.statistics_tests`
