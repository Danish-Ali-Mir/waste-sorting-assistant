<<<<<<< HEAD
# Waste Sorting Assistant

Photo -> MobileNetV2 classifier (six TrashNet classes) -> recyclable vs general-trash decision -> LLM advice -> FastAPI + Streamlit.

## Approved changes (this version)
1. **Class imbalance study:** compare class weights vs oversampling for the small general-trash class
   (plus a no-correction reference).
2. **Binary task:** predict recyclable vs general trash, derived from the six TrashNet labels
   (cardboard, glass, metal, paper, plastic = recyclable; trash = general trash).

## Setup
```bash
pip install -r requirements.txt
# LLM advice uses Ollama (free, local): install Ollama, then e.g.  ollama pull llama3.2
```
Put TrashNet in `data/trashnet/<class>/*.jpg` (folders: cardboard, glass, metal, paper, plastic, trash).

## Run the experiment (Colab GPU recommended)
```bash
python run_experiments.py               # 3 strategies x 3 seeds, then evaluates
# or step by step:
python train.py --strategy weights --seed 0
python train.py --strategy oversample --seed 0
python evaluate.py --split test
python evaluate.py --split realworld --data-dir data/real_world
```
- Splits are stratified 70/15/15 with a fixed seed, so every run uses identical train/val/test sets.
- The best epoch is chosen by validation **macro-F1**, not accuracy.
- Results are written to `results/`: `per_run_*.csv`, `summary_*.csv` (mean/std per strategy), confusion matrices.

## Metrics to report
- Six-class: accuracy, macro-F1, trash precision / recall / F1.
- Binary (recyclable vs general trash): binary accuracy, general-trash recall (`trash_recall`),
  recyclable recall (recyclables not wrongly sent to trash). `binary_accuracy_prob` uses summed
  probabilities (P(recyclable) >= 0.5) instead of the predicted label.

## Serve the best model
```bash
cp weights/<best_run>.pt weights/best_model.pt
uvicorn app.main:app --reload
streamlit run streamlit_app.py
curl -X POST localhost:8000/predict -F "file=@bottle.jpg" -F "location=Peshawar"
```
The API returns `material`, `category`, `recyclable`, `recyclable_probability`, class probabilities and advice.
Below the confidence threshold it returns no detailed advice, but still gives its best recyclable/general-trash guess.

## Config (environment variables)
`CONFIDENCE_THRESHOLD` (0.60), `LLM_PROVIDER` (ollama | template | anthropic), `OLLAMA_MODEL` (llama3.2), `OLLAMA_URL` (http://localhost:11434), `MODEL_WEIGHTS` (weights/best_model.pt), `DATA_DIR` (data/trashnet)
=======
# waste-sorting-assistant
Photo-based waste sorting assistant. A MobileNetV2 classifier trained on TrashNet predicts the material and whether the item is recyclable or general trash, then a local LLM (Ollama) gives disposal and reuse advice. Built with FastAPI and Streamlit.
>>>>>>> 54b9d484f2d2d607e8f44fb97536bf1b85c8abf1
