# Waste Sorting Assistant

Take a photo of a household item and get back what it is made of, whether it is **recyclable or general trash**, and short advice on which bin to use, how to prepare it, and a reuse idea.

The project combines two AI components behind one API:

1. **Image classifier:** MobileNetV2 (transfer learning) trained on TrashNet to predict one of six classes: cardboard, glass, metal, paper, plastic, trash.
2. **Local LLM (Ollama):** turns the prediction into plain-language disposal and reuse advice. If the LLM is unavailable, fixed template advice is used so the app never breaks.

Built with PyTorch, FastAPI, Streamlit and Ollama. Course project for *Programming for AI*.

## How it works

```
photo -> MobileNetV2 -> material + confidence -> recyclable / general trash -> LLM advice
                                  |
                      low confidence -> "not sure" message + best recyclable/trash guess
```

- **Recyclable vs general trash** is derived from the six TrashNet labels: cardboard, glass, metal, paper and plastic are recyclable; trash is general trash.
- Below the confidence threshold (default 0.60), the app does not give detailed advice. It still returns its best recyclable/general-trash guess, because that decision is more reliable than the exact material (e.g. paper vs cardboard confusion does not change it).

## Experiment: handling the small "trash" class

TrashNet has about 137 trash images against 400 to 600 for each other class. Three strategies were compared, each trained with 3 random seeds:

| Strategy | Description |
| --- | --- |
| `none` | Plain cross-entropy (reference) |
| `weights` | Inverse-frequency class weights in the loss |
| `oversample` | Weighted sampler that draws trash images more often (with augmentation) |

Setup: stratified 70/15/15 split (fixed seed), 15 epochs, learning rate 3e-4, best epoch chosen by validation macro-F1.

### Results on the TrashNet test set (380 images, 20 of them trash; mean over 3 seeds)

| Strategy | Accuracy | Macro-F1 | Trash precision | Trash recall | Trash F1 |
| --- | --- | --- | --- | --- | --- |
| none | 0.885 | 0.879 | 0.908 | 0.783 | 0.839 |
| oversample | 0.882 | 0.871 | 0.801 | 0.817 | 0.790 |
| weights | 0.885 | 0.876 | 0.753 | 0.900 | 0.806 |

**Recyclable vs general trash:** binary accuracy 0.976 to 0.984, recyclable recall 0.981 to 0.995. A model that always answers "recyclable" would score 0.947, so binary accuracy should be read against that baseline.

**Takeaways**
- Neither correction improved overall accuracy or macro-F1.
- They shift the precision/recall trade-off for trash: class weights favours recall, no correction favours precision, oversampling sits in between and is the least stable.
- With only 20 trash test images, one image equals 5 points of recall, so most differences are within seed-to-seed noise.

Real-world photo results will be added after testing on photos taken outside the dataset.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

### Dataset

The data is not stored in this repo. Download **TrashNet** (e.g. from Kaggle) and arrange it as:

```
data/trashnet/cardboard/
data/trashnet/glass/
data/trashnet/metal/
data/trashnet/paper/
data/trashnet/plastic/
data/trashnet/trash/
```

Folder names must match exactly (lowercase).

### Ollama (free local LLM)

1. Install [Ollama](https://ollama.com) and make sure it is running.
2. Download a model, for example `ollama pull qwen2.5:3b`.
3. Check the exact name with `ollama list`. The code defaults to `qwen2.5:3b`; use another with `OLLAMA_MODEL`.

## Training and evaluation

Training is much faster on a GPU (e.g. a free Google Colab T4). Run from the project root:

```bash
python train.py --strategy weights --seed 0 --epochs 15 --lr 0.0003
python train.py --strategy oversample --seed 0 --epochs 15 --lr 0.0003
python train.py --strategy none --seed 0 --epochs 15 --lr 0.0003
python evaluate.py --split test
```

- `run_experiments.py` runs all three strategies with several seeds, then evaluates (defaults to lr 1e-3 and 10 epochs).
- `train.py` saves `weights/<strategy>_seed<n>.pt` and `results/train_<run>.json`.
- `evaluate.py` writes per-run CSVs, a mean/std summary per strategy and confusion matrices to `results/`.
- To test on your own photos, put them in `data/real_world/<class>/` and run:
  ```bash
  python evaluate.py --split realworld --data-dir data/real_world
  ```

Choose the final model by **validation** score (`best_val_macro_f1` in `results/train_<run>.json`), not by test score.

## Run the app

Copy the chosen run to the file the app loads:

```bash
copy weights\none_seed2.pt weights\best_model.pt      # Windows (replace the run name)
cp weights/none_seed2.pt weights/best_model.pt        # macOS / Linux
```

Start the API and the demo in two terminals:

```bash
uvicorn app.main:app --reload
streamlit run streamlit_app.py
```

Test the API directly:

```bash
curl -X POST localhost:8000/predict -F "file=@bottle.jpg" -F "location=Peshawar"
```

Example response fields: `material`, `confidence`, `category`, `recyclable`, `recyclable_probability`, `probabilities`, `advice` (with `bin`, `preparation`, `reuse_tip`, `note`, `source`).

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `CONFIDENCE_THRESHOLD` | `0.60` | Below this, no detailed advice is given |
| `MODEL_WEIGHTS` | `weights/best_model.pt` | Classifier weights to load |
| `LLM_PROVIDER` | `ollama` | `ollama`, `template` (no LLM), or `anthropic` (optional, paid) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model name |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server address |
| `DATA_DIR` | `data/trashnet` | Dataset folder |

## Project structure

```
app/
  labels.py        class names and recyclable / general-trash mapping
  model.py         loads MobileNetV2 and predicts
  llm_advice.py    Ollama advice with template fallback
  main.py          FastAPI service (POST /predict)
data.py            stratified splits and transforms
train.py           training with none / weights / oversample strategies
evaluate.py        six-class and recyclable-vs-trash metrics, confusion matrices
run_experiments.py trains all strategies and seeds, then evaluates
streamlit_app.py   demo page
weights/           trained model files
results/           metrics and confusion matrices
```

## Limitations

- TrashNet photos have plain backgrounds. Real-world photos (dirty, crushed, cluttered) are expected to perform worse.
- The LLM never sees the image. It relies on the classifier's label, so a wrong prediction can produce confident but wrong advice. A small 3B model can also give generic advice.
- Only six classes are supported. Batteries, electronics and hazardous waste are not handled.
- Recycling rules differ by city and country, so the advice is general guidance only.
- The trash test set is small (20 images), so trash metrics are noisy.
