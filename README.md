# Steel Surface Defect Inspector

A Streamlit web app that finds and classifies surface defects on steel plates from an image, and shows where the model is looking with a Grad-CAM++ heatmap.

The model is an EfficientNet-B3 backbone (via `timm`) with a small classification head, trained on the **NEU-DET** dataset. It sorts each image into one of six defect classes:

`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`

## Features

The app has three tabs:

- **Single Image Analysis**: upload a plate image to get the predicted defect, the confidence for every class, a severity rating and the Grad-CAM++ heatmap.
- **Batch Simulation**: simulates a run of plates on a line and shows pass/fail counts and the mix of defects.
- **Model Insights**: shows how the model works and the augmentations used in training.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app: model definition, Grad-CAM++, prediction and the three tabs. |
| `best_model.pth` | Trained weights (about 46 MB). The app loads it on start. Without it, the app runs in demo mode with random weights. |
| `requirements.txt` | Python dependencies. |

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501). The app uses a GPU if PyTorch can see one, and the CPU otherwise.
