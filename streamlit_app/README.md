# Camouflaged Animal Segmentation Streamlit App

Deploy-ready Streamlit demo for the trained YOLO segmentation model.

## Run Locally

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the model from:

```text
https://huggingface.co/datasets/vancevo/best_pt/resolve/main/stage2_best.pt
```

## Deploy To Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new Streamlit app.
3. Select this repo.
4. Set the main file path:

```text
streamlit_app/app.py
```

The model is public on Hugging Face, so no secret is required by default.

## Notes

- Image inference is the intended primary demo path.
- Video inference works, but Streamlit Cloud usually runs on CPU, so long videos can be slow.
- History is stored in `streamlit_app/outputs/history` and persists only for the current app runtime on Streamlit Cloud.
