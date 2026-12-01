# HAM10000 Skin Lesion Classifier

CNN-based 7-class skin lesion classifier trained on the HAM10000 dataset, with a local streamlit interface for inference.

## Classes
| Code | Full name |
|---|---|
| akiec | Actinic keratoses / intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesion |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevus |
| vasc | Vascular lesion |

## Model summary
- Input: 128x128x3 RGB images, normalized [0,1]
- Architecture: 3x (Conv2D + MaxPooling2D) blocks (32→64→128 filters) → Flatten → Dense(128, relu) → Dropout(0.5) → Dense(7, softmax)
- Trained with class weights (manually boosted for `df` to 8.0 to counter near-zero recall) and targeted data augmentation (flip/rotation/brightness) on minority classes (`df`, `akiec`, `vasc`)
- EarlyStopping on val_loss (patience=10, restore_best_weights=True)
- Test set performance: accuracy 0.59, macro-F1 0.43 (see classification report below)

### Final test set classification report
```
              precision    recall  f1-score   support
       akiec       0.26      0.17      0.21        52
         bcc       0.30      0.56      0.39        94
         bkl       0.40      0.40      0.40       180
          df       0.19      0.28      0.22        29
         mel       0.31      0.71      0.43       176
          nv       0.93      0.64      0.76       983
        vasc       0.59      0.66      0.62        29
    accuracy                           0.59      1543
```

### Known limitations
- `akiec` and `df` remain the weakest classes due to severe class scarcity (86–327 training images) even after augmentation.
- `mel` precision is low (0.31) — the model over-flags melanoma, trading false positives for higher recall (0.71), which is arguably the safer failure mode for a screening tool but should be disclosed.
- This is an educational/portfolio project. **Not a validated medical diagnostic tool.**

## File structure to download and run locally
```
ham10000_deploy/
├── app.py                  # Gradio interface
├── requirements.txt        # exact package versions
├── ham10000_model.keras    # trained model (download from Google Drive after training)
└── README.md                # this file
```

## Setup instructions (local machine)

1. Create the folder above and place all 4 files in it (get `ham10000_model.keras` from your Google Drive, saved via `save_model_colab_cell.py` in Colab).
2. Create a virtual environment (recommended):
   ```
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
5. Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Notes
- Model expects standard RGB image uploads (jpg/png); preprocessing (resize to 128x128, normalize) is handled automatically in `app.py`.
- GPU is not required to run inference locally; CPU is sufficient for single-image prediction.
