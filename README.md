# Machine Learning Project

## Datasets:

### Part A: Numerical Data 
uploaded in the part_a_numerical

### Part B: Image Data **Flowers Recognition Dataset**  
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

### Part C: Text data **SMS Spam Collection Dataset**
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset


### Preprocessing

- Resized all images to `32x32` RGB.
- Normalized pixel values to the range `[0, 1]`.
- Removed duplicate images, leaving **4,311 images**.
- Split the data using stratified sampling:
  - Training: 3,017 images
  - Validation: 647 images
  - Testing: 647 images

### Feature Extraction

The final model uses a combination of:

- **Raw Pixels:** 3,072 features.
- **HOG:** 324 features.

**Final feature dimension:** 3,396 features per image.

### Model and Results

**Model:** Logistic Regression

The feature combinations and hyperparameters were compared using the validation set. The best validation result was achieved using Raw Pixels + HOG.

- Best `C`: `0.0001`
- Validation accuracy: **53.32%**
- Test accuracy: **48.99%**
- Test Macro F1-score: **0.49**

The test evaluation also includes a confusion matrix and per-class Precision, Recall, and F1-score.

### Installation

Install the required libraries:

```bash
pip install -r part_b_images/requirements.txt
```

### Running the Notebooks

1. Run `improved_preprocessing.ipynb` to load the prepared data splits, preprocess the images, and extract features.
2. Run `model_1.ipynb` to train and evaluate the classification model.

Make sure the dataset is placed in `part_b_images/dataset/` before running the preprocessing notebook.
