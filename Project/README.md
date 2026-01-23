# Student Mental Health Risk Prediction

Predictive modeling of student anxiety, stress, and depression levels using survey data (1,977 responses) and multiple machine learning approaches.

## Project Overview
- Goal: identify students at risk for anxiety, stress, and depression based on academic-life responses.
- Models: Logistic Regression, Gaussian Naive Bayes, Multilayer Perceptron (MLP), plus K-Means for exploratory clustering.
- Best result: Logistic Regression achieved accuracy 0.9696 and weighted F1 0.9690 on the held-out test set.
- Assets: main notebook [CSE422_Project.ipynb](CSE422_Project.ipynb), deep learning notebooks [CSE422_Project_with_Tensorflow.ipynb](CSE422_Project_with_Tensorflow.ipynb) and [CSE422_Project_with_Pytorch.ipynb](CSE422_Project_with_Pytorch.ipynb), dataset [13.csv](13.csv), and summary report [CSE422 Project Report.pdf](CSE422%20Project%20Report.pdf).

## Dataset
- File: 13.csv (1,977 rows). Contains demographics, academic performance, and self-reported mental health indicators.
- Target label: `depression_label` (after preprocessing). Derived label columns (`anxiety_label`, `stress_label`) are dropped before modeling.
- Categorical columns are label-encoded; numerical columns are standardized for modeling.

## Methods
- Preprocessing: missing value imputation (mode for categorical, median for numeric), duplicate removal, label encoding, feature pruning of correlated/derived columns, standardization via `StandardScaler`.
- Train/test split: 80/20 stratified.
- Models trained:
  - Logistic Regression (`max_iter=5000`)
  - Gaussian Naive Bayes
  - MLPClassifier with hidden sizes (64, 32)
  - K-Means clustering for 2D PCA visualization
- Evaluation: accuracy, weighted F1, confusion matrices, ROC curves, and performance bar charts.

## Results (key numbers)
- Logistic Regression: accuracy 0.9696, weighted F1 0.9690
- Neural Network: accuracy 0.9519, weighted F1 0.9515
- Naive Bayes: accuracy 0.7367, weighted F1 0.7347
- See notebook visualizations for confusion matrices, ROC curves, and PCA cluster plots.

## Repository Structure
- CSE422_Project.ipynb — full analysis, training, and visualizations.
- CSE422_Project_with_Tensorflow.ipynb — TensorFlow/Keras implementation for experimenting with neural-network results.
- CSE422_Project_with_Pytorch.ipynb — PyTorch implementation (mirrors the TensorFlow notebook structure) for comparing training behavior and metrics.
- 13.csv — source dataset.
- CSE422 Project Report.pdf — written summary of the work.

## Quickstart
### Run locally
1) Clone or download the repository.
2) Install dependencies (Python 3.10+ recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
   Optional (only if you plan to run the deep learning notebooks locally):
   ```bash
   pip install tensorflow torch
   ```
3) Launch the notebook:
   ```bash
   jupyter notebook CSE422_Project.ipynb
   ```
   Keep `13.csv` in the project root so `pd.read_csv("13.csv")` works.

   You can also open/run:
   - [CSE422_Project_with_Tensorflow.ipynb](CSE422_Project_with_Tensorflow.ipynb)
   - [CSE422_Project_with_Pytorch.ipynb](CSE422_Project_with_Pytorch.ipynb)

### Run on Google Colab
1) Upload or open [CSE422_Project.ipynb](CSE422_Project.ipynb) in Colab.
2) Make `13.csv` available in the session (upload to `/content` or mount Drive) and set the path in the first data cell, for example:
   ```python
   # Option A: file uploaded to /content
   dataset = pd.read_csv("/content/13.csv")

   # Option B: mount Google Drive and read from it
   from google.colab import drive
   drive.mount('/content/drive')
   dataset = pd.read_csv('/content/drive/MyDrive/your_path/13.csv')
   ```
3) (If needed) install dependencies in Colab before running cells:
   ```python
   !pip install -q pandas numpy scikit-learn matplotlib seaborn
   ```

   For deep learning notebooks in Colab:
   - TensorFlow notebook: [CSE422_Project_with_Tensorflow.ipynb](CSE422_Project_with_Tensorflow.ipynb)
   - PyTorch notebook: [CSE422_Project_with_Pytorch.ipynb](CSE422_Project_with_Pytorch.ipynb)

   Both notebooks are written to work with a Drive-mounted CSV path pattern. If you keep the CSV in Drive, update the `DATA_PATH` in the notebook to your Drive location.

## Working in the Notebook
- Open [CSE422_Project.ipynb](CSE422_Project.ipynb) in VS Code, Jupyter, or Colab.
- Make sure `13.csv` is accessible from the working directory (project root locally, `/content` or mounted Drive in Colab) and that `pd.read_csv` points to that path.
- Execute cells sequentially to reproduce preprocessing, training, evaluation, and plots.

## Findings and Notes
- The problem is near-linearly separable, making Logistic Regression the top performer.
- Naive Bayes underperforms due to correlated features violating its independence assumption.
- Feature pruning (`academic_success`, `irritation_control`, and derived value columns) marginally improves generalization.

## Possible Next Steps
- Hyperparameter tuning for the MLP (layers, dropout, learning rate scheduling).
- Try tree-based models (Random Forest, Gradient Boosting, XGBoost) and compare AUC/F1.
- Add cross-validation and calibration plots; evaluate class imbalance handling if labels are skewed.
- Package the preprocessing and model into a reusable pipeline for inference.
