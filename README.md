# Breast Cancer Prediction using Machine Learning

## About the Project

I built this project to understand how Machine Learning works in a real-world classification problem.

The goal was to develop a model that can predict whether a breast tumor is **Benign (non-cancerous)** or **Malignant (cancerous)** based on its numerical measurements.

While building this project, I worked through the complete ML workflow, starting from data preprocessing and ending with model evaluation and prediction.

## What I Worked On

- Explored and understood the Breast Cancer Wisconsin Diagnostic Dataset.
- Cleaned the data and checked for missing values and duplicates.
- Converted diagnosis labels into numerical values.
- Split the dataset into training and testing sets.
- Applied StandardScaler for feature scaling.
- Trained and compared six different classification algorithms.
- Evaluated models using multiple performance metrics.
- Selected and saved the final model for future predictions.

## Machine Learning Algorithms

I trained and compared the following six algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Gradient Boosting

## Model Performance

Here are the test accuracy scores obtained during evaluation:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 96.49% |
| Decision Tree | 92.98% |
| Random Forest | 97.37% |
| KNN | 95.61% |
| SVM | 97.37% |
| Gradient Boosting | 96.49% |

Random Forest was selected as the final model. It achieved **97.37% accuracy** on the test dataset.

I also evaluated the models using Precision, Recall, F1-Score, Confusion Matrix and ROC-AUC.

## Technologies & Libraries

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Joblib
- Streamlit
- Jupyter Notebook

## Running the Project

Clone the repository:

```bash
git clone https://github.com/Ujjwal1402/Breast-Cancer-Prediction-ML.git
cd Breast-Cancer-Prediction-ML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## What I Learned

This project helped me get practical experience with the Machine Learning workflow. I learned how to prepare data, train multiple models, compare their performance, select a final model and use it to make predictions on new input data.

## Disclaimer

This project is created for learning and educational purposes only. Its predictions should not be used for medical diagnosis or treatment decisions.