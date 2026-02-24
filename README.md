# Mini AI Project – Customer Churn Prediction

##  Project Overview

This project builds an end-to-end Machine Learning pipeline to predict whether a telecom customer is likely to churn (leave the service).

The system includes:
- Data preprocessing
- Feature engineering
- Model training
- Model evaluation
- Model serialization
- Interactive Flask web application

---

##  Dataset

Dataset Used: Telco Customer Churn Dataset  
Source: IBM Sample Dataset  

The dataset contains customer demographic information, account details, and service usage patterns.

Target Variable:
- Churn (Yes/No)

---

##  Technologies Used

- Python
- Pandas
- Scikit-learn
- Flask
- HTML/CSS
- Git & GitHub

---

##  Model Building

Two machine learning models were explored:

1. Logistic Regression  
2. Random Forest Classifier  

Final Model Used:
- Random Forest inside a Scikit-learn Pipeline

Why Random Forest?
- Handles non-linearity well
- Robust to overfitting
- Works effectively with mixed feature types
- Provides better generalization

---

##  Data Preprocessing

The project uses a Scikit-learn Pipeline with:

- ColumnTransformer
    - StandardScaler for numerical features
    - OneHotEncoder for categorical features

This ensures:
- No manual preprocessing during inference
- Clean production-ready workflow
- Consistent feature transformation

---

##  Model Performance

Accuracy: ~78–82%  

Evaluation Metrics Used:
- Accuracy
- Precision
- Recall
- F1-score

Observation:
The dataset is imbalanced, leading to slightly lower recall for churn class. This can be improved using class balancing techniques such as SMOTE.

---

## 🌐 Web Application

A Flask web application was built with:

- Interactive dropdown-based UI
- Real-time prediction
- Clean user interface

Users can enter customer details and receive churn prediction instantly.

---

## How to Run the Project

1. Clone the repository:

git clone https://github.com/Bhavanasukumaran/mini-ai-churn-project

2. Navigate into the folder:

cd mini-ai-churn-project

3. Create virtual environment:

python -m venv venv

4. Activate environment:

Windows:
venv\Scripts\activate

5. Install dependencies:

pip install -r requirements.txt

6. Train the model:

python train.py

7. Run the Flask app:

python app.py

8. Open in browser:

http://127.0.0.1:5000/

---

##  Project Structure

mini-ai-project/
│
├── train.py
├── app.py
├── templates/
│   └── index.html
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore

---

##  Future Improvements

- Hyperparameter tuning
- SMOTE for class imbalance
- Model deployment to cloud
- Add probability score display
- Add feature importance visualization

---

##  Author

Bhavana Sukumaran  
Mini AI Assignment Submission