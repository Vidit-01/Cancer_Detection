## 🧬 Cancer Detection – Machine Learning Project

This repository implements a complete **cancer detection pipeline** using both **custom-built machine learning algorithms** and **scikit-learn models**.
The project walks through **data preprocessing**, **custom Gradient Descent implementation**, **Linear Regression modeling**, **error metric evaluations**, and a final **comparison with sklearn’s built-in models**.

It is designed for learning, experimentation, and understanding how ML models actually work under the hood.

---

## ✨ **Project Highlights**

* 📂 Clean and simple **data loading + preprocessing workflow**
* 🧠 Custom-built:

  * Gradient Descent optimizer
  * Linear Regression from scratch
* 📊 Evaluation using:

  * Mean Squared Error (MSE)
  * Root Mean Squared Error (RMSE)
  * Mean Absolute Value (MAV)
* ⚡ Comparison with scikit-learn’s regression models
* 🔍 Notebook-based experimentation for easy reproducibility

---

## 📁 **Repository Structure**

```
Cancer_Detection/
│── data/                 # Dataset (if included)
│── cancer_detection.ipynb  # Jupyter Notebook with full pipeline
│── README.md             # Project documentation
│── requirements.txt      # Dependencies
```

---

## 🛠️ **Tech Stack**

* **Python 3**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **scikit-learn**
* **Jupyter Notebook**

---

## 📥 **Installation**

Clone the repository:

```bash
git clone https://github.com/Vidit-01/Cancer_Detection.git
cd Cancer_Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook cancer_detection.ipynb
```

---

## 📊 **Workflow Overview**

### 1️⃣ **Data Loading & Preprocessing**

* Load the cancer dataset
* Handle missing values
* Normalize or scale features
* Split into train/test sets

### 2️⃣ **Custom Gradient Descent + Linear Regression**

* Implement parameter updates manually
* Compute prediction function
* Compute loss (MSE) at each iteration
* Train until convergence

### 3️⃣ **Evaluation Metrics**

The notebook compares the following:

* **MSE** – Mean Squared Error
* **RMSE** – Root Mean Squared Error
* **MAV** – Mean Absolute Value (similar to MAE)

These metrics give a clear picture of how well the model fits.

### 4️⃣ **Training With scikit-learn**

* Fit a standard LinearRegression() model
* Compare its performance with the custom implementation
* Validate correctness of custom gradient descent approach

### 5️⃣ **Comparison & Results Summary**

The final section compares:

* Convergence speed
* Loss values
* Metric scores
* Prediction quality

This helps validate your custom implementation and shows how close it comes to sklearn’s optimized version.

---

## 📈 **Results**

* Custom Linear Regression achieves performance close to sklearn's model
* Efficient gradient descent implementation validates learning flow
* Error metrics show consistent model behavior
* Demonstrates understanding of ML fundamentals

---

## 🔮 **Future Improvements**

* Try classification models (Logistic Regression, SVM, Random Forest)
* Add visualizations for training loss
* Add regularization (L1/L2)
* Use a dedicated cancer dataset (e.g., Breast Cancer Wisconsin)
* Add ROC curves & F1-score if classification is added

---

## 🤝 **Contributions**

Feel free to open issues or pull requests to extend this project.
