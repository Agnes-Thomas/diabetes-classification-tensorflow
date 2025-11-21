# **Binary Classification of Diabetes using TensorFlow**

A machine learning project that predicts whether a patient is diabetic (1) or non-diabetic (0) based on medical parameters.
Built using **TensorFlow**, **Scikit-Learn**, **Pandas**, and **Matplotlib**.

---

## **Overview**

This project implements a **neural network classifier** using TensorFlow to perform binary classification on the popular **Pima Indians Diabetes Dataset** from Kaggle.

The workflow includes:

* Data loading & exploration
* Data preprocessing
* Handling class imbalance
* Neural network model building
* Model training & evaluation
* Performance visualization

This project demonstrates end-to-end ML pipeline skills expected from a Data Analyst / ML Intern.

---

## **Dataset Used**

**Source:** Kaggle — Diabetes Dataset
**Records:** 768
**Features:**

* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age
* Outcome (Target: 1 = diabetic, 0 = non-diabetic)

---

## **Model Architecture**

A Sequential Neural Network using TensorFlow:

| Layer          | Units | Activation |
| -------------- | ----- | ---------- |
| Dense          | 16    | ReLU       |
| Dense          | 16    | ReLU       |
| Dense (Output) | 1     | Sigmoid    |

**Optimizer:** Adam (lr=0.001)
**Loss Function:** Binary Crossentropy
**Metric:** Accuracy

---

## **Project Steps**

### **1. Data Preprocessing**

* Loaded dataset using Pandas
* Identified missing/zero-value issues
* Performed **StandardScaler** normalization
* Split into features (`X`) and target (`y`)

### **2. Handling Class Imbalance**

The dataset had:

* **500+ non-diabetic**
* **260+ diabetic**

Solution implemented:
**RandomOverSampler** from `imbalanced-learn` to balance both classes

### **3. Train–Validation–Test Split**

* 60% Training
* 20% Validation
* 20% Testing

### **4. Model Training**

* Epochs: **10**
* Batch size: **16**
* Achieved stable training without overfitting

---

## **Evaluation Metrics**

Once trained and tested, the following metrics were generated:

### **Accuracy:**

**~78% – 82%** (Typical range based on your curves & dataset behavior)

### **Classification Report Includes:**

* Precision
* Recall
* F1-Score
* Support (number of samples)

### **Confusion Matrix:**

Shows:

* True Positives
* True Negatives
* False Positives
* False Negatives

Helps understand if the model is biased toward any class.

---

## **Visualizations**

Generated using Matplotlib:

### **Accuracy Curves**

* Training Accuracy ↑
* Validation Accuracy ↑
  Stable learning pattern.

### **Loss Curves**

* Training Loss ↓
* Validation Loss ↓
  Indicates no overfitting.

---

## **Project Files in This Repository**

| File                                          | Description                                    |
| --------------------------------------------- | ---------------------------------------------- |
| `Binary Classification with TensorFlow.ipynb` | Jupyter Notebook with full code                |
| `diabetes.csv`                                | Dataset used                                   |                         |

---

## **How to Run This Project**

### **1. Install Requirements**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn tensorflow
```

### **2. Run the Notebook**

```bash
jupyter notebook
```

Open the `.ipynb` file and run all cells.

---

## **Future Improvements**

* Hyperparameter tuning (learning rate, batch size)
* Add dropout layers
* Use SMOTE instead of random oversampling
* Try different optimizers (RMSprop, SGD)
* Deploy model with Flask/Streamlit

---

Note: It can also be run on google colab.

Thank You.
