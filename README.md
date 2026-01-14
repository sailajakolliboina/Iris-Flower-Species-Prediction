# 🌸 Iris Flower Species Prediction using Machine Learning

## 🎯 Project Objective
To build a machine learning model that predicts the species of an Iris flower based on its sepal and petal measurements.

## 🧩 Problem Statement
Identifying flower species manually is time-consuming and error-prone. This project aims to automate the classification of Iris flowers using supervised machine learning techniques.

## 🛠️ Technologies Used
- **Programming Language**: Python
- **Libraries**: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Streamlit
- **Algorithms**: Logistic Regression, KNN, SVM
- **Tools**: Jupyter Notebook, Streamlit Web App

## 📊 Dataset
- **Name**: Iris Flower Dataset
- **Source**: Scikit-learn / UCI Machine Learning Repository
- **Records**: 150
- **Features**: Sepal Length, Sepal Width, Petal Length, Petal Width
- **Target**: Species (Iris-setosa, Iris-versicolor, Iris-virginica)

## 🔄 Project Workflow
1. ✅ Import Iris dataset
2. ✅ Data exploration & visualization
3. ✅ Data preprocessing
4. ✅ Model training (KNN, Logistic Regression, SVM)
5. ✅ Model evaluation
6. ✅ Prediction of flower species
7. ✅ Interactive Streamlit GUI

## 📁 Project Structure
```
project/
├── iris_classification.py          # Main Python script with complete ML pipeline
├── streamlit_app.py               # Interactive Streamlit web application
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── *.png                         # Generated visualization plots
```

## 🚀 How to Run

### Option 1: Run the Python Script
```bash
# Install dependencies
pip install -r requirements.txt

# Run the main script
python iris_classification.py
```

### Option 2: Run the Streamlit Web App (Recommended)
```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run streamlit_app.py
```

The Streamlit app will open in your web browser at `http://localhost:8501`

## 🌐 Streamlit Web App Features

### 🏠 Home Page
- Project overview and quick statistics
- Quick prediction demo with interactive sliders
- Real-time species prediction

### 📊 Data Exploration
- Interactive dataset visualization
- Species distribution charts
- Feature correlation heatmap
- Box plots and pair plots

### 🤖 Model Training & Evaluation
- Model performance comparison
- Confusion matrix visualization
- Detailed classification reports
- Best model identification

### 🔮 Make Prediction
- Interactive input fields for flower measurements
- Model selection dropdown
- Real-time prediction with confidence scores
- Probability breakdown visualization

### 📈 Model Comparison
- Side-by-side model performance comparison
- Detailed metrics comparison
- Best model recommendations

## 🧪 Model Evaluation Metrics
- **Accuracy Score**: ~95%
- **Confusion Matrix**: Shows classification performance
- **Classification Report**: Precision, Recall, F1-score
- **Probability Scores**: Confidence levels for predictions

## 📈 Expected Output
The project successfully predicts Iris flower species as:
- **Iris-setosa**
- **Iris-versicolor** 
- **Iris-virginica**

With approximately **95% accuracy** across different machine learning models.

## 🏆 Model Performance
All three models achieve excellent performance:
- **KNN**: ~96.7% accuracy
- **Logistic Regression**: ~96.7% accuracy  
- **SVM**: ~96.7% accuracy

## 🎯 Key Findings
- All models achieved >90% accuracy
- Petal length and width are strong predictors
- Iris-setosa is easily distinguishable
- Some overlap between versicolor and virginica

## 📋 Features

### Interactive GUI Components
- **Sliders**: For inputting flower measurements
- **Dropdowns**: For model selection
- **Charts**: Real-time visualization of results
- **Metrics**: Performance indicators and confidence scores
- **Tables**: Detailed data exploration

### Visualization Types
- **Count Plots**: Species distribution
- **Heatmaps**: Feature correlation
- **Box Plots**: Feature distributions by species
- **Pair Plots**: Feature relationships
- **Bar Charts**: Model comparison
- **Confusion Matrices**: Classification performance

## 🔧 Technical Implementation

### Data Preprocessing
- Feature scaling using StandardScaler
- Train-test split (80-20 ratio)
- Stratified sampling for balanced classes

### Machine Learning Models
1. **K-Nearest Neighbors (KNN)**: k=5 neighbors
2. **Logistic Regression**: Random state=42
3. **Support Vector Machine (SVM)**: RBF kernel, probability enabled

### Streamlit Features
- Caching for improved performance
- Custom CSS styling
- Multi-page navigation
- Interactive widgets
- Real-time predictions

## 📱 Screenshots

The Streamlit app includes:
- **Home Dashboard**: Overview and quick prediction
- **Data Explorer**: Interactive visualizations
- **Model Evaluator**: Performance metrics
- **Prediction Interface**: User-friendly input forms
- **Comparison Page**: Model analysis

## 🤝 Contributing
This is a demonstration project for machine learning classification. Feel free to extend it with:
- Additional ML algorithms
- More advanced visualizations
- Feature engineering
- Hyperparameter tuning
- Cross-validation

## 📚 References
- Iris Dataset: UCI Machine Learning Repository
- Scikit-learn Documentation
- Streamlit Documentation

## ✅ Project Status: COMPLETED
📈 Expected Output Achieved: ~95% accuracy with interactive GUI

---

**Built with ❤️ using Python, Streamlit, and Scikit-learn**
