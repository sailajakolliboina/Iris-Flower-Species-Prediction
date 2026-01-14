import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Iris Flower Species Prediction",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #F18F01;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .success-box {
        background-color: #C73E1D;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🌸 Iris Flower Species Prediction</h1>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; margin-bottom: 2rem;'>
    <p><strong>🎯 Project Objective:</strong> Build a machine learning model to predict Iris flower species based on measurements</p>
    <p><strong>🛠️ Technologies:</strong> Python, Streamlit, Scikit-learn, Matplotlib, Seaborn</p>
    <p><strong>📊 Dataset:</strong> Iris Flower Dataset (150 samples, 4 features, 3 species)</p>
</div>
""", unsafe_allow_html=True)

# Load and prepare data (cached for performance)
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'})
    return df, iris

@st.cache_data
def train_models():
    df, iris = load_data()
    
    # Prepare features and target
    X = df[iris.feature_names]
    y = df['species']
    
    # Split and scale data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(random_state=42),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    trained_models = {}
    results = {}
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'accuracy': accuracy,
            'predictions': y_pred,
            'model': model
        }
    
    return trained_models, results, scaler, iris, X_test, y_test

# Load data and models
df, iris = load_data()
trained_models, results, scaler, iris_data, X_test, y_test = train_models()

# Sidebar for navigation
st.sidebar.title("🧭 Navigation")
page = st.sidebar.selectbox("Choose a page:", [
    "🏠 Home", 
    "📊 Data Exploration", 
    "🤖 Model Training & Evaluation", 
    "🔮 Make Prediction",
    "📈 Model Comparison"
])

if page == "🏠 Home":
    st.markdown('<h2 class="sub-header">Welcome to Iris Classification System</h2>', unsafe_allow_html=True)
    
    # Project overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Dataset</h3>
            <p>150 samples</p>
            <p>4 features</p>
            <p>3 species</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 Models</h3>
            <p>KNN</p>
            <p>Logistic Regression</p>
            <p>SVM</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
        st.markdown(f"""
        <div class="metric-card">
            <h3>🏆 Best Model</h3>
            <p>{best_model}</p>
            <p>{results[best_model]['accuracy']*100:.1f}% accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Quick stats
    st.markdown('<h3 class="sub-header">📈 Quick Statistics</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Species Distribution:**")
        species_counts = df['species_name'].value_counts()
        for species, count in species_counts.items():
            st.write(f"• {species}: {count} samples")
    
    with col2:
        st.write("**Feature Statistics:**")
        st.write(df[iris.feature_names].describe().loc[['mean', 'std']].round(2))
    
    # Quick prediction demo
    st.markdown('<h3 class="sub-header">🔮 Quick Prediction Demo</h3>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    with col2:
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
    with col3:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
    with col4:
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.2, 0.1)
    
    if st.button("🔮 Predict Species", key="quick_predict"):
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        input_scaled = scaler.transform(input_data)
        
        best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
        model = trained_models[best_model_name]
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        confidence = max(probabilities)
        
        species_name = iris.target_names[prediction]
        
        st.markdown(f"""
        <div class="success-box">
            <h3>🌺 Predicted Species: {species_name}</h3>
            <p>Confidence: {confidence:.2%}</p>
            <p>Model: {best_model_name}</p>
        </div>
        """, unsafe_allow_html=True)

elif page == "📊 Data Exploration":
    st.markdown('<h2 class="sub-header">📊 Data Exploration & Visualization</h2>', unsafe_allow_html=True)
    
    # Dataset overview
    st.subheader("📋 Dataset Overview")
    st.write(f"**Shape:** {df.shape}")
    st.write("**First 5 rows:**")
    st.dataframe(df.head())
    
    # Missing values
    st.subheader("🔍 Data Quality")
    missing_values = df.isnull().sum()
    if missing_values.sum() == 0:
        st.success("✅ No missing values found!")
    else:
        st.warning("⚠️ Missing values detected:")
        st.write(missing_values)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌸 Species Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.countplot(data=df, x='species_name', ax=ax)
        ax.set_title('Distribution of Iris Species')
        ax.set_xlabel('Species')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("🔗 Feature Correlation")
        fig, ax = plt.subplots(figsize=(8, 6))
        correlation_matrix = df[iris.feature_names].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Matrix of Iris Features')
        plt.tight_layout()
        st.pyplot(fig)
    
    # Feature distributions
    st.subheader("📊 Feature Distributions by Species")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Feature Distribution by Species', fontsize=16)
    
    features = iris.feature_names
    for i, feature in enumerate(features):
        row, col = i // 2, i % 2
        sns.boxplot(data=df, x='species_name', y=feature, ax=axes[row, col])
        axes[row, col].set_title(f'{feature.replace(" (cm)", "")} by Species')
        axes[row, col].set_xlabel('')
        axes[row, col].set_ylabel('')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Pair plot
    st.subheader("🔗 Pair Plot")
    st.write("Relationships between all features:")
    fig = sns.pairplot(df, hue='species_name', vars=iris.feature_names)
    fig.fig.suptitle('Pair Plot of Iris Features by Species', y=1.02)
    st.pyplot(fig.fig)

elif page == "🤖 Model Training & Evaluation":
    st.markdown('<h2 class="sub-header">🤖 Model Training & Evaluation</h2>', unsafe_allow_html=True)
    
    # Model performance table
    st.subheader("📊 Model Performance")
    
    performance_data = []
    for name, result in results.items():
        performance_data.append({
            'Model': name,
            'Accuracy': f"{result['accuracy']:.4f}",
            'Accuracy %': f"{result['accuracy']*100:.2f}%"
        })
    
    performance_df = pd.DataFrame(performance_data)
    st.dataframe(performance_df)
    
    # Best model details
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    best_predictions = results[best_model_name]['predictions']
    
    st.subheader(f"🏆 Best Model: {best_model_name}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Accuracy", f"{results[best_model_name]['accuracy']*100:.2f}%")
    
    with col2:
        st.metric("Model Type", best_model_name)
    
    # Confusion Matrix
    st.subheader("🔍 Confusion Matrix")
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, best_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=iris.target_names, 
                yticklabels=iris.target_names, ax=ax)
    ax.set_title(f'Confusion Matrix - {best_model_name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    st.pyplot(fig)
    
    # Classification Report
    st.subheader("📋 Classification Report")
    report = classification_report(y_test, best_predictions, target_names=iris.target_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3))

elif page == "🔮 Make Prediction":
    st.markdown('<h2 class="sub-header">🔮 Make Prediction</h2>', unsafe_allow_html=True)
    
    st.write("Enter flower measurements to predict the species:")
    
    # Input fields
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌺 Sepal Measurements")
        sepal_length = st.number_input("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
        sepal_width = st.number_input("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
    
    with col2:
        st.subheader("🌸 Petal Measurements")
        petal_length = st.number_input("Petal Length (cm)", min_value=1.0, max_value=7.0, value=4.0, step=0.1)
        petal_width = st.number_input("Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.2, step=0.1)
    
    # Model selection
    st.subheader("🤖 Choose Model")
    model_choice = st.selectbox("Select Model:", list(trained_models.keys()))
    
    # Prediction button
    if st.button("🔮 Predict Species", type="primary"):
        # Make prediction
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        input_scaled = scaler.transform(input_data)
        
        model = trained_models[model_choice]
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        confidence = max(probabilities)
        
        species_name = iris.target_names[prediction]
        
        # Display results
        st.markdown(f"""
        <div class="success-box">
            <h2>🌺 Predicted Species: {species_name}</h2>
            <p><strong>Confidence:</strong> {confidence:.2%}</p>
            <p><strong>Model Used:</strong> {model_choice}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Probability breakdown
        st.subheader("📊 Probability Breakdown")
        prob_df = pd.DataFrame({
            'Species': iris.target_names,
            'Probability': probabilities
        })
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(prob_df['Species'], prob_df['Probability'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax.set_title('Prediction Probability by Species')
        ax.set_ylabel('Probability')
        ax.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{prob:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.dataframe(prob_df.round(4))

elif page == "📈 Model Comparison":
    st.markdown('<h2 class="sub-header">📈 Model Comparison</h2>', unsafe_allow_html=True)
    
    # Accuracy comparison
    st.subheader("🏆 Model Accuracy Comparison")
    
    model_comparison = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[model]['accuracy'] for model in results.keys()]
    })
    
    model_comparison = model_comparison.sort_values('Accuracy', ascending=False)
    
    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(model_comparison['Model'], model_comparison['Accuracy'], 
                  color=['#FFD93D', '#6BCF7F', '#4A90E2'])
    ax.set_title('Model Comparison - Accuracy Scores')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1)
    
    # Add accuracy values on bars
    for bar, acc in zip(bars, model_comparison['Accuracy']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{acc:.4f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Detailed comparison table
    st.subheader("📊 Detailed Comparison")
    
    comparison_data = []
    for name, result in results.items():
        # Get classification report for each model
        model = trained_models[name]
        predictions = result['predictions']
        report = classification_report(y_test, predictions, target_names=iris.target_names, output_dict=True)
        
        comparison_data.append({
            'Model': name,
            'Accuracy': f"{result['accuracy']:.4f}",
            'Avg Precision': f"{report['macro avg']['precision']:.4f}",
            'Avg Recall': f"{report['macro avg']['recall']:.4f}",
            'Avg F1-Score': f"{report['macro avg']['f1-score']:.4f}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df)
    
    # Best model recommendation
    best_model_name = model_comparison.iloc[0]['Model']
    best_accuracy = model_comparison.iloc[0]['Accuracy']
    
    st.markdown(f"""
    <div class="success-box">
        <h3>🏆 Recommendation</h3>
        <p><strong>Best Model:</strong> {best_model_name}</p>
        <p><strong>Accuracy:</strong> {best_accuracy:.4f} ({best_accuracy*100:.2f}%)</p>
        <p>This model achieved the highest performance on the test dataset.</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🌸 Iris Flower Species Prediction System</p>
    <p>Built with Streamlit, Scikit-learn, and Python</p>
    <p>Dataset: Iris Flower Dataset (UCI Machine Learning Repository)</p>
</div>
""", unsafe_allow_html=True)
