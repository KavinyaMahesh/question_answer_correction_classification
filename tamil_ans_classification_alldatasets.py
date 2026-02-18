import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# Define a list of dataset paths
dataset_paths = [
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\questionanswer.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\question_answer.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\answer.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\answer_answerkey.xlsx"
]

# Define a list of dataset names corresponding to the paths
dataset_names = ['questionanswer', 'question_answer', 'answer', 'answer_answerkey']

# Define classifiers with default hyperparameters for multi-class classification
classifiers = {
    'Perceptron': Perceptron(),
    'MLP': MLPClassifier(),
    'SVM': SVC(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Naive Bayes': GaussianNB(),
    'KNN': KNeighborsClassifier()
}

# Define hyperparameter grids for Perceptron, MLP, and KNN
perceptron_param_grid = {
    'alpha': np.linspace(0.0001, 0.01, 100),
    'max_iter': np.arange(100, 1000, 100),
    'penalty': [None, 'l1', 'l2', 'elasticnet']
}

mlp_param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 100)],
    'activation': ['logistic', 'relu'],
    'solver': ['sgd', 'adam'],
    'learning_rate_init': np.linspace(0.001, 0.01, 10)
}

knn_param_grid = {
    'n_neighbors': range(1, 20),  # Adjust range as needed
    'weights': ['uniform', 'distance'],
    'p': [1, 2]  # Manhattan (p=1) or Euclidean (p=2) distance
}

# Define evaluation metrics for multi-class classification
metrics = {
    'Accuracy': accuracy_score,
    'Precision': lambda y_true, y_pred: precision_score(y_true, y_pred, average='macro'),
    'Recall': lambda y_true, y_pred: recall_score(y_true, y_pred, average='macro'),
    'F1 Score': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro')
}

# Dictionary to store results for all datasets
all_results = {}

# Function to perform hyperparameter tuning and evaluate classifiers
def tune_and_evaluate(classifier_name, classifier, param_grid, X_train, y_train):
    print(f"Tuning hyperparameters for {classifier_name}...")
    random_search = RandomizedSearchCV(estimator=classifier, param_distributions=param_grid, n_iter=10, cv=5, scoring='accuracy', random_state=42)
    random_search.fit(X_train, y_train)
    
    best_params = random_search.best_params_
    classifier.set_params(**best_params)
    
    print(f"Evaluating {classifier_name}...")
    scores = {}
    for metric_name, metric_func in metrics.items():
        score = cross_val_score(classifier, X_train, y_train, cv=5, scoring=make_scorer(metric_func))
        scores[metric_name] = np.mean(score)
    return scores

# Loop over each dataset and evaluate classifiers
for dataset_name, dataset_path in zip(dataset_names, dataset_paths):
    # Load data from Excel file
    data = pd.read_excel(dataset_path)

    # Convert column names to string
    data.columns = data.columns.astype(str)

    # Assuming 'Label' is the column you want to encode (target variable)
    label_encoder = LabelEncoder()
    data['Label'] = label_encoder.fit_transform(data['Label'])

    # Separate features (X) and target (y)
    X = data.iloc[:, :-1]
    y = data['Label']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Dictionary to store results for current dataset
    dataset_results = {}

    # Tune and evaluate each classifier
    for classifier_name, classifier in classifiers.items():
        if classifier_name == 'Perceptron':
            scores = tune_and_evaluate(classifier_name, classifier, perceptron_param_grid, X_train, y_train)
        elif classifier_name == 'MLP':
            scores = tune_and_evaluate(classifier_name, classifier, mlp_param_grid, X_train, y_train)
        elif classifier_name == 'KNN':
            scores = tune_and_evaluate(classifier_name, classifier, knn_param_grid, X_train, y_train)
        else:
            scores = tune_and_evaluate(classifier_name, classifier, {}, X_train, y_train)  # Use empty param_grid for classifiers with default parameters

        # Store scores for current classifier in the dataset_results dictionary
        dataset_results[classifier_name] = scores

    # Store dataset_results in all_results dictionary under the current dataset_name
    all_results[dataset_name] = dataset_results

# Create a DataFrame from all_results for saving to Excel
final_results = pd.DataFrame.from_dict({(dataset_name, clf_name): all_results[dataset_name][clf_name]
                                        for dataset_name in all_results.keys()
                                        for clf_name in all_results[dataset_name].keys()},
                                       orient='index')

# Save final_results to Excel file
output_file_path = r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\final_results.xlsx"
final_results.to_excel(output_file_path, index=True)  # Save DataFrame to Excel
print(f"Final results saved to {output_file_path}")
