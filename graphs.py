import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB

# Define dataset paths (for training and testing)
train_dataset_paths = [
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\train_data_answer_answerkey.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\train_data_answers.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\train_data_question_answer.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\train_data_questionanswer.xlsx"
]

test_dataset_paths = [
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\test_data_answer_answerkey.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\test_data_answers.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\test_data_question_answer.xlsx",
    r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\train_test_splitting\test_data_questionanswer.xlsx"
]

# Define dataset names
dataset_names = ['questionanswer', 'question_answer', 'answer', 'answer_key']

# Define classifiers with default hyperparameters for multi-class classification
classifiers = {
    'Perceptron': Perceptron(),
    'MLP': MLPClassifier(),
    'SVM': SVC(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'AdaBoost': AdaBoostClassifier(),
    'Naive Bayes': GaussianNB()
}

# Define hyperparameter grids for Perceptron and MLP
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

# Define evaluation metrics for multi-class classification
metrics = {
    'Accuracy': accuracy_score,
    'Precision': precision_score,
    'Recall': recall_score,
    'F1 Score': f1_score
}

# Dictionary to store results
all_results = {}

# Function to perform hyperparameter tuning and evaluation
def tune_and_evaluate(classifier_name, classifier, param_grid, X_train, y_train, X_test, y_test):
    # Hyperparameter tuning
    print(f"Tuning hyperparameters for {classifier_name}...")
    random_search = RandomizedSearchCV(estimator=classifier, param_distributions=param_grid, n_iter=10, cv=5, scoring='accuracy', random_state=42)
    random_search.fit(X_train, y_train)
    best_params = random_search.best_params_
    classifier.set_params(**best_params)
    
    # Evaluate on test data
    print(f"Evaluating {classifier_name}...")
    y_pred = classifier.fit(X_train, y_train).predict(X_test)
    scores = {metric_name: metric_func(y_test, y_pred) for metric_name, metric_func in metrics.items()}
    return scores

# Loop over each dataset and evaluate classifiers
for dataset_name, train_path, test_path in zip(dataset_names, train_dataset_paths, test_dataset_paths):
    # Load training and testing data
    train_data = pd.read_excel(train_path)
    test_data = pd.read_excel(test_path)
    
    # Convert labels to numeric
    label_encoder = LabelEncoder()
    train_data['Label'] = label_encoder.fit_transform(train_data['Label'])
    test_data['Label'] = label_encoder.transform(test_data['Label'])
    
    # Split data into features and target
    X_train = train_data.iloc[:, :-1]
    y_train = train_data['Label']
    X_test = test_data.iloc[:, :-1]
    y_test = test_data['Label']

    # Dictionary to store results for current dataset
    dataset_results = {}

    # Evaluate each classifier
    for classifier_name, classifier in classifiers.items():
        if classifier_name == 'Perceptron':
            scores = tune_and_evaluate(classifier_name, classifier, perceptron_param_grid, X_train, y_train, X_test, y_test)
        elif classifier_name == 'MLP':
            scores = tune_and_evaluate(classifier_name, classifier, mlp_param_grid, X_train, y_train, X_test, y_test)
        else:
            scores = tune_and_evaluate(classifier_name, classifier, {}, X_train, y_train, X_test, y_test)  # Default hyperparameters

        # Store scores for current classifier
        dataset_results[classifier_name] = scores

    # Store dataset results
    all_results[dataset_name] = dataset_results

# Create DataFrame for results
final_results = pd.DataFrame.from_dict({(dataset_name, clf_name): all_results[dataset_name][clf_name]
                                        for dataset_name in all_results.keys()
                                        for clf_name in all_results[dataset_name].keys()},
                                       orient='index')

# Save results to Excel
output_file_path = r"C:\Users\kavin\OneDrive\Documents\Sem 4\ML sem4\project\combined\graph_result.xlsx"
final_results.to_excel(output_file_path, index=True)
print(f"Final results saved to {output_file_path}")

# Plotting
plt.figure(figsize=(12, 8))
for metric_name in metrics.keys():
    plt.plot(final_results.index.get_level_values(0), final_results[metric_name], marker='o', label=metric_name)

plt.title('Model Performance on Different Datasets')
plt.xlabel('Dataset')
plt.ylabel('Score')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
