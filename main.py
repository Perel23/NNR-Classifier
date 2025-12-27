import time
import json
import pandas as pd
from pandas import DataFrame
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score
from typing import List, Tuple

def load_and_process_data(data_trn: str, data_vld: str, df_tst: DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads and processes training, validation, and test data.
    Performs feature-label separation and min-max normalization.
    
    Args:
        data_trn: Path to training CSV file
        data_vld: Path to validation CSV file
        df_tst: Test DataFrame (features only, no labels)
    
    Returns:
        Tuple of (x_train, y_train, x_valid, y_valid, x_test) - all normalized
    """
    # 1. Load files
    train_df = pd.read_csv(data_trn)
    valid_df = pd.read_csv(data_vld)

    # 2. Separate features and labels
    y_train = train_df["class"].values
    x_train = train_df.drop(["class"], axis=1).values
    
    y_valid = valid_df["class"].values
    x_valid = valid_df.drop(["class"], axis=1).values
    
    x_test = df_tst.values
    
    # 3. Z-Score Normalization (Mean=0, Std=1)
    mean_val = x_train.mean(axis=0)
    std_val = x_train.std(axis=0)
    std_val[std_val == 0] = 1 

    x_train = (x_train - mean_val) / std_val
    x_valid = (x_valid - mean_val) / std_val
    x_test = (x_test - mean_val) / std_val
    
    return x_train, y_train, x_valid, y_valid, x_test


def predict_with_radius(x_train: np.ndarray, y_train: np.ndarray, x_to_predict: np.ndarray, radius: float, default_label) -> List:
    """
    Predicts labels for given samples using nearest neighbor within radius.
    
    Args:
        x_train: Training features
        y_train: Training labels
        x_to_predict: Samples to predict
        radius: The radius to search for neighbors
        default_label: Label to use when no neighbors found within radius
    
    Returns:
        List of predicted labels
    """
    predictions = []
    
    for sample in x_to_predict:
        distance = np.sum(np.abs(x_train - sample), axis=1)
        closest_index = np.where(distance <= radius)[0]
        
        if len(closest_index) > 0:
            most_common_label = Counter(y_train[closest_index]).most_common(1)[0][0]
            predictions.append(most_common_label)
        else:
            nearest_idx = np.argmin(distance)
            predictions.append(y_train[nearest_idx])
    
    return predictions



def classify_with_NNR(data_trn: str, data_vld: str, df_tst: DataFrame) -> List:
    radii = np.arange(1.0, 30.0, 1.0)
    best_accuracy = 0
    
    # Load and process data
    x_train, y_train, x_valid, y_valid, x_test = load_and_process_data(data_trn, data_vld, df_tst)
    
    # Calculate default label for fallback
    default_label = Counter(y_train).most_common(1)[0][0]

    # Hyperparameter tuning - find best radius
    for radius in radii:
        label_list = predict_with_radius(x_train, y_train, x_valid, radius, default_label)
        accuracy = accuracy_score(y_valid, label_list)

        print(f"Accuracy with radius {radius}: {accuracy}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_radius = radius
            
    print(f"Best radius: {best_radius}, Best accuracy: {best_accuracy}")

    # Make predictions on test set using best radius
    print(f'Starting classification with {data_trn}, {data_vld}, predicting on {len(df_tst)} instances')
    predictions = predict_with_radius(x_train, y_train, x_test, best_radius, default_label)

    return predictions



# todo: fill in your student ids
students = {'id1': '207033606', 'id2': '212198949'}

if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    df = pd.read_csv(config['data_file_test'])
    predicted = classify_with_NNR(config['data_file_train'],
                                  config['data_file_validation'],
                                  df.drop(['class'], axis=1))

    labels = df['class'].values
    if not predicted:  # empty prediction, should not happen in your implementation
        predicted = list(range(len(labels)))

    assert(len(labels) == len(predicted))  # make sure you predict label for all test instances
    print(f'test set classification accuracy: {accuracy_score(labels, predicted)}')

    print(f'total time: {round(time.time()-start, 0)} sec')
