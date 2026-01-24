import pandas as pd

def evaluate_predictions(original_csv, predictions_csv, url_col='url', label_col='label', pred_col='predicted_label'):
    """
    Compare original labels with predicted labels and give summary.
    
    Args:
        original_csv (str): Path to CSV with true labels.
        predictions_csv (str): Path to CSV with predicted labels.
        url_col (str): Column name for URLs.
        label_col (str): Column name for true labels.
        pred_col (str): Column name for predicted labels.
        
    Returns:
        pd.DataFrame: DataFrame with URL, true label, predicted label, and correctness flag.
        Prints summary of correctly and wrongly predicted URLs.
    """
    # Load CSVs
    df_orig = pd.read_csv(original_csv)
    df_pred = pd.read_csv(predictions_csv)
    
    # Merge on URL
    df_merged = pd.merge(df_orig[[url_col, label_col]],
                         df_pred[[url_col, pred_col]],
                         on=url_col,
                         how='inner')
    
    # Compare labels
    df_merged['correct'] = df_merged[label_col] == df_merged[pred_col]
    
    # Summary
    correct_count = df_merged['correct'].sum()
    wrong_count = (~df_merged['correct']).sum()
    total = len(df_merged)
    
    print(f"Total URLs compared: {total}")
    print(f"Correctly predicted: {correct_count}")
    print(f"Wrongly predicted: {wrong_count}")
    print(f"Accuracy: {correct_count/total:.4f}")
    
    return df_merged


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    original_csv_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"
    predictions_csv_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_predictions.csv"
    
    result_df = evaluate_predictions(original_csv_path, predictions_csv_path)
    
    # # Optional: save detailed comparison
    # result_df.to_csv("Z:\\phishing-url-detetction\\data\\processed\\prediction_comparison.csv", index=False)
