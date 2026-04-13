import argparse
import logging

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

logger = logging.getLogger("comparison")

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
    
    orig_subset = df_orig[[url_col, label_col]].copy()
    pred_subset = df_pred[[url_col, pred_col]].copy()

    # Prevent duplicate URL many-to-many explosion by pairing duplicate occurrences.
    orig_subset['_url_occ'] = orig_subset.groupby(url_col).cumcount()
    pred_subset['_url_occ'] = pred_subset.groupby(url_col).cumcount()

    df_merged = pd.merge(
        orig_subset,
        pred_subset,
        on=[url_col, '_url_occ'],
        how='inner',
        validate='one_to_one',
    ).drop(columns=['_url_occ'])
    
    # Compare labels
    df_merged[label_col] = pd.to_numeric(df_merged[label_col], errors='coerce')
    df_merged[pred_col] = pd.to_numeric(df_merged[pred_col], errors='coerce')
    df_merged = df_merged.dropna(subset=[label_col, pred_col])
    df_merged[label_col] = df_merged[label_col].astype(int)
    df_merged[pred_col] = df_merged[pred_col].astype(int)

    df_merged['correct'] = df_merged[label_col] == df_merged[pred_col]
    
    # Summary
    correct_count = df_merged['correct'].sum()
    wrong_count = (~df_merged['correct']).sum()
    total = len(df_merged)

    if total == 0:
        logger.warning("No comparable rows found after merge and label cleanup.")
        return df_merged

    precision = precision_score(df_merged[label_col], df_merged[pred_col], zero_division=0)
    recall = recall_score(df_merged[label_col], df_merged[pred_col], zero_division=0)
    f1 = f1_score(df_merged[label_col], df_merged[pred_col], zero_division=0)
    cm = confusion_matrix(df_merged[label_col], df_merged[pred_col], labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    unmatched_orig = len(orig_subset) - total
    unmatched_pred = len(pred_subset) - total
    
    logger.info("Total URLs compared: %s", total)
    logger.info("Correctly predicted: %s", correct_count)
    logger.info("Wrongly predicted: %s", wrong_count)
    logger.info("Accuracy: %.4f", correct_count / total)
    logger.info("Precision: %.4f", precision)
    logger.info("Recall: %.4f", recall)
    logger.info("F1-score: %.4f", f1)
    logger.info("Confusion matrix (tn, fp, fn, tp): (%s, %s, %s, %s)", tn, fp, fn, tp)
    logger.info("Unmatched rows -> original: %s, predictions: %s", unmatched_orig, unmatched_pred)
    
    return df_merged


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate prediction CSV against labeled CSV.")
    parser.add_argument(
        "--original-csv",
        default="Z:\\phishing-url-detection\\data\\raw\\new_urls_groundtruth.csv",
        help="Path to CSV containing ground-truth labels.",
    )
    parser.add_argument(
        "--predictions-csv",
        default="Z:\\phishing-url-detection\\data\\processed\\new_urls_predictions_ver2.csv",
        help="Path to CSV containing predicted labels.",
    )
    parser.add_argument("--url-col", default="url", help="URL column name.")
    parser.add_argument("--label-col", default="label", help="Ground-truth label column name.")
    parser.add_argument("--pred-col", default="predicted_label", help="Predicted label column name.")
    parser.add_argument("--output-csv", default=None, help="Optional path to save detailed comparison.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    result_df = evaluate_predictions(
        args.original_csv,
        args.predictions_csv,
        url_col=args.url_col,
        label_col=args.label_col,
        pred_col=args.pred_col,
    )

    if args.output_csv:
        result_df.to_csv(args.output_csv, index=False)
        logger.info("Detailed comparison saved to: %s", args.output_csv)
