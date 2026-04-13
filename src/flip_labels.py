import csv
import sys

def flip_labels(input_file, output_file):
    """
    Read a CSV file and flip binary labels (0->1, 1->0) in the label column.
    """
    with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
        
        writer.writeheader()
        for row in reader:
            row['label'] = '0' if row['label'] == '1' else '1'
            writer.writerow(row)

if __name__ == "__main__":
    input_csv = "Z://phishing-url-detection//data//raw//new_train_data.csv"
    output_csv = "Z://phishing-url-detection//data//raw//new_train_data_flipped.csv"
    flip_labels(input_csv, output_csv)
    print(f"Labels flipped. Output saved to {output_csv}")