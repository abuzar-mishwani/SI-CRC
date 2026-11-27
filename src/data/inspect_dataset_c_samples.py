"""
Inspect unique samples from Dataset C (IEEE Access 2024 Roman Urdu Depression Dataset)
"""
import pandas as pd

df = pd.read_csv('data/raw/dataset_c_roman_urdu_depression.csv')
unique_df = df.drop_duplicates(subset=['Text']).dropna(subset=['Text'])

print(f"Total unique rows: {len(unique_df)}")
print("\n--- Value counts of unique labels ---")
print(unique_df['Label'].value_counts())

print("\n--- 5 Samples per class ---")
for label in ['non-depression', 'mild', 'moderate', 'severe']:
    print(f"\n=== CLASS: {label} ===")
    sample = unique_df[unique_df['Label'] == label].head(5)
    for idx, row in sample.iterrows():
        print(f"  * {row['Text']}")

