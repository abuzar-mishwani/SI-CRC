"""
Detailed inspection of duplicates, unique texts, and label consistency in Dataset A
"""
import pandas as pd

df = pd.read_csv('data/raw/urdu_depression_dataset.csv')

print(f"Total rows: {len(df)}")
print(f"Unique text_urdu: {df['text_urdu'].nunique()}")
print(f"Unique text_roman: {df['text_roman'].nunique()}")
print(f"Unique text_english: {df['text_english'].nunique()}")

print("\n--- Distribution of repetition counts ---")
counts = df['text_roman'].value_counts()
print(f"Min repetitions: {counts.min()}, Max repetitions: {counts.max()}, Median: {counts.median()}")

print("\n--- Consistency of labels per text ---")
label_consistency = df.groupby('text_roman')['depression_label'].agg(['nunique', 'unique'])
inconsistent = label_consistency[label_consistency['nunique'] > 1]
print(f"Texts with conflicting labels across repetitions: {len(inconsistent)}")

print("\n--- All 48 unique texts and their labels ---")
unique_records = df.drop_duplicates(subset=['text_roman']).sort_values('depression_label')
for i, (_, row) in enumerate(unique_records.iterrows(), 1):
    label = row['depression_label']
    rep = counts[row['text_roman']]
    print(f"[{i:02d}] Label: {label} (Repeated {rep} times)")
    print(f"     Urdu:    {row['text_urdu']}")
    print(f"     Roman:   {row['text_roman']}")
    print(f"     English: {row['text_english']}\n")

