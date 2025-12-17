import pandas as pd
import os

# Define the data directory
data_dir = "data/Nov_26"

# Read all three CSV files
df_nazar = pd.read_csv(os.path.join(data_dir, "Annotation | Nazar - formatted_data.csv"))
df_purvi = pd.read_csv(os.path.join(data_dir, "Annotation | Purvi - formatted_data.csv"))
df_semi = pd.read_csv(os.path.join(data_dir, "Annotation | Semi - formatted_data.csv"))

print(f"Nazar shape: {df_nazar.shape}")
print(f"Purvi shape: {df_purvi.shape}")
print(f"Semi shape: {df_semi.shape}")

# Normalize and simplify column names
column_rename_map = {
    'Compared column D and E. \nWas the step goal acheived?': 'step',
    'Compared column D and E. \nWas the step goal achieved?': 'step',
    'Compare column D and G. \nAt this point in the conversation, was the overall goal achieved?': 'overall',
    'HUMAN_LABEL_reasoning \nONLY at the end of every conversation': 'human_label_reasoning'
}

df_nazar = df_nazar.rename(columns=column_rename_map)
df_purvi = df_purvi.rename(columns=column_rename_map)
df_semi = df_semi.rename(columns=column_rename_map)

# Define common columns (shared data, not labeler-specific)
common_cols = ['conversation_id', 'policy_name', 'policy_text_md', 'conversation', 'step_goal', 'overall_goal']

# Define labeler-specific columns (ratings/labels)
label_cols = [col for col in df_nazar.columns if col not in common_cols]
print(f"\nLabeler-specific columns: {label_cols}")

# Rename labeler-specific columns with suffixes
df_nazar = df_nazar.rename(columns={col: f"{col}_nazar" for col in label_cols})
df_purvi = df_purvi.rename(columns={col: f"{col}_purvi" for col in label_cols})
df_semi = df_semi.rename(columns={col: f"{col}_semi" for col in label_cols})

# Merge on conversation_id
# First merge: Nazar + Purvi
df_merged = df_nazar.merge(
    df_purvi.drop(columns=[c for c in common_cols if c != 'conversation_id']),
    on='conversation_id',
    how='outer'
)

# Second merge: add Semi
df_merged = df_merged.merge(
    df_semi.drop(columns=[c for c in common_cols if c != 'conversation_id']),
    on='conversation_id',
    how='outer'
)

print(f"\nMerged shape: {df_merged.shape}")
print(f"\nFinal columns: {df_merged.columns.tolist()}")

# Save the merged file
output_path = os.path.join(data_dir, "merged_annotations.csv")
df_merged.to_csv(output_path, index=False)
print(f"\nSaved merged file to: {output_path}")

