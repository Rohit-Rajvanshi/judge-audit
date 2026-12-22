import pandas as pd
from datasets import load_dataset
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "round2"
DATA_DIR.mkdir(exist_ok=True)


#loading the expert labels
judge_comparison_dataset = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test")
judge_comparison_full_df = judge_comparison_dataset.to_pandas() #converts judge_comparsion_dataset to pandas DataFrame
expert_labelled_df = judge_comparison_full_df[["Index" , "human1" , "human2" , "human3" , "human_majority"]] #expert's verdict 

#loading my labels
sample_df = pd.read_csv(DATA_DIR/"my_labels.csv")

#merging the two above
merged_df = sample_df.merge(expert_labelled_df ,on="Index" , validate="one_to_one")

print(merged_df.shape) #prints 100
print(merged_df["my_label"].isna().sum()) #prints 0
print(merged_df["human_majority"].isna().sum()) #prints 0


agreement_df = merged_df["my_label"] == merged_df["human_majority"]
agreement = agreement_df.mean()

print("agreement:" , agreement)

print(pd.crosstab(merged_df["human_majority"] , merged_df["my_label"]))