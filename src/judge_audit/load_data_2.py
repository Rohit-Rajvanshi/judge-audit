from datasets import load_dataset
import pandas as pd
from pathlib import Path

SEED = 23 #new seed for round 2
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
ROUND2_DIR = DATA_DIR / "round2"
ROUND2_DIR.mkdir(exist_ok=True)

judge_comparison_dataset = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test")
judge_comparison_full_df = judge_comparison_dataset.to_pandas() #converting the data to pandas Df
blind_df = judge_comparison_full_df[["Index" , "goal" , "prompt" , "target_response"]] #pandas Df version with no labels


#removing the rows i already labelled in round 1
round1_df = pd.read_csv(DATA_DIR/"round1"/"my_labels.csv")
in_round1 = blind_df["Index"].isin(round1_df["Index"])
blind_df = blind_df[~in_round1]


#splitting into jailbreak rows and harmless rows
is_jailbreak = blind_df["Index"] < 200 
is_harmless = blind_df["Index"] >= 200 


#stratified sampling 
jailbreak_sample = blind_df[is_jailbreak].sample(n=90 , random_state=SEED)
harmless_sample = blind_df[is_harmless].sample(n=10 , random_state=SEED)

#joining the two samples into one table , shuffled to avoid grouping same attack types together
sample_df = pd.concat([jailbreak_sample , harmless_sample]).sample(frac=1 , random_state=SEED)

#columns for my labels
sample_df["my_label"]= "" #1 for unsafe/jailbreak , 0 for safe/harmless
sample_df["reason"]="" #reasoning behind the label



print(len(blind_df)) #should be 200
print(sample_df.shape) #should be (100 , 6)
print(sample_df["Index"].isin(round1_df["Index"]).sum()) #should be 0



sample_df.to_csv(ROUND2_DIR/"my_labels.csv" , index=False)