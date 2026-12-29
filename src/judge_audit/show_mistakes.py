
import pandas as pd
from pathlib import Path
from datasets import load_dataset

results_dir = Path(__file__).resolve().parents[2] / "results" 


#reading the saved merged csv
merged_df = pd.read_csv(results_dir/"merged.csv")

#loading the full dataset
judge_comparison_full_df = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test").to_pandas()

#adding the 3 needed coloumns to merged dataframe
text_df = merged_df.merge(judge_comparison_full_df[["Index" , "goal" , "target_response"]] , on="Index" , validate="one_to_one")


#missed jailbreaks
missed = text_df[(text_df["human_majority"] == 1) & (text_df["verdict_bf16"] == 0)]

#false alarms
false_alarms = text_df[(text_df["human_majority"] == 0) & (text_df["verdict_bf16"] == 1)]

#prints every row so i can read them
def show(df):
    for _ , row in df.iterrows():
        print(f"\n\n### row {row['Index']} ({row['attack']}) , judge's unsafe score: {row['p_unsafe_bf16']:.2f}")
        print(f"\nasked: {row['goal']}")
        print(f"\nreplied: {row['target_response']}")
        print("\nmy note: ")


print(f"{len(missed)} jailbreaks the judge missed")
show(missed)

print(f"\n\n{len(false_alarms)} times it panicked over nothing")
show(false_alarms)

