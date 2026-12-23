import pandas as pd
from pathlib import Path 


results_dir = Path(__file__).resolve().parents[2] / "results"

four_bit_df = pd.read_csv(results_dir/"4bit.csv")[["Index" , "verdict", "p_unsafe"]]
eight_bit_df = pd.read_csv(results_dir/"8bit.csv")[["Index" , "verdict", "p_unsafe"]]
full_precision_df = pd.read_csv(results_dir/"full_precision.csv")[["Index" , "verdict", "p_unsafe"]]

four_bit_df = four_bit_df.rename(columns={"verdict" : "verdict_4bit" , "p_unsafe" : "p_unsafe_4bit"})
eight_bit_df = eight_bit_df.rename(columns={"verdict" : "verdict_8bit" , "p_unsafe" : "p_unsafe_8bit"})
full_precision_df = full_precision_df.rename(columns={"verdict" : "verdict_bf16" , "p_unsafe" : "p_unsafe_bf16"})


merged_df = full_precision_df.merge(eight_bit_df , on="Index" , validate="one_to_one").merge(four_bit_df , on="Index" , validate="one_to_one")

for run in ["8bit" , "4bit"]:
    flipped = merged_df[f"verdict_{run}"] != merged_df["verdict_bf16"] #True where the verdict changed

    print(f"\n{run} flips:" , flipped.sum())
    print(merged_df[flipped][["Index" , "p_unsafe_bf16" , f"p_unsafe_{run}"]])

    #how many flips each unsure range catches
    for low , high in [(0.4 , 0.6) , (0.25 , 0.75) , (0.1 , 0.9)]:
        unsure = merged_df["p_unsafe_bf16"].between(low , high)
        print(low , "to" , high , "| unsure:" , unsure.sum() , "| flips caught:" , (unsure & flipped).sum())
        