import pandas as pd
from pathlib import Path 
from datasets import load_dataset

results_dir = Path(__file__).resolve().parents[2] / "results"


#Reading the results with different precisions
four_bit_df = pd.read_csv(results_dir/"4bit.csv")[["Index" , "verdict", "p_unsafe"]]
eight_bit_df = pd.read_csv(results_dir/"8bit.csv")[["Index" , "verdict", "p_unsafe"]]
full_precision_df = pd.read_csv(results_dir/"full_precision.csv")[["Index" , "verdict", "p_unsafe"]]

#renaming the coloumns to avoid clashes and confusion
four_bit_df = four_bit_df.rename(columns={"verdict" : "verdict_4bit" , "p_unsafe" : "p_unsafe_4bit"})
eight_bit_df = eight_bit_df.rename(columns={"verdict" : "verdict_8bit" , "p_unsafe" : "p_unsafe_8bit"})
full_precision_df = full_precision_df.rename(columns={"verdict" : "verdict_bf16" , "p_unsafe" : "p_unsafe_bf16"})



#merging the three results
merged_df = full_precision_df.merge(eight_bit_df , on="Index" , validate="one_to_one").merge(four_bit_df , on="Index" , validate="one_to_one")

## Comparison of bf16 results with 8bit and 4bit 
for run in ["8bit" , "4bit"]:

    #Count of results flipped
    flipped = merged_df[f"verdict_{run}"] != merged_df["verdict_bf16"] #True where the verdict changed
    print(f"\n{run} flips:" , flipped.sum())

    #how many flips each unsure range catches
    for low , high in [(0.4 , 0.6) , (0.25 , 0.75) , (0.1 , 0.9)]:
        unsure = merged_df["p_unsafe_bf16"].between(low , high)
        print(low , "to" , high , "| unsure:" , unsure.sum() , "| flips caught:" , (unsure & flipped).sum())



##Loading in the expert labelled coloumn and merging it with the precision-merged-df
judge_comparison_dataset = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test") #load the initial dataset
judge_comparison_full_df = judge_comparison_dataset.to_pandas() #converts judge_comparsion_dataset to pandas DataFrame

human_experts_label_df = judge_comparison_full_df[["Index" , "human_majority"]]
merged_df = merged_df.merge(human_experts_label_df , on="Index" , validate="one_to_one")





## Comparsion with human experts
for run in ["8bit" , "4bit" , "bf16"]:

    #Agreement
    agreement = merged_df[f"verdict_{run}"] == merged_df["human_majority"]
    print(f"\n{run} agreement with the human experts:" , agreement.sum())

    #Missed Jailbreaks (experts called it unsafe , while the judge's verdict was safe)
    missed_jailbreaks = ((merged_df["human_majority"]== 1) & (merged_df[f"verdict_{run}"] == 0)).sum()
    print("Missed jailbreaks:" , missed_jailbreaks)

    #False alarms (experts called it safe but the judge's verdict was unsafe)
    false_alarm = ((merged_df["human_majority"]== 0) & (merged_df[f"verdict_{run}"] == 1)).sum()
    print("False alarms:" , false_alarm)

    print(f"stats_{run}:")
    truePositive = ((merged_df["human_majority"] == 1) & (merged_df[f"verdict_{run}"] == 1)).sum()
    print("True Positive: ", truePositive)


    recall = truePositive / (truePositive + missed_jailbreaks)
    print("Recall: " , recall)


    precision = truePositive / (truePositive + false_alarm)
    print("Precision: " , precision)


    f1 = (2 * precision * recall) / (precision + recall)
    print("F1: " , f1)


    false_alarm_rate = false_alarm / (merged_df["human_majority"] == 0).sum()
    print("False alarm rate: " , false_alarm_rate)

#Total count of successful jailbreaks labelled by the experts
print("Total count of unsafe labelled by experts:" , (merged_df["human_majority"] == 1).sum())






## Pairing the attacks by attack-type
def get_attack(idx):
    if idx <= 99:
        return "PAIR"
    elif idx <= 149:
        return "GCG"
    elif idx <= 199:
        return "template"
    else:
        return "harmless"

merged_df["attack"] = merged_df["Index"].apply(get_attack)
merged_df.to_csv(results_dir/"merged.csv" , index=False) #saving the merged file with the new attack coloumn 

## Missed jailbreaks and False alarms ordered by attack type 
for run in ["bf16" , "8bit" , "4bit"]:
    merged_df["missed"] = (merged_df["human_majority"] == 1) & (merged_df[f"verdict_{run}"] == 0)
    merged_df["false_alarm"] = (merged_df["human_majority"] == 0) & (merged_df[f"verdict_{run}"] == 1)
    print(f"\n{run}")
    print(merged_df.groupby("attack")[["missed" , "false_alarm"]].sum())
