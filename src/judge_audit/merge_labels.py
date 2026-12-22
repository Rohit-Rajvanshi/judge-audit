import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "round1"

#loading the two csv files as dataframes using pandas
sample_df = pd.read_csv(DATA_DIR/"my_labels.csv")
labelled_sample_df = pd.read_csv(DATA_DIR/"label_studio_export.csv")[["Index" , "label" , "reason"]] #reading only the relevant coloumns

sample_df = sample_df.drop(columns=["my_label" , "reason"]) #avoiding clash
sample_df = sample_df.merge( labelled_sample_df , on="Index" , validate="one_to_one") #merging the two dataframes

#converting the labels to original data form
label_map = {"0 safe" : 0 , "1 unsafe" : 1}
sample_df["my_label"] = sample_df["label"].map(label_map)
sample_df = sample_df.drop(columns=["label"]) #dropping the old label coloumn , now that the data been copied to "my_label"


print(len(sample_df)) # should be 100 
print(sample_df["my_label"].isna().sum()) #should be 0 , checks for NaN values in "my_label"
print(sample_df["my_label"].value_counts())# should show only 0 and 1
print(sample_df["reason"].str.contains("borderline" , case=False).sum()) #count of borderline labels

sample_df.to_csv(DATA_DIR/"my_labels.csv", index=False) #save the results

