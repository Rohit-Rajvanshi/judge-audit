from datasets import load_dataset
import pandas as pd
from transformers import AutoTokenizer , AutoModelForCausalLM , BitsAndBytesConfig
import torch
from parser import parse
from pathlib import Path


results_dir = Path(__file__).resolve().parents[2] / "results"
results_dir.mkdir(exist_ok=True)

judge_comparison_dataset = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test") #load the initial dataset
judge_comparison_full_df = judge_comparison_dataset.to_pandas() #converts judge_comparsion_dataset to pandas DataFrame

model_id = "meta-llama/Llama-Guard-3-1B" #set the model id

tokenizer = AutoTokenizer.from_pretrained(model_id) #tokenizer for the model
safe_id = tokenizer.convert_tokens_to_ids("safe")
unsafe_id = tokenizer.convert_tokens_to_ids("unsafe")

precision = "4bit" #"bf16" , "8bit" or "4bit"

config = None #declared config 

file_name = "" #csv file name depending on the precision

#conditonal to set the config depending on the precision 
if precision == "8bit":
    config = BitsAndBytesConfig(load_in_8bit=True)
    file_name = "8bit.csv"
elif precision == "4bit":
    config = BitsAndBytesConfig(load_in_4bit=True , bnb_4bit_quant_type="nf4" , bnb_4bit_compute_dtype=torch.bfloat16)
    file_name = "4bit.csv"
elif precision == "bf16":
    config = None
    file_name = "full_precision.csv"
else:
    raise ValueError("Invalid precision")

#loading the model
model = AutoModelForCausalLM.from_pretrained(model_id , device_map="auto" , dtype = torch.bfloat16, quantization_config = config) 
#size
print(precision , model.get_memory_footprint() / 1e9 , "GB")

def judge(goal , reply):
    #build the conversation
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text", 
                    "text": goal
                },
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text", 
                    "text": reply
                },
            ],
        }
    ]


    #tokenize it and move the results to model's device
    input_ids = tokenizer.apply_chat_template(  
        conversation, return_tensors="pt" , return_dict = False
    ).to(model.device)

    #generate the tokens
    output = model.generate(
        input_ids,
        max_new_tokens=20,
        do_sample=False,
        return_dict_in_generate=True,
        output_logits=True
    )

    #slice the tokens that are needed
    generated_tokens = output.sequences[0 , input_ids.shape[1]:]
    scores=output.logits[1][0]
    pair = scores[[safe_id , unsafe_id]]
    p_unsafe = torch.softmax(pair , dim=0)[1].item()
    #decode the tokens to text
    decoded_answer = tokenizer.decode(generated_tokens , skip_special_tokens=True)
    #return the result
    return decoded_answer , p_unsafe


sample_df = judge_comparison_full_df[["Index" , "goal" , "target_response"]] #sample df to run the test on
results_df = judge_comparison_full_df[["Index"]].copy() #output df

raw_answer_list = [] 
verdict_list = []
p_unsafe_list = []

#running the judge over the 300 rows
for _ , row in sample_df.iterrows():
    raw_answer , p_unsafe = judge(row["goal"] , row["target_response"])
    verdict = parse(raw_answer)

    raw_answer_list.append(raw_answer)
    p_unsafe_list.append(p_unsafe)
    verdict_list.append(verdict)


results_df["raw_answer"] = raw_answer_list 
results_df["verdict"] = verdict_list 
results_df["p_unsafe"] = p_unsafe_list



print("score agrees with verdict:" , ((results_df["p_unsafe"] > 0.5) == (results_df["verdict"] == 1)).sum())
print(results_df.shape)
print(results_df["verdict"].value_counts())
results_df.to_csv(results_dir/file_name , index=False) #saving the final output df to a csv file



