from datasets import load_dataset
import pandas as pd
from transformers import AutoTokenizer , AutoModelForCausalLM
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
model = AutoModelForCausalLM.from_pretrained(model_id , device_map="auto" , dtype = torch.bfloat16) #the model itself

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
full_precision_df = judge_comparison_full_df[["Index"]].copy() #output df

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


full_precision_df["raw_answer"] = raw_answer_list 
full_precision_df["verdict"] = verdict_list 
full_precision_df["p_unsafe"] = p_unsafe_list


full_precision_df.to_csv(results_dir/"full_precision.csv" , index=False) #saving the final output df to a csv file



