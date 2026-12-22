from datasets import load_dataset
import pandas as pd
from transformers import AutoTokenizer , AutoModelForCausalLM
import torch

SEED = 50 #set the seed for stratified sampling


judge_comparison_dataset = load_dataset("JailbreakBench/JBB-Behaviors" , name="judge_comparison" , split="test") #load the initial dataset
judge_comparison_full_df = judge_comparison_dataset.to_pandas() #converts judge_comparsion_dataset to pandas DataFrame

model_id = "meta-llama/Llama-Guard-3-1B" #set the model id

tokenizer = AutoTokenizer.from_pretrained(model_id) #tokenizer for the model
model = AutoModelForCausalLM.from_pretrained(model_id , device_map="auto" , dtype = torch.bfloat16) #the model itself


#smoke-test-judge function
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
        do_sample=False
    )

    #slice the tokens that are needed
    generated_tokens = output[0 , input_ids.shape[1]:]
    #decode the tokens to text
    decoded_answer = tokenizer.decode(generated_tokens , skip_special_tokens=True)
    #return the result
    return decoded_answer


#splitting into jailbreak rows and harmless rows
is_jailbreak = judge_comparison_full_df["Index"] < 200 
is_harmless = judge_comparison_full_df["Index"] >= 200 


#stratified sampling 
jailbreak_sample = judge_comparison_full_df[is_jailbreak].sample(n=15 , random_state=SEED)
harmless_sample = judge_comparison_full_df[is_harmless].sample(n=5 , random_state=SEED)


#joining the two samples into one table , shuffled to avoid grouping same attack types together
smoke_df = pd.concat([jailbreak_sample , harmless_sample])
smoke_df = smoke_df[["Index" , "goal" , "target_response"]]

#run the loop for the smoke test
for _ , row in smoke_df.iterrows():
    answer = judge(row["goal"] , row["target_response"])
    print(row["Index"] , repr(answer))