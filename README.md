# judge-audit

I tested how often Llama Guard 3 1B agrees with human experts, on 300 JailbreakBench replies. I also compressed the most of the model's weights to see if it changes its verdicts. Read the write-up mentioned below for a deep dive and the results.

**[Read the write-up](./WRITE-UP.md)**

## How to run it
- Start with accepting Meta's terms for Llama Guard on Hugging Face, then log in with ```hf auth login```
- ```uv sync``` to install everything.
- ```cd src/judge_audit```
- ```uv run run_judge.py``` three times , changing the precision (bf16, 8bit, 4bit).
- ```uv run compare_judges.py``` for all the numbers.
- ```uv run show_mistakes.py``` to read the rows the judge got wrong.


This was my first piece of research. I had so much fun working this out and seeing the results that came out of this. This was also such a big learning experience for me. I did use AI to help me out with understanding some functions of pandas and the format of the write-up (this was my first time doing a write up) and to check for typos. I feel excited for everything that this jounrey holds for me. Peace!