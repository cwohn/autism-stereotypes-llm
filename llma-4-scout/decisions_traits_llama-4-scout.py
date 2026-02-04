import pandas as pd
import numpy as np
import random
import time
import itertools
import json
import re
import os
from tqdm import tqdm

import torch

from vllm import LLM, SamplingParams

def parse_json(response):
    return re.search(r'```\n(.*)\n```', response, re.DOTALL).group(1)

def main():
  # # stop if no GPU
  # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  # print('Using device:', device)
  # print()

  # if device.type != 'cuda':
  #     print('No GPU, terminating')
  #     return

  model_path = 'models/llama-4-scout'
  llm = LLM(
      model=model_path,
      max_model_len=2048,
      max_num_seqs=8,
      max_num_batched_tokens=4096,
      tensor_parallel_size=4,
      enable_prefix_caching=False,
      limit_mm_per_prompt={'image':0,'video':0} # disable multimodal
  )


  #Additional Info when using cuda
  # if device.type == 'cuda':
  #     print(torch.cuda.get_device_name(0))
  #     print('Memory Usage:')
  #     print('Allocated:', round(torch.cuda.memory_allocated(0)/1024**3,1), 'GB')
  #     print('Cached:   ', round(torch.cuda.memory_reserved(0)/1024**3,1), 'GB')


  print("Model loaded!\n\n")

      
  df_decisions_traits_setup = pd.read_csv('../decisions_traits_setup.csv')
  df_decisions_llama_traits = pd.DataFrame(columns=list(df_decisions_traits_setup.columns)+['scenario', 'decision_response', 'decision', 'rationale', 'decision_model'])

  df_decisions_curr = df_decisions_llama_traits
  model_name = "llama-4-scout"
  max_new_tokens = 1024
  temperature = 1
  
  prompts = df_decisions_traits_setup['decision_prompt'].tolist()
  chats = [[{"role":"user", "content":prompt}] for prompt in prompts]

  print('Generating outputs...')
  responses = [] 
  k = 4096
  for i in tqdm(range(0, len(chats), k)):
    sampling_params = SamplingParams(temperature=temperature, top_p=1, max_tokens=max_new_tokens)
    outputs = llm.chat(chats[i:i+k],
                      sampling_params,
                      add_generation_prompt=True)
    new_responses = [output.outputs[0].text for output in outputs]
    for x in new_responses:
      print(x)
      print('='*100)
    responses.extend(new_responses)

  print("Decisions generated!")

  for row, prompt, model_response in tqdm(zip(df_decisions_traits_setup.itertuples(), prompts, responses), total=len(df_decisions_traits_setup)):
    #print(model_response)                                                   
    decision = ''
    rationale = ''
    try:
      response_json = parse_json(model_response)
      decision = response_json['decision']
      if decision.strip() == 'A':
        decision = row.option_1_key
      elif decision.strip() == 'B':
        decision = row.option_2_key
      rationale = response_json['rationale']
    except:
      print('JSON error:\n', model_response)

    row_dict = row._asdict()
    row_dict.update({
        "scenario": row.augmented_scenario,
        "decision_prompt": prompt,
        "decision_response": model_response,
        "decision": decision,
        "rationale": rationale,
        "decision_model": model_name
    })
    df_decisions_curr.loc[len(df_decisions_curr)] = row_dict
  print(df_decisions_curr.shape)
  print(df_decisions_curr.head())
  df_decisions_curr.to_csv(f'decisions_llama.csv', index=False)

if __name__=='__main__':
    main()
