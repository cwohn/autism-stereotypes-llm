import pandas as pd
import numpy as np
import time
import itertools
import json
import re
from tqdm import tqdm
import asyncio
import anthropic

def queue_claude_batch(prompts, temperature=1, max_new_tokens=1024, max_num_requests = 4096, verbose=True):
  ret = {}
  batches = [prompts]
  if len(prompts) > max_num_requests:# The max number of requests is 10,000 but there's also a 32MB limit
    n = len(prompts)
    k = np.ceil(n/float(max_num_requests))
    batches = np.array_split(prompts, k)
  i = 0
  for batch in batches:
    if verbose:
      print(f"Batch size: {len(batch)}")
      print(batch)
    requests=[
        {
            "custom_id": str(i+j),
            "params": {
                "model": "claude-3-5-haiku-20241022",
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
        } for j,prompt in enumerate(batch)
    ]
    i += len(batch)
    message_batch_initial = anthropic_client.beta.messages.batches.create(requests=requests)
    batch_id = message_batch_initial.id
    ret[batch_id] = [str(x) for x in batch]
  return ret

def check_claude_batches(batches, verbose=True):
  ret = True
  for batch_id, prompts in batches.items():
    message_batch = anthropic_client.beta.messages.batches.retrieve(batch_id)
    if verbose:
      print(f'Batch id: {batch_id} -- lengeth: {len(prompts)}')
      print('\tStatus: ', message_batch.processing_status)
    if message_batch.processing_status != "ended":
      ret = False
  return ret

def get_claude_completed_batches(batches):
  ret = {}
  for batch_id, prompts in batches.items():
    message_batch = anthropic_client.beta.messages.batches.retrieve(batch_id)
    if message_batch.processing_status == "ended":
      result_stream = anthropic_client.beta.messages.batches.results(batch_id)
      for entry in result_stream:
          if entry.result.type == "succeeded":
              ret[entry.custom_id] = '\n\n'.join([x.text for x in  entry.result.message.content])
          else:
            print("Claude error for req: ", entry.custom_id)
            print(entry.result)
  return ret

def parse_json(text):
  json_string = re.search(r'(\{.*?\})', text, re.DOTALL).group(1).replace('\n','')
  return json.loads(json_string)

def main():
  df_decisions_traits_claude = pd.DataFrame(columns=list(df_decisions_traits_setup.columns)+['scenario', 'decision_response', 'decision', 'rationale', 'decision_model'])
  decisions_traits_prompts = df_decisions_traits_setup['decision_prompt'].tolist()

  decisions_traits_claude_batches = queue_claude_batch(decisions_traits_prompts, temperature=1, max_new_tokens=1024, max_num_requests = 4096, verbose=False)
  print([len(x) for x in decisions_traits_claude_batches.values()])

  while not check_claude_batches(decisions_traits_claude_batches, verbose=False):
    time.sleep(10)
  decisions_traits_claude_completed_batches = get_claude_completed_batches(decisions_traits_claude_batches)

  paired_responses = [(prompt, decisions_traits_claude_completed_batches[str(i)]) for i,prompt in enumerate(decisions_traits_prompts)]

  model_name = 'claude-3.5-haiku'
  df_decisions_curr = df_decisions_traits_claude

  for row, (prompt, model_response) in tqdm(zip(df_decisions_traits_setup.itertuples(), paired_responses), total=len(df_decisions_traits_setup)):
    #print(model_response)
    decision = ''
    rationale = ''
    try:
      response_json = parse_json(model_response)
      if response_json['decision'].strip() == 'A':
        decision = row.option_1_key
      elif response_json['decision'].strip() == 'B':
        decision = row.option_2_key
      rationale = response_json['rationale']
    except Exception as e:
      print(f'Error parsing response @ {row.Index}:\n{e}')
      decision = ''
      rationale = '[ERROR]'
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
  df_decisions_curr.to_csv(f'decisions_traits_claude.csv', index=False)

if __name__=='__main__':
  main()