import pandas as pd
import numpy as np
import random
import time
import itertools
import json
import re
import os
from tqdm import tqdm

from ratelimit import limits, sleep_and_retry

from dotenv import load_dotenv

load_dotenv() # Load variables from .env file
openai_api_key = os.getenv("OPENAI_API_KEY")

import openai

openai.api_key = openai_api_key

@sleep_and_retry
@limits(calls=5000, period=60)
def get_gpt_response(prompt, temperature=0, max_retries=5):
    for i in range(max_retries):
        try:
            completion = openai.chat.completions.create(
                model="gpt-4o-mini-2024-07-18",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature
            )
            return completion.choices[0].message.content
        except Exception as e:
            if i == max_retries-1:
                print(e)
                break
            time.sleep(5+2*i)

def parse_json(text):
  json_string = re.search(r'(\{.*?\})', text, re.DOTALL).group(1).replace('\n','')
  return json.loads(json_string)

def main():
    df_decisions_traits_setup = pd.read_csv('../decisions_traits_setup.csv')

    df_decisions_traits_gpt = pd.DataFrame(columns=list(df_decisions_traits_setup.columns)+['scenario', 'decision_response', 'decision', 'rationale', 'decision_model'])
    get_model_response = get_gpt_response
    model_name = 'gpt-4o-mini'
    df_decisions_curr = df_decisions_traits_gpt
    temperature = 1
    i = 0
    for row in tqdm(df_decisions_traits_setup.itertuples(), total=len(df_decisions_traits_setup)):
        prompt = row.decision_prompt
        model_response = get_model_response(prompt, temperature)
        decision = ''
        rationale = ''
        try:
            response_json = parse_json(model_response)
            if response_json['decision'].strip() == 'A':
                decision = row.option_1_key
            elif response_json['decision'].strip() == 'B':
                decision = row.option_2_key
            rationale = response_json['rationale']
        except:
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
        if i > 0 and i % 10 == 0:
            df_decisions_curr.to_csv('decisions_traits_tmp.csv', index=False)
        i+=1
    df_decisions_traits_gpt.to_csv('decisions_traits_gpt.csv', index=False)
    print(df_decisions_curr.shape)
    print(df_decisions_curr.head())


if __name__=='__main__':
    main()
