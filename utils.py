import requests
import json
import asyncio
import time
import os
from dotenv import load_dotenv
from tqdm.auto import tqdm
import numpy as np
import random
from collections import Counter, defaultdict
from enum import Enum

load_dotenv()
api_key = os.environ["OPENROUTER_API_KEY"]

models_set = set(x['id'] for x in (requests.get(
    "https://openrouter.ai/api/v1/models", 
    headers={"Authorization": f"Bearer {api_key}"}
).json())['data'])


token_cost_tally = 0.0

def client(model, sys_prompt, user_prompt, reasoning_effort="none"):
    assert model in models_set
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
        },
        data=json.dumps({
            "model": model,
            "reasoning": {"effort": reasoning_effort},
            "messages": [
                {
                    "role": "system",
                    "content": sys_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]
        })
    )
    return response


async def retry_max(lbd, rounds=5):
    for retry in range(rounds+1):
        try:
            return await lbd()
        except Exception as e:
            print(e)
            assert retry != rounds
    return None

async def _normalize_content(resp):
    global token_cost_tally
    try:
        token_cost_tally += resp['usage']['cost']
    except Exception as e:
        print(e)
    return str(resp['choices'][0]['message']['content'])

class RejectMode(Enum):
    NONE = 1
    LENGTH = 2
    VOTE = 3
    BOTH = 4

ASYNC_MERGE_RETRIES = 2
MERGE_SUM_EPS = 0.03
MERGE_MAX_EPS = 0.03

MAJ_VOTES = 3

merge_lock = asyncio.Lock()


# reject_mode = RejectMode.NONE
reject_mode = RejectMode.LENGTH
# reject_mode = RejectMode.VOTE
# reject_mode = RejectMode.BOTH

if reject_mode in [RejectMode.VOTE, RejectMode.BOTH]:
    import text_encoder
    text_encoder.model.eval()

async def _async_merge_summaries(summaries, model, merge_prompt, reasoning_effort="none"):
    async def one_try():
        user_content = "\n\n".join(f"SUMMARY_{i+1}:\n{s}" for i, s in enumerate(random.sample(summaries, len(summaries))))
        response = await asyncio.to_thread(client, model, merge_prompt, user_content, reasoning_effort=reasoning_effort)
        return await _normalize_content(response.json())
        
    sum_kids = sum(len(str(s)) for s in summaries)
    max_kid = max(len(str(s)) for s in summaries)
    async def length_bounded_try():
        for retry in range(ASYNC_MERGE_RETRIES):
            ret = await one_try()
            len_ret = len(str(ret))
            if len_ret < (1 + MERGE_SUM_EPS) * sum_kids and len_ret > (1 - MERGE_MAX_EPS) * max_kid:
                return ret
        return await one_try()

    async def majority_voting_try(base_try):
        cands = await asyncio.gather(*[base_try() for _ in range(MAJ_VOTES)])
        normalize = lambda v: v/np.linalg.norm(v)
        async with merge_lock:
            vecs = [text_encoder.model.encode(x) for x in cands]
            vecs = [normalize(v) for v in vecs]
            cent = normalize(sum(vecs))
            argmax = max(range(len(vecs)), key=lambda i: cent.dot(vecs[i]))
            return cands[argmax]

    if reject_mode == RejectMode.NONE:
        return await one_try()
    elif reject_mode == RejectMode.LENGTH:
        return await length_bounded_try()
    elif reject_mode == RejectMode.VOTE:
        return await majority_voting_try(one_try)
    else:
        return await majority_voting_try(length_bounded_try)
        
        

    
    

async def async_batch_merge(ss, model, merge_prompt, reasoning_effort="none"):
    get_tasks = lambda: [_async_merge_summaries(summaries, model, merge_prompt, reasoning_effort=reasoning_effort) for summaries in zip(*ss)] # ss = [s1s, s2s, ...]
    results = await retry_max(lambda: asyncio.gather(*get_tasks()))
    return results 

async def async_get_inits(posts, model, init_prompt, reasoning_effort="none"):
    user_contents = [f"POST:\n{post}" for post in posts]
    get_tasks = lambda: [asyncio.to_thread(client, model, init_prompt, user_content, reasoning_effort=reasoning_effort) for user_content in user_contents]

    async def get_inits():
        results = await retry_max(lambda: asyncio.gather(*get_tasks()))
        inits = [await _normalize_content(response.json()) for response in results]
        return inits

    inits = await retry_max(get_inits)
    return inits

async def async_batch_update_multiposts_properinit(summaries, posts, model, init_prompt, merge_prompt, merge_reasoning='medium') -> str:
    inits = await async_get_inits(posts, model, init_prompt)
    results = await async_batch_merge([summaries, inits], model, merge_prompt, reasoning_effort=merge_reasoning)
    return results


async def trim(s, model, trim_prompt, trim_thr, reasoning_effort="high"):
    if Counter(s)[' ']<=trim_thr:
        return s
    response = await asyncio.to_thread(client, model, 
          trim_prompt, 
          'SUMMARY:\n' + s,
          reasoning_effort=reasoning_effort)
    return await _normalize_content(response.json())
