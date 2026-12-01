from utils import *
import utils


async def naive_alg(
    multi_posts, 
    model, 
    init_prompt,       
    merge_prompt,
    trim_prompt, 
    trim_thr = 3000,
    seed=42,
    log = None,
    starting_summary = None,
    log_dir = 'logs', 
    merge_reasoning='medium'):
    

    count, batch_size = len(multi_posts), len(multi_posts[0])
    print(count, batch_size)

    if log != None: # for restart from partial progress
        assert type(log)==list
    else:
        log = []

    if starting_summary == None:
        summaries = ["" for _ in range(batch_size)]
    else:
        assert type(starting_summary)==str
        summaries = [starting_summary]*batch_size
        count -= 1
        multi_posts = multi_posts[1:]
    
    for i, multi_post in (pbar := tqdm(enumerate(multi_posts), total=len(multi_posts))):         
        if i < len(log):
            summaries = [(s[-1] if type(s)==tuple else s) for s in log[-1]]
            continue
        pbar.set_description('wc ' + '/'.join(map(str, (Counter(s)[' '] for s in summaries))))

        summaries = await retry_max(lambda: async_batch_update_multiposts_properinit(summaries, multi_post, model, init_prompt, merge_prompt, merge_reasoning=merge_reasoning))
        
        async def trim(s):
            if Counter(s)[' ']<=trim_thr:
                return s
            response = await asyncio.to_thread(client, model, 
                  trim_prompt, 
                  'SUMMARY:\n' + s,
                  reasoning_effort="high")
            return (s, response.json()['choices'][0]['message']['content'])

        trimmed = await retry_max(lambda: asyncio.gather(*[trim(s) for s in summaries]))
        
        log.append([x for x in trimmed])
        summaries = [(s[-1] if type(s)==tuple else s) for s in log[-1]]

    json.dump(log, open(f'{log_dir}/log_absdrp_{seed}_{count}_{batch_size}_{model.replace("/","-")}_{time.time()}_{utils.token_cost_tally}.json', 'w'))
    log = []
    
    print('naive cost:', utils.token_cost_tally, flush=True)
    utils.token_cost_tally = 0.0
        
    return summaries

