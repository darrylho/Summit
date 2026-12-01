from utils import *
import utils

async def summit_parallel( # parallelized from bottom up for faster experiments
    ratio,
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
    merge_reasoning = 'medium'):
    
    if type(model)==str:
        _univ_model = str(model)
        model_of_depth = lambda d: _univ_model
    else:
        model_of_depth = model
        del model
    
    count, batch_size = len(multi_posts), len(multi_posts[0])
    print(count, batch_size)
    
    random.seed(seed)

    if log != None: # for restart from partial progress
        assert type(log)==dict
    else:
        log = dict()

    if starting_summary != None:
        assert type(starting_summary) == str
        
    lsm_nodes = []


    def get_kids(l, r, ratio=ratio):
        siz = r-l+1
        assert siz>1
        level = 0
        while ratio**(level+1)<siz:
            level += 1
        # ratio ** (level+1) >= siz, ratio ** level < siz
        ret = []
        block = ratio**level
        while r-l+1 >= block:
            ret.append((l, l+block-1))
            l += block
        if r-l+1>0:
            ret.append((l, r))
        return ret
    
    def lsm(l, r, d):
        nonlocal lsm_nodes
        nonlocal log
            
        lsm_nodes.append((l, r, d))
        if l == r:
            return

        for a, b in get_kids(l, r, ratio=ratio):
            lsm(a, b, d+1)

    lsm(0, count-1, 0)

    
    with tqdm(total=len(lsm_nodes)) as pbar:
        lsm_nodes.sort(key=lambda p: -p[-1]) # depth dec
        assert lsm_nodes[-1] == (0, count-1, 0)
        
        
        for d in range(lsm_nodes[0][-1], -1, -1):
            cur_nodes_singleton = [o for o in lsm_nodes if o[-1] == d and o[0] == o[1]]
            cur_nodes_merging = [o for o in lsm_nodes if o[-1] == d and o[0] != o[1]]
            cur_nodes = cur_nodes_singleton + cur_nodes_merging


            model = model_of_depth(d)
            print('depth/model', d, model, flush=True)
            
            if cur_nodes[-1] in log:
                pbar.update(len(cur_nodes))
                continue 

            def get_tasks():
                singleton_tasks = [async_batch_update_multiposts_properinit(
                                    ['' for _ in range(batch_size)], 
                                    multi_posts[l], 
                                    model, 
                                    init_prompt,
                                    merge_prompt,
                                    ) for (l, r, d) in cur_nodes_singleton]
                
                merging_tasks = [async_batch_merge(
                                [
                                    [log[(a, b, d+1)][i] for i in range(batch_size)]
                                    for a, b in get_kids(l, r, ratio=ratio)
                                ],
                                model,
                                merge_prompt,\
                                reasoning_effort=merge_reasoning,
                                ) for (l, r, d) in (cur_nodes_merging)]
                
                tasks = singleton_tasks + merging_tasks
                return tasks
            
            
            results = await retry_max(lambda: asyncio.gather(*get_tasks()))
            
            trimmed = [(await retry_max(lambda: asyncio.gather(*[trim(s, model, trim_prompt, trim_thr) for s in r]))) for r in results]
            
            for o, r in zip(cur_nodes, results):
                pbar.update(1)
                if starting_summary != None and (o[0], o[1]) == (0, 0):
                    log[o] = [starting_summary]*batch_size
                else:
                    log[o] = r
                
    ret = [log[(0, count-1, 0)][i] for i in range(batch_size)]
    
    log = {str(k): v for k, v in log.items()} # to make json eat tuples
    
    json.dump(log, open(f'{log_dir}/summit_para_{merge_reasoning}_{reject_mode}_{ratio}_{seed}_{count}_{batch_size}_{model.replace("/","-")}_{time.time()}_{utils.token_cost_tally}.json', 'w'))
            
    log = dict()

    print('summit cost:', utils.token_cost_tally, flush=True)
    utils.token_cost_tally = 0.0
    
    return ret



async def summit_serial(
    ratio, 
    multi_posts, 
    model, 
    init_prompt,       
    merge_prompt,
    trim_prompt, 
    trim_thr = 3000,
    seed=42,
    log = None,
    starting_summary = None,
    log_dir = 'logs'):
    
    assert type(model)==str # cant support by depth cuz depth is inverted from parallel ver
        
    count, batch_size = len(multi_posts), len(multi_posts[0])
    print(count, batch_size)

    if log != None: # for restart from partial progress
        assert type(log)==defaultdict
    else:
        log = defaultdict(list)

    log_progress = lambda: sum((ratio**l)*len(v) for l, v in log.items())
        
    for i, multi_post in (pbar := tqdm(enumerate(multi_posts), total=len(multi_posts))):
        if i < log_progress():
            continue
        assert i==log_progress()
            
        log[0].append(await async_batch_update_multiposts_properinit([''] * batch_size, multi_post, model, init_prompt, merge_prompt))


        for l in sorted(log.keys()):
            if len(log[l])==ratio:
                summaries = await async_batch_merge(log[l], model, merge_prompt)
                summaries = await retry_max(lambda: asyncio.gather(*\
                                         [trim(s, model, trim_prompt, trim_thr) for s in summaries]))
                log[l+1].append(summaries)
                del log[l]

    summaries = None
    for l in sorted(log.keys()):
        cur_list = log[l]
        if summaries != None:
            cur_list.append(summaries)
        assert len(cur_list)>=1
        summaries = await async_batch_merge(cur_list, model, merge_prompt)
        summaries = await retry_max(lambda: asyncio.gather(*\
                                   [trim(s, model, trim_prompt, trim_thr) for s in summaries]))

    log = {k: v for k, v in log.items()}
    json.dump(log, open(f'{log_dir}/summit_serial_{ratio}_{seed}_{count}_{batch_size}_{model.replace("/","-")}_{time.time()}.json', 'w'))
    
    log = defaultdict(list)
    return summaries



async def summit(*args, mode='parallel', **kwargs):
    print('ratio', args[0], mode, 'mode')
    return await (summit_serial if mode == 'serial' else summit_parallel)(*args, **kwargs)



