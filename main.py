from utils import *
import utils
from summit import *
from naive import *
import prompts

async def exp1(trials=1, samples_per_group=50, model="openai/gpt-6-luna", dry_run=False, ratio=2, seed=42, trim_thr=16000, run_naive=True, print_final = True, log_dir='logs', docs_json = 'assets/20newsgroups/documents.jsonl', merge_reasoning='medium'):
    posts_20news = (list(json.loads(x) for x in open(docs_json, 'r', encoding='utf-8')))
    cats = sorted(set(p['category'] for p in posts_20news))
    print('group count', len(cats), flush=True)

    random.seed(seed)

    posts_with_groups = []
    for cat in cats:
        nxt = random.sample([p for p in posts_20news if p['category']==cat], samples_per_group)
        nxt = ["{}'group': {}, 'text': {}{}".format('{', cat, p['text'], '}') for p in nxt]
        posts_with_groups += nxt

    random.shuffle(posts_with_groups)
    
    if dry_run:
        posts_with_groups = posts_with_groups[:3]

    multi_posts_with_groups = None
    for _ in range(trials):
        nxt = random.sample(posts_with_groups,\
                            len(posts_with_groups))
        if multi_posts_with_groups == None:
            multi_posts_with_groups = [[x] for x in nxt]
        else:
            multi_posts_with_groups = [a+[x] for a, x in \
                                       zip(multi_posts_with_groups, nxt)]


    if run_naive:
        orig_mode = utils.reject_mode
        utils.reject_mode = RejectMode.NONE
        naive_res = await naive_alg(
                multi_posts_with_groups,
                model, 
                prompts.PER_GROUP_INIT_PROMPT,       
                prompts.get_per_group_merge_prompt(),
                prompts.get_per_group_trim_prompt(trim_thr), 
                trim_thr = trim_thr,
                seed=seed,
                log_dir=log_dir,
                merge_reasoning=merge_reasoning)
        utils.reject_mode = orig_mode
    
        json.dump(naive_res, open(f'{log_dir}/exp1_naive_{ratio}_{seed}_{trials}_{samples_per_group}_{(model if type(model)==str else model(0)).replace("/","-")}_{dry_run}_{time.time()}.json', 'w'))

        if print_final:
            for i, s in enumerate(naive_res):
                print('-----------------NAIVE ITER', i, '\n'+s)

    summit_res = await summit(ratio,
            multi_posts_with_groups,
            model, 
            prompts.PER_GROUP_INIT_PROMPT,       
            prompts.get_per_group_merge_prompt(ratio),
            prompts.get_per_group_trim_prompt(trim_thr), 
            trim_thr = trim_thr,
            seed=seed,
            log_dir=log_dir,
            merge_reasoning=merge_reasoning)


    json.dump(summit_res, open(f'{log_dir}/exp1_summit_{ratio}_{seed}_{trials}_{samples_per_group}_{(model if type(model)==str else model(0)).replace("/","-")}_{dry_run}_{time.time()}.json', 'w'))

    if print_final:
        for i, s in enumerate(summit_res):
            print('-----------------SUMMIT ITER', i, '\n'+s)


async def exp2(starting_blocks, group_id, trials=1, samples=100, model="openai/gpt-6-luna", dry_run=False, ratio=2, seed=42, trim_thr=16000, run_naive = True, log_dir='logs', print_final=True, docs_json = 'assets/20newsgroups/documents.jsonl', merge_reasoning='medium'):
    posts_20news = (list(json.loads(x) for x in open(docs_json, 'r', encoding='utf-8')))
    cats = sorted(set(p['category'] for p in posts_20news))

    random.seed(seed)

    cat = cats[group_id]
    print('category =', cat)
    posts_with_groups = random.sample([p for p in posts_20news if p['category']==cat], samples)
    posts_with_groups = ["{}'group': {}, 'text': {}{}".format('{', cat, p['text'], '}') for p in posts_with_groups]
    random.shuffle(posts_with_groups)
    
    if dry_run:
        posts_with_groups = posts_with_groups[:3]

    multi_posts_with_groups = None
    for _ in range(trials):
        nxt = random.sample(posts_with_groups, len(posts_with_groups))
        if multi_posts_with_groups == None:
            multi_posts_with_groups = [[x] for x in nxt]
        else:
            multi_posts_with_groups = [a+[x] for a, x in \
                                       zip(multi_posts_with_groups, nxt)]

    assert type(starting_blocks) in (list, tuple)
    print('block count', len(starting_blocks))
    starting_summary = "\n\n".join(starting_blocks)
    assert cat not in starting_summary


    if run_naive:
        orig_mode = utils.reject_mode
        utils.reject_mode = RejectMode.NONE
        naive_res = await naive_alg(
                multi_posts_with_groups,
                model, 
                prompts.PER_GROUP_INIT_PROMPT,       
                prompts.get_per_group_merge_prompt(),
                prompts.get_per_group_trim_prompt(trim_thr), 
                trim_thr = trim_thr,
                seed=seed,
                starting_summary=starting_summary,
                log_dir=log_dir,
                merge_reasoning=merge_reasoning)
        utils.reject_mode = orig_mode
    
        json.dump(naive_res, open(f'{log_dir}/exp2_naive_{ratio}_{seed}_{trials}_{samples}_{group_id}_{(model if type(model)==str else model(0)).replace("/","-")}_{dry_run}_{time.time()}.json', 'w'))
        if print_final:
            for i, s in enumerate(naive_res):
                print('-----------------NAIVE ITER', i, '\n'+s)

    summit_res = await summit(ratio,
            multi_posts_with_groups,
            model, 
            prompts.PER_GROUP_INIT_PROMPT,       
            prompts.get_per_group_merge_prompt(ratio),
            prompts.get_per_group_trim_prompt(trim_thr), 
            trim_thr = trim_thr,
            seed=seed,
            starting_summary=starting_summary,
            log_dir=log_dir,
            merge_reasoning=merge_reasoning)

    json.dump(summit_res, open(f'{log_dir}/exp2_summit_{reject_mode}_{ratio}_{seed}_{trials}_{samples}_{group_id}_{(model if type(model)==str else model(0)).replace("/","-")}_{dry_run}_{time.time()}.json', 'w'))

    if print_final:
        for i, s in enumerate(summit_res):
            print('-----------------SUMMIT ITER', i, '\n'+s)
    


async def exp3(dry_run=False, ratio=2, model="openai/gpt-6-luna", log_dir='logs', docs_json = 'assets/20newsgroups/documents.jsonl', embs_npy = 'assets/20newsgroups/embeddings.npy', merge_reasoning='medium'):
    posts_20news = (list(json.loads(x) for x in open(docs_json, 'r', encoding='utf-8')))
    vecs_20news = np.load(embs_npy)
    cats = sorted(set(p['category'] for p in posts_20news))
    postvec_20news = [d | {'vec': v} for d, v in zip(posts_20news, vecs_20news)]
    
    import text_encoder


    exp3_lock = asyncio.Lock()

    
    async def test_naive_cat(cat, seed=42, test_only=True, mode='naive'):
        random.seed(seed)
        postvec_of_cat = [pv for pv in postvec_20news if pv['category']==cat]
        if len(postvec_of_cat)>400:
            postvec_of_cat = random.sample(postvec_of_cat, 400)
        if test_only:
            postvec_of_cat = [pv for pv in postvec_of_cat if pv['split']=='test']

        if dry_run:
            postvec_of_cat = postvec_of_cat[:3]  
    
        print(cat, len(postvec_of_cat))
    
        centroid = sum(pv['vec'] for pv in postvec_of_cat)
        centroid /= (np.linalg.norm(centroid) + 1e-18)
    
        north = random.choice(postvec_of_cat)['vec'] - centroid
        north /= (np.linalg.norm(north) + 1e-18)
    
        near_to_far = list(map(lambda x: x['text'], sorted(postvec_of_cat, key=lambda x: centroid.dot(x['vec']), reverse=True))) # big dot to small dot 
        far_to_near = list(reversed(near_to_far))
        
        north_to_south = list(map(lambda x: x['text'], sorted(postvec_of_cat, key=lambda x: north.dot(x['vec']), reverse=True))) # big dot to small dot 
        rand_order = list(map(lambda x: (x['text'], x['vec']), random.sample(postvec_of_cat, len(postvec_of_cat))))




        vecs = [x[1] for x in rand_order]
        nv = [sum(vecs[:10]), sum(vecs[-10:])]
        for i in range(len(nv)):
            nv[i] /= np.linalg.norm(nv[i])
            
        rand_order = [x[0] for x in rand_order]
    
        method = naive_alg if mode=='naive' else \
                    lambda *args, **kwargs: summit(ratio, *args, **kwargs) 
        res = await method(
            [[a,b,c,d] for a,b,c,d in zip(near_to_far, far_to_near, north_to_south, rand_order)],
            model, 
            prompts.BASE_INIT_PROMPT,       
            prompts.get_base_merge_prompt(ratio),
            prompts.get_base_trim_prompt(), 
            trim_thr = 3000,
            seed=seed,
            log_dir=log_dir,
            merge_reasoning=merge_reasoning)

        if dry_run:
            print(res)

        async with exp3_lock:
            vec_res = text_encoder.model.encode(res)    
            to_save = np.vstack([centroid, north, vec_res])
            np.save(f'{log_dir}/exp3_test_{mode}_cat_{cat}_{seed}_{time.time()}_{mode}.npy', to_save)
    
            headers = ['near * cent', 'far * cent', 'near * far', 'nres * cent', '(nres-cent) * north_unit', 'rand * cent']
            near, far, nres, rand = vec_res
            vals = [near.dot(centroid), far.dot(centroid), near.dot(far), nres.dot(centroid), (nres-centroid).dot(north), rand.dot(centroid)]
            for h, v in zip(headers, vals):
                print(h, v)
        return vec_res, nv



    rep = 10 if not dry_run else 2
    lsm_tasks = [test_naive_cat(cats[5], mode='lsm') for _ in range(rep)]
    lsm_results = await asyncio.gather(*lsm_tasks)
    
    orig_mode = utils.reject_mode
    utils.reject_mode = RejectMode.NONE
    naive_tasks = [test_naive_cat(cats[5]) for _ in range(rep)]
    naive_results = await asyncio.gather(*naive_tasks)
    utils.reject_mode = orig_mode

    def calc_result(results):
        assert results[0][0].__len__() == 4
        nears = sum(r[0] for r, nv in results)
        fars = sum(r[1] for r, nv in results)
        rands = sum(r[-1] for r, nv in results)
        nears /= np.linalg.norm(nears)
        fars /= np.linalg.norm(fars)
        rands /= np.linalg.norm(rands)
        nv = results[0][-1]
        return nears.dot(fars), rands.dot(nears), rands.dot(fars), rands.dot(nv[0]), rands.dot(nv[1]) 
    
    print('naive:', calc_result(naive_results)) 
    print('lsm:', calc_result(lsm_results))
        

if __name__ == '__main__':

    # exp1
    def run_exp1(run_naive, **kwargs):
        asyncio.run(exp1(trials=10, samples_per_group=10, trim_thr=16000, run_naive=run_naive, print_final=False, log_dir='logs_ablation', merge_reasoning='medium', **kwargs))
    # exp2
    def run_exp2(run_naive, **kwargs):
        asyncio.run(exp2(FOUR_BLOCK_SUMMARY_TODO_FILL_ME, RANDOM_CLASS_TODO_FILL_ME, trials=10, samples=100, run_naive = run_naive, log_dir = 'logs_ablation', print_final=False, merge_reasoning='medium', **kwargs)) 
    # exp3
    def run_exp3(**kwargs):
        asyncio.run(exp3(dry_run=False, log_dir='logs_ablation', merge_reasoning='medium', **kwargs))
        
    run_exp1(True)
    run_exp2(True)
    run_exp3()
        