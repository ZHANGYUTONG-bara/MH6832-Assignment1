"""Task 3: first-visit MC with exploring starts and two fixed epsilon runs."""
import json
import numpy as np
from model import *

CHECKPOINTS=[100,1000,5000,20000,100000]
FEASIBLE=[np.flatnonzero(row) for row in FEAS]
PAIRS=np.argwhere(FEAS)

def choose(s,greedy,eps,rng):
    return int(rng.choice(FEASIBLE[s])) if eps and rng.random()<eps else int(greedy[s])

def train(kind,eps,seed,benchmark):
    rng=np.random.default_rng(seed)
    q=np.zeros(FEAS.shape);counts=np.zeros(FEAS.shape,dtype=np.int64)
    greedy=np.zeros(len(G),dtype=int);records=[];lengths=[]
    for n in range(1,CHECKPOINTS[-1]+1):
        if kind=='ES':s,a=map(int,PAIRS[rng.integers(len(PAIRS))])
        else:s=S0;a=choose(s,greedy,eps,rng)
        trajectory=[]
        while True:
            ns,r,_=step(s,a,rng);trajectory.append((s,a,r))
            if ns<0:break
            s=ns;a=choose(s,greedy,eps,rng)
        lengths.append(len(trajectory))
        returns=np.empty(len(trajectory));ret=0.
        for t in range(len(trajectory)-1,-1,-1):
            ret=trajectory[t][2]+GAMMA*ret;returns[t]=ret
        seen=set();visited=set()
        for t,(s,a,_) in enumerate(trajectory):
            visited.add(s)
            if (s,a) in seen:continue
            seen.add((s,a));counts[s,a]+=1
            q[s,a]+=(returns[t]-q[s,a])/counts[s,a]
        # Lowest action index breaks exact ties; only visited states improve.
        for s in visited:
            actions=FEASIBLE[s];greedy[s]=actions[np.argmax(q[s,actions])]
        if n in CHECKPOINTS:
            value=float(evaluate(policy_matrix(greedy,eps))[S0])
            records.append({'episodes':n,'value':value,'gap':benchmark-value,'greedy_x0':NAMES[greedy[S0]],'greedy':greedy.tolist()})
            print(kind,eps,n,'gap',round(benchmark-value,6),flush=True)
    return {'kind':kind,'epsilon':eps,'seed':seed,'checkpoints':records,'greedy':greedy.tolist(),'mean_training_length':float(np.mean(lengths)),'max_training_length':max(lengths),'visited_pairs':int((counts>0).sum()),'feasible_pairs':len(PAIRS),'q':q.tolist(),'counts':counts.tolist()}

def fresh_test(greedy,eps,seed,n=10000):
    rng=np.random.default_rng(seed);exit_counts=[0,0];lengths=[]
    for _ in range(n):
        s=S0;length=0
        while True:
            a=choose(s,greedy,eps,rng);s,_,exit_type=step(s,a,rng);length+=1
            if s<0:exit_counts[exit_type]+=1;break
        lengths.append(length)
    policy=policy_matrix(greedy,eps)
    trans=np.einsum('sa,sat->st',policy,T)
    fundamental=np.eye(len(G))-trans
    exact_exits=np.linalg.solve(fundamental,np.einsum('sa,sak->sk',policy,EXITS))[S0]
    exact_time=float(np.linalg.solve(fundamental,np.ones(len(G)))[S0])
    return {'N':n,'seed':seed,'low_fraction':exit_counts[0]/n,'high_fraction':exit_counts[1]/n,'mean_weeks':float(np.mean(lengths)),'se_weeks':float(np.std(lengths,ddof=1)/np.sqrt(n)),'exact_exit_fractions':exact_exits.tolist(),'exact_mean_weeks':exact_time}

def export_tables(result):
    rows = [[label,test['N'],test['seed'],test['low_fraction'],test['high_fraction'],test['mean_weeks']]
            for label,test in zip(['ES greedy','epsilon=0.05'],result['tests'])]
    save_table('table2.csv',['policy','N','seed','low_fraction','high_fraction','mean_weeks'],rows)
    curves = [[run['kind'],run['epsilon'],point['episodes'],point['value'],point['gap'],point['greedy_x0']]
              for run in result['runs'] for point in run['checkpoints']]
    save_table('learning_curves.csv',['method','epsilon','episodes','value_x0','gap','greedy_x0'],curves)

def run():
    benchmark=json.loads((OUT/'task2.json').read_text())['value_x0']
    runs=[train('ES',0.,683201,benchmark),train('epsilon',.05,683202,benchmark),train('epsilon',.20,683203,benchmark)]
    tests=[fresh_test(np.array(runs[i]['greedy']),runs[i]['epsilon'],683211+i) for i in [0,1]]
    result={'runs':runs,'tests':tests,'checkpoints':CHECKPOINTS}
    save('task3.json',result)
    export_tables(result)
    plt=plot_setup();plt.figure(figsize=(6.7,2.1))
    for run,label in zip(runs,['Exploring starts (greedy)',r'$\varepsilon=0.05$',r'$\varepsilon=0.20$']):
        plt.plot(CHECKPOINTS,[r['gap'] for r in run['checkpoints']],'o-',label=label,ms=3)
    plt.xscale('log');plt.xlabel('Training episodes n (log scale)');plt.ylabel('Optimality gap');plt.grid(alpha=.2);plt.legend(fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False)
    export_plot(plt,'exploration_sensitivity')
    print('Exit tests:',tests,flush=True)
    return result
if __name__=='__main__':run()
