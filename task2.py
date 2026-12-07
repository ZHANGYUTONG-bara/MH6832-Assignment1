"""Task 2: exact linear-system evaluation; retain incumbent on a tie."""
import numpy as np
from model import *

def export_table(result):
    rows = [[int(G[s])]+[NAMES[result['policies'][j][s]] for j in [0,1,-1]] for s in [0,10,20,39]]
    save_table('table1.csv',['wealth','initial','after_first_improvement','final'],rows)
    print('Table 1 (wealth, initial, first improvement, final):',rows)

def run():
    greedy=np.zeros(len(G),dtype=int)
    histories=[];policies=[];residuals=[]
    while True:
        pol=policy_matrix(greedy); v=evaluate(pol)
        histories.append(float(v[S0])); policies.append(greedy.tolist())
        q=action_values(v)
        residuals.append(float(np.max(np.abs(v-(pol*R).sum(1)-GAMMA*np.einsum('sa,sat,t->s',pol,T,v)))))
        best=q.argmax(1)
        improved=np.where(q.max(1)-q[np.arange(len(G)),greedy]>1e-12,best,greedy)
        if np.array_equal(improved,greedy):break
        greedy=improved
    means=D @ (P*UP+(1-P)*DOWN)
    variances=D**2 @ (P*(1-P)*(UP-DOWN)**2)
    result={'value_x0':float(v[S0]),'values':v.tolist(),'greedy':greedy.tolist(),'history':histories,'policies':policies,'evaluation_residual':max(residuals),'tie_tolerance':1e-12,'gain_means':means.tolist(),'gain_variances':variances.tolist()}
    save('task2.json',result)
    export_table(result)
    plt=plot_setup();plt.figure(figsize=(6.7,1.65))
    plt.plot(range(len(histories)),histories,'o-',color='#174778');plt.xticks(range(len(histories)));plt.xlabel('Policy round j (initial policy: j=0)');plt.ylabel('$v_{\\pi_j}(x_0)$');plt.grid(alpha=.2)
    export_plot(plt,'policy_iteration')
    print('Task 2:',len(histories),'rounds;',result['value_x0'],'residual',result['evaluation_residual'])
    return result
if __name__=='__main__':run()
