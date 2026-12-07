"""Task 1: synchronous value iteration, starting at zero."""
import numpy as np
from model import *

def run():
    eta=1e-10
    v=np.zeros(len(G)); history=[0.]
    while True:
        new=action_values(v).max(axis=1)
        delta=float(np.max(np.abs(new-v)))
        v=new; history.append(float(v[S0]))
        if delta<=eta: break
    greedy=action_values(v).argmax(axis=1)
    result={'eta':eta,'sweeps':len(history)-1,'delta':delta,'value_x0':float(v[S0]),'portfolio_x0':NAMES[greedy[S0]],'values':v.tolist(),'greedy':greedy.tolist(),'history':history}
    save('task1.json',result)
    plt=plot_setup(); plt.figure(figsize=(6.7,1.65))
    plt.plot(history,color='#174778');plt.xlabel('Sweep k');plt.ylabel('$v_k(x_0)$');plt.grid(alpha=.2)
    export_plot(plt,'value_iteration')
    print('Task 1:',result['sweeps'],result['value_x0'],result['portfolio_x0'])
    return result
if __name__=='__main__':run()
