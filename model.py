"""Shared finite binomial-market MDP; exact enumeration is evaluation only."""
from pathlib import Path
import os
import json
import csv
import numpy as np

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
G = np.arange(20., 60.)
L, X0, H, ALPHA, GAMMA = 20., 40., 60., .04, .95
S0 = int(X0-L)
P = np.linspace(.45, .72, 10)
UP, DOWN = np.full(10, .30), np.full(10, -.20)
D = np.zeros((4, 10))
D[0, 0] = 10
D[1, :] = 2
D[2, :] = 4
D[3, 9] = 50
NAMES = ['A', 'B', 'C', 'D']
FEAS = D.sum(axis=1)[None, :] <= G[:, None]

def build():
    bits = (np.arange(2**10)[:, None] >> np.arange(10)) & 1
    prob = np.prod(np.where(bits, P, 1-P), axis=1)
    gains = np.where(bits, UP, DOWN) @ D.T
    y = G[:, None, None] + gains[None, :, :]
    nxt = np.floor(y + 1e-10).astype(int)-int(L)
    terminal = (y < L-1e-10) | (y >= H-1e-10)
    nxt[terminal] = -1
    reward = np.einsum('swa,w->sa', 1-np.exp(-ALPHA*y), prob)
    transition = np.zeros((len(G), len(D), len(G)))
    exits = np.zeros((len(G), len(D), 2))
    for s in range(len(G)):
        for a in range(len(D)):
            valid = nxt[s, :, a] >= 0
            transition[s,a] = np.bincount(nxt[s,valid,a], weights=prob[valid], minlength=len(G))
            exits[s,a] = [prob[y[s,:,a] < L-1e-10].sum(), prob[y[s,:,a] >= H-1e-10].sum()]
    return reward, transition, exits

R, T, EXITS = build()

def policy_matrix(greedy, epsilon=0.):
    p = epsilon*FEAS/FEAS.sum(axis=1,keepdims=True)
    p[np.arange(len(G)), greedy] += 1-epsilon
    return p

def evaluate(policy):
    trans = np.einsum('sa,sat->st', policy, T)
    rewards = (policy*R).sum(axis=1)
    return np.linalg.solve(np.eye(len(G))-GAMMA*trans, rewards)

def action_values(v):
    return np.where(FEAS, R+GAMMA*np.einsum('sat,t->sa', T, v), -np.inf)

def step(s, a, rng):
    # Sample independent stock returns; never use the exact kernel for training.
    z = np.where(rng.random(10)<P, UP, DOWN)
    y = G[s] + D[a] @ z
    reward = 1-np.exp(-ALPHA*y)
    if y < L-1e-10: return -1, reward, 0
    if y >= H-1e-10: return -1, reward, 1
    return int(np.floor(y+1e-10)-L), reward, -1

def save(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2), encoding='utf-8')

def save_table(name, header, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

def plot_setup():
    os.environ.setdefault('MPLCONFIGDIR', str(OUT.parent / '.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False,'axes.spines.right':False})
    return plt

def export_plot(plt, name):
    plt.tight_layout()
    plt.savefig(OUT/(name+'.pdf'))
    plt.savefig(OUT/(name+'.png'), dpi=160)
    plt.close()
