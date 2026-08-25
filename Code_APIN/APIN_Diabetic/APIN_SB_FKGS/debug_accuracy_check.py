import pandas as pd
import numpy as np
from math import comb

def combination(n, r):
    return comb(n, r)

def caculateM(base):
    colum = len(base[0])
    row = len(base)
    M = np.zeros((row, colum - 1))
    for t1 in range(row):
        temp = 0
        for i in range(colum - 1):
            k = 0
            for t2 in range(row):
                if base[t1][i] == base[t2][i] and base[t1][colum - 1] == base[t2][colum - 1]:
                    k += 1
            M[t1][temp] = k / row
            temp += 1
    return M

def caculateA(base):
    colum = len(base[0])
    row = len(base)
    A = np.zeros((row, colum - 1))
    for r in range(row):
        temp = 0
        for c in range(colum - 1):
            s = sum(1 for rr in range(row) if base[r][c] == base[rr][c] and base[r][-1] == base[rr][-1])
            A[r][temp] = s / row
            temp += 1
    return A

def caculateB(base, A, M):
    colum = len(base[0])
    row = len(base)
    B = np.zeros((row, combination(3, colum - 1)))
    for r in range(row):
        temp = 0
        for a in range(0, colum - 3):
            for b in range(a + 1, colum - 2):
                for c in range(b + 1, colum - 1):
                    B[r][temp] = sum(A[r]) * min(M[r][a], M[r][b], M[r][c])
                    temp += 1
    return B

def caculateC(base, B):
    colum = len(base[0])
    row = len(base)
    cols = 2 * combination(3, colum - 1)
    C = np.zeros((row, cols))
    for r1 in range(row):
        temp = 0
        for i in range(2):
            for a in range(0, (colum - 3)):
                for b in range(a + 1, (colum - 2)):
                    for c in range(b + 1, (colum - 1)):
                        for r2 in range(row):
                            if base[r1][a] == base[r2][a] and base[r1][b] == base[r2][b] and base[r1][c] == base[r2][c] and base[r2][colum - 1] == i:
                                C[r1][temp] += B[r2][temp % combination(3, colum - 1)]
                        temp += 1
    return C

def FISA(base, C, lst):
    colum = len(base[0])
    row = len(base)
    cols = combination(3, (colum - 1))
    C0 = [0] * cols
    C1 = [0] * cols
    t = 0
    for a in range(0, colum - 3):
        for b in range(a + 1, colum - 2):
            for c in range(b + 1, colum - 1):
                for r in range(row-1):
                    if base[r][a] == lst[a] and base[r][b] == lst[b] and base[r][c] == lst[c] and base[r][colum-1] == 0:
                        C0[t] = C[r][t + 0 * cols]
                    if base[r][a] == lst[a] and base[r][b] == lst[b] and base[r][c] == lst[c] and base[r][colum-1] == 1:
                        C1[t] = C[r][t + 1 * cols]
                t += 1
    D0 = max(C0) + min(C0)
    D1 = max(C1) + min(C1)
    if D0 > 3*D1:
        return 0, D0/(D0+D1)
    else:
        return 1, D1/(D0+D1)

def Acc(A,B):
    result = sum(1 for i in range(len(A)) if int(A[i]) == int(B[i]))
    return round(result*100/len(A), 2)

df_train = pd.read_csv('train.csv')
df_test = pd.read_csv('test.csv')
train = df_train.values.tolist()
test = df_test.values.tolist()
A = caculateA(train)
M = caculateM(train)
B = caculateB(train, A, M)
C = caculateC(train, B)

preds = []
true = [row[-1] for row in test[:200]]
for row in test[:200]:
    y,_ = FISA(train, C, row)
    preds.append(y)
print('pred positives', sum(1 for v in preds if v==1), 'of', len(preds))
print('true positives', sum(1 for v in true if v==1), 'of', len(true))
print('accuracy', Acc(preds, true))
for label in [0,1]:
    print('pred ratio when true', label, sum(1 for i,v in enumerate(preds) if true[i]==label and v==1)/sum(1 for x in true if x==label) if sum(1 for x in true if x==label) else None)
