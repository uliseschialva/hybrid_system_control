import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.integrate import odeint
from numpy.linalg import *
import itertools
from tempfile import TemporaryFile
from time import time
# first, we compute the exponents and store them
# in a file from which they can be plotted

tiempo_inicial = time()
datos_lyapunov_nakano_VR = TemporaryFile()
###
rho = 0.1
q = 0.1
b = rho*(1.-q)
v_th = 1.0
V_R = np.array([q])
def E(P,t):
    x,y,s = P
    dx = rho*x+y
    dy = -x+rho*y
    ds = 1
    return [dx,dy,ds]
## function inverted with respect to x

def E_in(P,t):
    x,y,s = P
    dx = 1
    dy = (-x+rho*y)/(rho*x+y)
    ds = 1/(rho*x+y)
    return [dx,dy,ds]
## impact detection

tol = 10000
def loc(P0):# locate the intersection point
    j = 0
    while j<tol:
          t_k = P0[2]
          ti = np.linspace(t_k,t_k+0.005,100)
          soln = odeint(E,P0,ti)
          Q = soln[len(ti)-1,:]
          x = Q[0]
          if x<v_th:
             P0 = Q
             j = j+1
          else:
             xspan = np.linspace(x,v_th,2000)
             calc = odeint(E_in,Q,xspan)
             P0 = [v_th,calc[len(xspan)-1,1],
                   calc[len(xspan)-1,2]]
             j = tol
    return P0   
A = np.array([[rho,1],[-1,rho]])# matrix to be exponentiated
lya_VR = np.zeros(len(V_R))
K = 200
v0 = 0.25
d0 = 10**-8#original distance

#V_R variable
for j in range(len(V_R)):
    v_R = V_R[j]
    def salto(P):#reset rule
        x,y,s = P
        return [v_R,y+b,s]#
## search for impact times
    def Yt(v0,K):
        P0 = [v_R,v0,0]
        Yt = np.zeros((K,2))
        Yt[0,:]=[0,v0]# initial integration step
        k = 1
        while k<K:
           Q = loc(P0)
           Yt[k,:] = [Q[2],Q[1]]# first store t_k, then y_k
           P0 = salto(Q)
           k = k+1
        return Yt
#saltation matrix
    def Q(y):
        SM = [[-(rho*v_R+y+b)/(rho*v_th+y),0],
              [-(v_th-v_R+rho*b)/(rho*v_th+y),1]]
        return np.array(SM)
    def F(P,t):
        P = np.array(P)
        T = A.dot(P)
        return T
    P0 = [v_R,v0+d0]
    imp = Yt(v0,K)
    for i in range(1,K):
        tspan = np.linspace(imp[i-1,0],imp[i,0],1000)
        soln = odeint(F,P0,tspan)
        D0 = soln[len(tspan)-1,:]
        P0 = Q(imp[i,1]).dot(D0)
    lya_VR[j] = np.log(np.linalg.norm(D0)/d0)/imp[K-1,0]
###
np.savez_compressed('datos_lyapunov_nakano_VR.npz',
                    rho = rho, b = b, V_R = V_R,
                    lya_VR = lya_VR)
##
tiempo_final = time()
tiempo_total= tiempo_final-tiempo_inicial
print( 'el tiempo de ejecucion es (segundos)', tiempo_total)
###
