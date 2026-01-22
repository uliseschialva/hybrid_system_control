import numpy as np
import matplotlib.pyplot as plt
from tempfile import TemporaryFile
import math 
from scipy.interpolate import griddata
import matplotlib as mpl
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from collections import OrderedDict


loaded = np.load('datos_lyapunov_nakano_VR.npz')

V_R = loaded['V_R']
lya_VR = loaded['lya_VR']
rho = loaded['rho']

my_dpi = 96
plt.figure(figsize=(1200/my_dpi, 500/my_dpi), dpi=my_dpi)
plt.plot(V_R,lya_VR,linewidth=1.5)
plt.ylabel('$\lambda_{\max}$', size = 20)
plt.xlabel('$v_R$',size = 16)
plt.ylim(-0.1,1)
plt.grid()

plt.show()
