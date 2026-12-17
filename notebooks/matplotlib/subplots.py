import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

x = np.linspace(1,5,10)
y = x**2

plt.plot(x,y)
plt.xlabel("x")
plt.ylabel("y")


plt.subplot(2,2,1)
plt.subplot(2,3,4)
plt.show()