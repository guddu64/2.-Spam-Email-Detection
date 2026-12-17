#OBJECT ORIENTED WAY

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

x = np.linspace(1, 5, 10)
y = x**2

plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("y")
plt.show()

fig = plt.figure()

axis1 = fig.add_axes([0.2, 0.1, 1, 1])

axis1.plot(x, y)
axis1.set_xlabel("x")
axis1.set_ylabel("y")


axis2 = fig.add_axes([0.2, 0.1, 0.3,0.4])
axis2.plot(x, y)
axis2.set_xlabel("x")
axis2.set_ylabel("y")

plt.show()

print(axis1)
print(axis2)