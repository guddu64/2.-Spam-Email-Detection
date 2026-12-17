# import matplotlib.pyplot as plt

# x = [1, 2, 3, 4, 5]
# y = [10, 20, 15, 30, 25]

# plt.plot(x, y)

# plt.title("My First Graph")
# plt.xlabel("X cord")
# plt.ylabel("Y cord")

# plt.show()



import matplotlib.pyplot as plt

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
marks = [45, 52, 60, 55, 75, 88]

#plt.plot(months, marks, marker="o")
plt.plot(
    months,
    marks,
    color="green",
    marker="o",
    linestyle="--",
    linewidth=2,
    markersize=8
)

plt.title("My Monthly Performance")
plt.xlabel("Month")
plt.ylabel("Marks")

plt.grid(True)
plt.show()