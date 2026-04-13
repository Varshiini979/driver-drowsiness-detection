import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("drowsiness_log.csv")
data['Timestamp'] = pd.to_datetime(data['Timestamp'])

plt.figure()
plt.plot(data['Timestamp'], data['EAR'])
plt.title("EAR over Time")
plt.show()

plt.figure()
plt.plot(data['Timestamp'], data['MAR'])
plt.title("MAR over Time")
plt.show()

plt.figure()
plt.plot(data['Timestamp'], data['Score'])
plt.title("Score over Time")
plt.show()