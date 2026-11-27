# %% Cell 1: Imports and initialization
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from climlab import constants as const
from climlab.solar.insolation import daily_insolation

from climlab.solar.orbital import OrbitalTable
from matplotlib.pyplot import legend

# %% Cell 2: Question 1 - Plotting Daily Insolation
days = np.arange(0., 1., 0.001) * const.days_per_year

Qequator = daily_insolation(0, days)
Q45 = daily_insolation(45, days)
QNorthpole = daily_insolation(90, days)

plt.figure()
plt.plot(days, Qequator, label="Equator")
plt.plot(days, Q45, label=f"45 $^o$")
plt.plot(days, QNorthpole, label=f"North Pole")

plt.title("Daily Average Solar Insolation For Three Distinct Latitudes", fontweight="bold")
plt.xlabel("Days Since January 1st")
plt.ylabel(r"Insolation [$W/m^2$]")
plt.xlim([0, 365])
plt.ylim([0, np.max(QNorthpole) + 20])
plt.legend()
plt.show()

# %% Cell 3: Question 2 - Plotting Daily Insolation 10,000 years ago
orbit = OrbitalTable.interp(kyear = -10)
days = np.arange(0., 1., 0.001) * const.days_per_year

Qequator = daily_insolation(0, days, orbit)
Q45 = daily_insolation(45, days, orbit)
QNorthpole = daily_insolation(90, days, orbit)

plt.figure()
plt.plot(days, Qequator, label="Equator")
plt.plot(days, Q45, label=f"45 $^o$")
plt.plot(days, QNorthpole, label=f"North Pole")
plt.title("Daily Average Solar Insolation For Three Distinct Latitudes \n 10kYears Ago", fontweight="bold")
plt.xlabel("Days Since January 1st")
plt.ylabel(r"Insolation [$W/m^2$]")
plt.xlim([0, 365])
plt.ylim([0, np.max(QNorthpole) + 20])
plt.legend()
plt.show()

# %% Cell 4: Question 2 bonus - Difference between then and now
orbit = OrbitalTable.interp(kyear = -10)
days = np.arange(0., 1., 0.001) * const.days_per_year

Qequatornow = daily_insolation(0, days)
Q45now = daily_insolation(45, days)
QNorthpolenow = daily_insolation(90, days)

Qequatorthen = daily_insolation(0, days, orbit)
Q45then = daily_insolation(45, days, orbit)
QNorthpolethen = daily_insolation(90, days, orbit)

print(Q45now.mean(dim = 'day').values)
print(Q45then.mean(dim = 'day').values)

Qequator = Qequatornow - Qequatorthen
QNorthpole = QNorthpolenow - QNorthpolethen
Q45 = Q45now - Q45then

plt.figure()
plt.plot(days, Qequator, label="Equator")
plt.plot(days, Q45, label=f"45 $^o$")
plt.scatter(days, QNorthpole, label=f"North Pole", s=3)
plt.title("Change In Solar Insolation For Three Distinct Latitudes \n Over The Last 10k Years", fontweight="bold")
plt.xlabel("Days Since January 1st")
plt.ylabel(r"Change In Insolation [$W/m^2$]")
#plt.xlim([0, 365])
#plt.ylim([0, np.max(QNorthpole) + 20])
plt.legend()
plt.show()

# %% Cell 5: Latitude dependant average solar insolation
days = np.arange(0., 1., 0.001) * const.days_per_year
lats = np.arange(-90, 90, 0.1)

Q_global = xr.concat(
    [daily_insolation(lat, days) for lat in lats],
    dim=xr.DataArray(lats, dims="lat", name="lat")
)

Avg_Q_global = Q_global.mean(dim = 'day')

# %% Cell 6: Plot average insolation
plt.figure()

plt.plot(lats, Avg_Q_global.values, label="Present Day")

plt.title("Average Annual Solar Insolation At Different Latitudes", fontweight="bold")
plt.xlabel(r"Latitude [$^o$]")
plt.ylabel(r"Average Solar Insolation [$W/m^2$]")
plt.grid()
plt.legend()
plt.show()

# %% Cell 7: Plot equilibrium temperature
alpha = 0.2986
tau = 0.61
sigma = const.sigma

Teq = ( (1-alpha)*Avg_Q_global/(tau*sigma) )**(1/4) - 273.15

plt.figure()

plt.plot(lats, Teq, label="Present Day")

plt.title("Effective Equilibrium Temperatures At Different Latitudes", fontweight="bold")
plt.xlabel(r"Latitude [$^o$]")
plt.ylabel(r"Equilibrium Temperature [$^oC$]")
plt.grid()
plt.legend()
plt.show()