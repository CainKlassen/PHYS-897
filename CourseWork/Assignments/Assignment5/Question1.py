# %% Cell 1: Initialization

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

casenames = {'cpl_control': 'cpl_1850_f19',
             'cpl_CO2ramp': 'cpl_CO2ramp_f19',
             'som_control': 'som_1850_f19',
             'som_2xCO2':   'som_1850_2xCO2',
            }
# The path to the THREDDS server, should work from anywhere
basepath = 'http://thredds.atmos.albany.edu:8080/thredds/dodsC/CESMA/'
# For better performance if you can access the roselab_rit filesystem (e.g. from JupyterHub)
# basepath = '/roselab_rit/cesm_archive/'
casepaths = {}

for name in casenames:
    casepaths[name] = basepath + casenames[name] + '/concatenated/'

# make a dictionary of all the CAM atmosphere output
atm = {}
for name in casenames:
    path = casepaths[name] + casenames[name] + '.cam.h0.nc'
    print('Attempting to open the dataset ', path)
    atm[name] = xr.open_dataset(path, decode_times=False)

# %% Cell 2: Global mean function

gw = atm['som_control'].gw

def global_mean(field, weight=gw):
    """
    Return the area-weighted global average of the input field

    :param field: the Xarray variable that contains values you wish to global average
    :param weight: Spatial weight
    :return: Weighted global average of the input field

    """
    return (field*weight).mean(dim=('lat','lon'))/weight.mean(dim='lat')

# %% Cell 3: AVG Energy Imbalance

#  Loop through the four simulations and produce the global mean timeseries of the net radiation
net_radiation_global = {}
for name in casenames:
    net_radiation_global[name] = global_mean(atm[name].FSNT - atm[name].FLNT)

# %% Cell 4: Plot of rolling average

days_per_year = 365.25
plt.close('all')
print("RUNNING UPDATED CELL")
fig, axes = plt.subplots(2,1,figsize=(10,8))
for name in casenames:
    if 'cpl' in name:
        ax = axes[0]
        ax.set_title('Fully coupled ocean')
    else:
        ax = axes[1]
        ax.set_title('Slab ocean')

    field = net_radiation_global[name]
    field_running = field.rolling(time=12, center=True).mean()
    line = ax.plot(field.time / days_per_year,
                   field,
                   label=name,
                   linewidth=0.75,
                   )
    ax.plot(field_running.time / days_per_year,
            field_running,
            color=line[0].get_color(),
            linewidth=2,
           )

    print(np.max(field_running))

for ax in axes:
    ax.legend();
    ax.set_xlabel('Years')
    ax.set_ylabel(rf"Net Radiation (ASR - OLR) [W m$^{{-2}}$]")
    ax.grid();
    ax.set_xlim(0,100)
fig.suptitle('Global mean net radiation in CESM simulations', fontsize=16);
fig.tight_layout()
plt.show()


# PART 2 -----------------------

# %% Cell 5: Final years average
clim_slice_slab = slice(-(10*12),None)
clim_slice_cpl = slice(-(20*12),None)

ASR_global = {}
OLR_global = {}
for name in casenames:
    if 'cpl' in name:
        ASR_global[name] = global_mean(atm[name].FSNT.isel(time=clim_slice_cpl))
        OLR_global[name] = global_mean(atm[name].FLNT.isel(time=clim_slice_cpl))
    else:
        ASR_global[name] = global_mean(atm[name].FSNT.isel(time=clim_slice_slab))
        OLR_global[name] = global_mean(atm[name].FLNT.isel(time=clim_slice_slab))

# %% Cell 6a: Plot final years average ASR

# Plot 1 ------------
fig1, axes1 = plt.subplots(2, 1, figsize=(10, 8))

for name in casenames:
    if 'cpl' in name:
        ax = axes1[0]
        ax.set_title('Fully coupled ocean')
    else:
        ax = axes1[1]
        ax.set_title('Slab ocean')

    field = ASR_global[name]

    # Shift the time coordinate so each simulation starts at year 0
    time_years = (field.time - field.time.isel(time=0)) / days_per_year

    field_running = field.rolling(time=12, center=True).mean()

    line = ax.plot(
        time_years,
        field,
        label=name,
        linewidth=0.75,
    )

    ax.plot(
        time_years,
        field_running,
        color=line[0].get_color(),
        linewidth=2,
    )

for ax in axes1:
    ax.legend()
    ax.set_xlabel('Years since beginning of final 20-year period')
    ax.set_ylabel(r"Global Average ASR [W m$^{-2}$]")
    ax.grid()
    ax.set_xlim(0, 20)

fig1.suptitle('Global mean ASR over the final 20 years of CESM simulations',
              fontsize=16)

fig1.tight_layout()
plt.show()

# %% Cell 6b: Plot final years average OLR

# Plot 2 -------------
fig1, axes1 = plt.subplots(2, 1, figsize=(10, 8))

for name in casenames:
    if 'cpl' in name:
        ax = axes1[0]
        ax.set_title('Fully coupled ocean')
    else:
        ax = axes1[1]
        ax.set_title('Slab ocean')

    field = OLR_global[name]

    # Shift the time coordinate so each simulation starts at year 0
    time_years = (field.time - field.time.isel(time=0)) / days_per_year

    field_running = field.rolling(time=12, center=True).mean()

    line = ax.plot(
        time_years,
        field,
        label=name,
        linewidth=0.75,
    )

    ax.plot(
        time_years,
        field_running,
        color=line[0].get_color(),
        linewidth=2,
    )

for ax in axes1:
    ax.legend()
    ax.set_xlabel('Years since beginning of final 20-year period')
    ax.set_ylabel(r"Global Average OLR [W m$^{-2}$]")
    ax.grid()
    ax.set_xlim(0, 20)

fig1.suptitle('Global mean OLR over the final 20 years of CESM simulations',
              fontsize=16)

fig1.tight_layout()
plt.show()

# %% Cell 7: Function for making map
# The map projection capabilities come from the cartopy package. There are many possible projections
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point

def make_map(field, title="", levels=8, colorbarlabel = None):
    '''input field should be a 2D xarray.DataArray on a lat/lon grid.
        Make a filled contour plot of the field, and a line plot of the zonal mean
    '''
    fig = plt.figure(figsize=(14,6))
    nrows = 10; ncols = 3
    mapax = plt.subplot2grid((nrows,ncols), (0,0), colspan=ncols-1, rowspan=nrows-1, projection=ccrs.Robinson())
    barax = plt.subplot2grid((nrows,ncols), (nrows-1,0), colspan=ncols-1)
    plotax = plt.subplot2grid((nrows,ncols), (0,ncols-1), rowspan=nrows-1)
    # add cyclic point so cartopy doesn't show a white strip at zero longitude
    wrap_data, wrap_lon = add_cyclic_point(field.values, coord=field.lon, axis=field.dims.index('lon'))
    cx = mapax.contourf(wrap_lon, field.lat, wrap_data, levels=levels, transform=ccrs.PlateCarree())
    mapax.set_global(); mapax.coastlines();
    plt.colorbar(cx, cax=barax, orientation='horizontal', label=colorbarlabel)
    plotax.plot(field.mean(dim='lon'), field.lat)
    plotax.set_xlabel("Zonal Mean " + colorbarlabel)
    plotax.set_ylabel('Latitude')
    plotax.grid()
    fig.suptitle(title, fontsize=16)
    plt.show()
    return fig, (mapax, plotax, barax), cx

# %% Cell 7: PART 5 Change in ASR Map
clim_slice_cpl = slice(-(20*12),None)

ASR_CO2ramp = atm['cpl_CO2ramp'].FSNT.isel(time=clim_slice_cpl)
ASR_control = atm['cpl_control'].FSNT.isel(time=clim_slice_cpl)

# Give both simulations a common time coordinate
common_time = np.arange(240)

ASR_CO2ramp = ASR_CO2ramp.assign_coords(time=common_time)
ASR_control = ASR_control.assign_coords(time=common_time)

# Calculate the difference
change_in_ASR = (ASR_CO2ramp - ASR_control).mean(dim='time')

make_map(change_in_ASR, title="Zonal Change In ASR For Final 20 Years In 2xCO2 Ramp VS Control",
         colorbarlabel="Change In ASR [W/m^2]")

# %% Cell 8: Change in clear sky ASR map
clim_slice_cpl = slice(-(20*12),None)

ASR_CO2ramp = atm['cpl_CO2ramp'].FSNTC.isel(time=clim_slice_cpl)
ASR_control = atm['cpl_control'].FSNTC.isel(time=clim_slice_cpl)

# Give both simulations a common time coordinate
common_time = np.arange(240)

ASR_CO2ramp = ASR_CO2ramp.assign_coords(time=common_time)
ASR_control = ASR_control.assign_coords(time=common_time)

# Calculate the difference
change_in_ASR = (ASR_CO2ramp - ASR_control).mean(dim='time')

make_map(change_in_ASR, title="Change In Clear Sky ASR For Final 20 Years In 2xCO2 Ramp VS Control",
         colorbarlabel="Change In ASR [W/m^2]")

# %% Cell 9: Map for OLR in Clear skies

clim_slice_cpl = slice(-(20*12),None)

OLR_CO2ramp = atm['cpl_CO2ramp'].FLNTC.isel(time=clim_slice_cpl)
OLR_control = atm['cpl_control'].FLNTC.isel(time=clim_slice_cpl)

# Give both simulations a common time coordinate
common_time = np.arange(240)

OLR_CO2ramp = OLR_CO2ramp.assign_coords(time=common_time)
OLR_control = OLR_control.assign_coords(time=common_time)

# Calculate the difference
change_in_OLR = (OLR_CO2ramp - OLR_control).mean(dim='time')

make_map(change_in_OLR, title="Zonal Change In Clear-Sky OLR For Final 20 Years In 2xCO2 Ramp VS Control",
         colorbarlabel="Change In OLR [W/m^2]")

# %% Cell 10: Map of net radiation in last 20 years

clim_slice_cpl = slice(-(20*12),None)

ASR_CO2ramp = atm['cpl_CO2ramp'].FSNTC.isel(time=clim_slice_cpl)
ASR_control = atm['cpl_control'].FSNTC.isel(time=clim_slice_cpl)
OLR_CO2ramp = atm['cpl_CO2ramp'].FLNTC.isel(time=clim_slice_cpl)
OLR_control = atm['cpl_control'].FLNTC.isel(time=clim_slice_cpl)

# Give both simulations a common time coordinate
common_time = np.arange(240)

ASR_CO2ramp = ASR_CO2ramp.assign_coords(time=common_time)
ASR_control = ASR_control.assign_coords(time=common_time)
OLR_CO2ramp = OLR_CO2ramp.assign_coords(time=common_time)
OLR_control = OLR_control.assign_coords(time=common_time)

N_CO2ramp = ASR_CO2ramp - OLR_CO2ramp
N_control = ASR_control - OLR_control

# Calculate change in net radiation
change_in_radiation = (N_CO2ramp - N_control).mean(dim='time')

# Calculate the difference
print(global_mean(change_in_radiation).values)

make_map(change_in_radiation, title="Change In Net Radiation For Clear-Skies In Final 20 Years In 2xCO2 Ramp VS Control",
         colorbarlabel="Change In Net Radiation [W/m^2]")