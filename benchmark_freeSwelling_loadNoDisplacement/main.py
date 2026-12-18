#-------------------------------------------------------------------------------
#Librairies
#-------------------------------------------------------------------------------

import shutil, os, pickle
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# from own code
from parameters import get_parameters
from lib_ic import generateIC
from lib_numpy_to_vtk import write_vtk_structured_points, write_multiple_vtk_structured_points

# load the FFT solver
from fft_solver import adaptive_eyre_milton_thermoporoelasticity
solver = adaptive_eyre_milton_thermoporoelasticity
model = solver.__name__

#-------------------------------------------------------------------------------
#Functions
#-------------------------------------------------------------------------------

def mk_new_dir(foldername):
    '''
    Create a new folder (erase the preexisting, if it exists).
    '''
    if Path(foldername).exists():
        shutil.rmtree(foldername)
    os.mkdir(foldername)

#---------------------------------------

def rebuild_M_sample(dict_user, dict_sample):
    '''
    Rebuild the sample from the list of the mineral maps.
    '''
    # initialization of the sample
    M_sample = np.zeros_like(dict_sample['L_phi'][0])

    # iterate on the mesh
    for i_x in range(dict_user['dim_x']):
        for i_y in range(dict_user['dim_y']):
            for i_z in range(dict_user['dim_z']):
                for i_phi in range(len(dict_sample['L_phi'])):
                    M_sample[i_x, i_y, i_z] = M_sample[i_x, i_y, i_z] + i_phi*dict_sample['L_phi'][i_phi][i_x, i_y, i_z]

    return M_sample

#---------------------------------------

def bulk_modulus(μ, ν):
    '''
    Define the bulk modulus from the shear modulus and the Poisson's ratio.
    '''
    λ = first_lame_coefficient(μ, ν)
    return λ + 2.0 * μ / 3 

#---------------------------------------

def first_lame_coefficient(μ, ν):
    '''
    Compute the first Lame coefficient from the shear modulus and the Poisson's ratio.
    '''
    return 2.0 * μ * ν / (1.0 - 2.0 * ν)

#---------------------------------------

def shear_modulus(E, ν):
    '''
    Compute the shear modulus from the Young's modulus and the Poisson's ratio.
    '''
    return E / (2 * (1 + ν))

#---------------------------------------

def convert_to_tiff(field):
    '''
    convert a field into a .tiff compatible data
    '''
    if len(field.shape) == 3:
        return np.asarray(np.swapaxes(field, 0, 2), dtype=np.float32)
    else:
        return np.asarray(field, dtype=np.float32)

#-------------------------------------------------------------------------------
# User
#-------------------------------------------------------------------------------

dict_user, dict_sample = get_parameters()

#-------------------------------------------------------------------------------
# Initial conditions
#-------------------------------------------------------------------------------

# generate an artificial sample
generateIC(dict_user, dict_sample)

#-------------------------------------------------------------------------------
# Free swelling
#-------------------------------------------------------------------------------

print('Free swelling of the microstructure\n')

#---------------------------------------
# Preparation of the FFT

# assign Young modulus for the hydrating anhydrite
# gypsum = 30 GPa
# anhydrite = 90 GPa
E_hydrating = dict_user['h']*30 + (1-dict_user['h'])*90

# prepare the parameters for the FFT resolution
params = {}
# read the microstructures
params["L_φ"] = dict_sample['L_phi']
# define the constitutive parameters for the simulation
params["E"] = dict_user['E'].copy()
params["E"][1] = E_hydrating
params["ν"] = dict_user['nu'].copy()
params["biot"] = dict_user['biot'].copy()
params["alpha"] = dict_user['alpha'].copy()
params["μ"] = shear_modulus(params["E"], params["ν"])
params["κ"] = bulk_modulus(params["μ"], params["ν"])
# define the macroscopic solicitation
params["p_macro"] = np.array([0.0]) 
params["T_macro"] = np.array([dict_user['h']])
# control in stress
params["ε_macro"] = np.array([0, 0, 0, 0, 0, 0]) # initial guess
# define the tolerance for the resolution
params["e"] = dict_user['tol_fft']

#---------------------------------------
# FFT solver (control in stress)

# force first iteration
control_sigma_res = 2*dict_user['control_sigma_tol']
# user
c_fft = 1

# iteration on the residual for the stress control
while control_sigma_res > dict_user['control_sigma_tol']:

    print('Test n', c_fft)

    # call the FFT solver
    grid_sig, grid_eps = solver(**params)

    # compute the mean stress on the surfaces
    # xx
    sigma_macro_xx = 0
    sigma_macro_xx = sigma_macro_xx + np.sum(grid_sig[ 0, :, :, 0])/(dict_user['dim_y']*dict_user['dim_z'])/2
    sigma_macro_xx = sigma_macro_xx + np.sum(grid_sig[-1, :, :, 0])/(dict_user['dim_y']*dict_user['dim_z'])/2
    # yy
    sigma_macro_yy = 0
    sigma_macro_yy = sigma_macro_yy + np.sum(grid_sig[:,  0, :, 1])/(dict_user['dim_x']*dict_user['dim_z'])/2
    sigma_macro_yy = sigma_macro_yy + np.sum(grid_sig[:, -1, :, 1])/(dict_user['dim_x']*dict_user['dim_z'])/2
    # zz
    sigma_macro_zz = 0
    sigma_macro_zz = sigma_macro_zz + np.sum(grid_sig[:, :,  0, 2])/(dict_user['dim_x']*dict_user['dim_y'])/2
    sigma_macro_zz = sigma_macro_zz + np.sum(grid_sig[:, :, -1, 2])/(dict_user['dim_x']*dict_user['dim_y'])/2
    # xy
    sigma_macro_xy = 0
    # xz
    sigma_macro_xz = 0
    # yz
    sigma_macro_yz = 0
    # TODO

    # rebuild the macro stress
    sigma_macro_fft = np.array([sigma_macro_xx, sigma_macro_yy, sigma_macro_zz, sigma_macro_xy, sigma_macro_xz, sigma_macro_yz])
    # compute the distance to the target
    # target is [0, 0, 0, 0, 0, 0] -> control_sigma_vec = sigma_macro_fft
    control_sigma_res = np.linalg.norm(sigma_macro_fft)

    # user
    print('eps_macro :', params["ε_macro"])
    print('sigma_fft-sigma_macro :', np.round(sigma_macro_fft, 3))
    print('norm(sigma_fft-sigma_macro) :', np.round(control_sigma_res, 3), '/', dict_user['control_sigma_tol'], '\n')

    # update the FFT parameters
    params["ε_macro"] = params["ε_macro"] - dict_user['control_sigma_k']*(sigma_macro_fft)
    
    # increment the iteration
    c_fft = c_fft + 1

#---------------------------------------
# Read the mechanical strains

dict_sample['eps_macro_freeSwelling'] = params["ε_macro"].copy()

#-------------------------------------------------------------------------------
# Apply mechanical loading to retrieve no displacement
#-------------------------------------------------------------------------------

print('Applied opposite strain to retrieve isochoric configuration\n')

#---------------------------------------
# Preparation of the FFT

# assign Young modulus for the hydrating anhydrite
# gypsum = 30 GPa
# anhydrite = 90 GPa
E_hydrating = dict_user['h']*30 + (1-dict_user['h'])*90

# prepare the parameters for the FFT resolution
params = {}
# read the microstructures
params["L_φ"] = dict_sample['L_phi']
# define the constitutive parameters for the simulation
params["E"] = dict_user['E'].copy()
params["E"][1] = E_hydrating
params["ν"] = dict_user['nu'].copy()
params["biot"] = dict_user['biot'].copy()
params["alpha"] = dict_user['alpha'].copy()
params["μ"] = shear_modulus(params["E"], params["ν"])
params["κ"] = bulk_modulus(params["μ"], params["ν"])
# define the macroscopic solicitation
params["p_macro"] = np.array([0.0]) 
params["T_macro"] = np.array([0.0]) # no additional chemical dilatation/contraction
params["ε_macro"] = -dict_sample['eps_macro_freeSwelling'] # opposite of the free swelling
# /!\ read the strain in the free swelling, apply the opposite (modify?)
# define the tolerance for the resolution
params["e"] = dict_user['tol_fft']

#---------------------------------------
# FFT solver (control in displacement)

# call the FFT solver
grid_sig, grid_eps = solver(**params)

#---------------------------------------
# read stress

dict_sample['m_sigV_retrieveNoDisplacement'] = np.mean((grid_sig[..., 0]+grid_sig[..., 1]+grid_sig[..., 2])/3)
dict_sample['mS_sigV_retrieveNoDisplacement'] = np.mean((0.5*grid_sig[0,:,:, 0]+0.5*grid_sig[-1,:,:, 0]+\
                                                         0.5*grid_sig[:,0,:, 1]+0.5*grid_sig[:,-1,:, 1]+\
                                                         0.5*grid_sig[:,:,0, 2]+0.5*grid_sig[:,:,-1, 2])/3)
# user 
print()

#-------------------------------------------------------------------------------
# Confined swelling
#-------------------------------------------------------------------------------

print('Isochoric swelling\n')

#---------------------------------------
# Preparation of the FFT

# assign Young modulus for the hydrating anhydrite
# gypsum = 30 GPa
# anhydrite = 90 GPa
E_hydrating = dict_user['h']*30 + (1-dict_user['h'])*90

# prepare the parameters for the FFT resolution
params = {}
# read the microstructures
params["L_φ"] = dict_sample['L_phi']
# define the constitutive parameters for the simulation
params["E"] = dict_user['E'].copy()
params["E"][1] = E_hydrating
params["ν"] = dict_user['nu'].copy()
params["biot"] = dict_user['biot'].copy()
params["alpha"] = dict_user['alpha'].copy()
params["μ"] = shear_modulus(params["E"], params["ν"])
params["κ"] = bulk_modulus(params["μ"], params["ν"])
# define the macroscopic solicitation
params["p_macro"] = np.array([0.0]) 
params["T_macro"] = np.array([dict_user['h']])
params["ε_macro"] = np.array([0, 0, 0, 0, 0, 0])
# define the tolerance for the resolution
params["e"] = dict_user['tol_fft']

#---------------------------------------
# FFT solver (control in displacement)

# call the FFT solver
grid_sig, grid_eps = solver(**params)

#---------------------------------------
# Read the mechanical stress

dict_sample['m_sigV_confinedSwelling'] = np.mean((grid_sig[..., 0]+grid_sig[..., 1]+grid_sig[..., 2])/3)
dict_sample['mS_sigV_confinedSwelling'] = np.mean((0.5*grid_sig[0,:,:, 0]+0.5*grid_sig[-1,:,:, 0]+\
                                                   0.5*grid_sig[:,0,:, 1]+0.5*grid_sig[:,-1,:, 1]+\
                                                   0.5*grid_sig[:,:,0, 2]+0.5*grid_sig[:,:,-1, 2])/3)
  
#-------------------------------------------------------------------------------
# Compare the two configurations
#-------------------------------------------------------------------------------

# user
print()

print('free swelling + retrieve no strain')
print(f'{round(dict_sample['m_sigV_retrieveNoDisplacement'],3)} GPa (mean on the volume) - {round(dict_sample['mS_sigV_retrieveNoDisplacement'], 3)} GPa (mean on the surface)')

print('isochoric swelling')
print(f'{round(dict_sample['m_sigV_confinedSwelling'], 3)} GPa (mean on the volume) - {round(dict_sample['mS_sigV_confinedSwelling'], 3)} GPa (mean on the surface)')

# user
print('\nEnd of the simulation')
