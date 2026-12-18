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

L_f_anhydrite_save = dict_user.pop('L_f_anhydrite')
flag_vtk_save = dict_user.pop('flag_vtk')

# iterate on f_anhydrite
for f_anhydrite in L_f_anhydrite_save:
    dict_user['f_anhydrite'] = f_anhydrite  

    print('\nSimulation for f_anhydrite = ', f_anhydrite)

    #-------------------------------------------------------------------------------
    # Prepare the simulation
    #-------------------------------------------------------------------------------

    # create a save folder 
    if dict_user['flag_ic'] == 'sphe_incl_anhydrite_porous_clay':
        folder_name = '0_DATA/'+dict_user['flag_ic']+'/100radius_anhydrite_'+str(int(100*dict_user['radius']))+\
                                                    '_100f_pore_clay_'+str(int(100*dict_user['f_pore_clay']))
    if dict_user['flag_ic'] == 'sphe_porous_incl_anhydrite':
        folder_name = '0_DATA/'+dict_user['flag_ic']+'/100radius_anhydrite_'+str(int(100*dict_user['radius']))+\
                                                    '_100f_pore_anhydrite_'+str(int(100*dict_user['f_pore_anhydrite']))
    if dict_user['flag_ic'] == 'porous_blob':
        i_simu = 1
        folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                    '_100f_pore_'+str(int(100*dict_user['f_pore']))+\
                                                    '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                    '_n_'+str(int(i_simu))
        while Path(folder_name).exists():
            i_simu = i_simu + 1
            folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                        '_100f_pore_'+str(int(100*dict_user['f_pore']))+\
                                                        '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                        '_n_'+str(int(i_simu))
    if dict_user['flag_ic'] == 'blob_bin':
        i_simu = 1
        folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                    '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                    '_n_'+str(int(i_simu))
        while Path(folder_name).exists():
            i_simu = i_simu + 1
            folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                        '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                        '_n_'+str(int(i_simu))
    if dict_user['flag_ic'] == 'blob_trans_p05':
            i_simu = 1
            folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                        '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                        '_n_'+str(int(i_simu))
            while Path(folder_name).exists():
                i_simu = i_simu + 1
                folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                            '_10blobiness_'+str(int(10*dict_user['blobiness']))+\
                                                            '_n_'+str(int(i_simu))
    if dict_user['flag_ic'] == 'snake_trans_bin':
                i_simu = 1
                folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                            '_radius_'+str(int(dict_user['radius_snake']))+\
                                                            '_n_'+str(int(i_simu))
                while Path(folder_name).exists():
                    i_simu = i_simu + 1
                    folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                                '_radius_'+str(int(dict_user['radius_snake']))+\
                                                                '_n_'+str(int(i_simu))
    if dict_user['flag_ic'] == 'snake_trans_grey':
                    i_simu = 1
                    folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                                '_radius_'+str(int(dict_user['radius_snake']))+\
                                                                '_100amplitude_'+str(int(100*dict_user['amplitude_snake']))+\
                                                                '_n_'+str(int(i_simu))
                    while Path(folder_name).exists():
                        i_simu = i_simu + 1
                        folder_name = '0_DATA/'+dict_user['flag_ic']+'/100f_anhydrite_'+str(int(100*dict_user['f_anhydrite']))+\
                                                                    '_radius_'+str(int(dict_user['radius_snake']))+\
                                                                    '_100amplitude_'+str(int(100*dict_user['amplitude_snake']))+\
                                                                    '_n_'+str(int(i_simu))
                                                                                                            

    # check that the folder does not exist
    if Path(folder_name).exists():
        flag_work = input("simulation data exist\nDo you want to erase it (1/0): ")
        if not int(flag_work) == 1:
            raise ValueError('simulation data exist and you do not want to erase it')
        shutil.rmtree(folder_name)

    # generate new folders for the simulation
    mk_new_dir('dict')
    mk_new_dir('result')

    # init trackers of the results
    dict_sample['L_grid_sig'] = []
    dict_sample['L_grid_eps'] = []
    dict_sample['L_m_sig_v'] = []
    dict_sample['L_mS_sig_v'] = []

    #-------------------------------------------------------------------------------
    # Initial conditions
    #-------------------------------------------------------------------------------

    # generate an artificial sample
    generateIC(dict_user, dict_sample)

    #-------------------------------------------------------------------------------
    # Iterate on the hydration
    #-------------------------------------------------------------------------------

    for h in dict_user['L_h']:
        # user
        print('\nHydration', round(h,2), f'({int((list(dict_user['L_h']).index(h)+1)/len(dict_user['L_h'])*100)} % of the simulation)')

        #-------------------------------------------------------------------------------
        # Preparation of the FFT
        #-------------------------------------------------------------------------------

        # assign Young modulus for the hydrating anhydrite
        # gypsum = 30 GPa
        # anhydrite = 90 GPa
        E_hydrating = h*30 + (1-h)*90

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
        params["T_macro"] = np.array([h])
        params["ε_macro"] = dict_user['control_macro'].copy()
        # define the tolerance for the resolution
        params["e"] = dict_user['tol_fft']

        #---------------------------------------
        # FFT solver (control in displacement)

        # call the FFT solver
        grid_sig, grid_eps = solver(**params)

        # save 
        dict_sample['L_grid_sig'].append(grid_sig)
        dict_sample['L_grid_eps'].append(grid_eps)

        #---------------------------------------
        # output

        # write the sample in a vtk file 
        #if dict_user['flag_vtk']:
        if flag_vtk_save:
            write_multiple_vtk_structured_points(filename='result/results_100h_'+str(int(100*h))+'.vtk',\
                                                    L_arrays=[np.transpose(rebuild_M_sample(dict_user, dict_sample), (2, 1, 0)),\
                                                            np.transpose(dict_sample['L_phi'][0], (2, 1, 0)),\
                                                            np.transpose(dict_sample['L_phi'][1], (2, 1, 0)),\
                                                            np.transpose(dict_sample['L_phi'][2], (2, 1, 0)),\
                                                            np.transpose(grid_eps[..., 0], (2, 1, 0)),\
                                                            np.transpose(grid_eps[..., 1], (2, 1, 0)),\
                                                            np.transpose(grid_eps[..., 2], (2, 1, 0)),\
                                                            np.transpose((grid_eps[..., 0]+grid_eps[..., 1]+grid_eps[..., 2]), (2, 1, 0)),\
                                                            np.transpose(grid_sig[..., 0], (2, 1, 0)),\
                                                            np.transpose(grid_sig[..., 1], (2, 1, 0)),\
                                                            np.transpose(grid_sig[..., 2], (2, 1, 0)),\
                                                            np.transpose((grid_sig[..., 0]+grid_sig[..., 1]+grid_sig[..., 2])/3, (2, 1, 0)),\
                                                            np.transpose(np.sqrt(0.5*((grid_sig[..., 0]-grid_sig[..., 1])**2+(grid_sig[..., 1]-grid_sig[..., 2])**2+(grid_sig[..., 2]-grid_sig[..., 0])**2)), (2, 1, 0)),\
                                                            ],\
                                                    L_names = ['sample', 'sample_pore', 'sample_anhydrite', 'sample_clay', 'eps_xx', 'eps_yy', 'eps_zz', 'eps_v', 'sig_xx', 'sig_yy', 'sig_zz', 'sig_p', 'sig_VM'],\
                                                    spacing=(1/dict_user['dim_x'], 1/dict_user['dim_y'], 1/dict_user['dim_z']),\
                                                    origin=(0.5/dict_user['dim_x'], 0.5/dict_user['dim_y'], 0.5/dict_user['dim_z'])) 

        # compute and save the mean stress
        dict_sample['L_m_sig_v'].append(np.mean((grid_sig[..., 0]+grid_sig[..., 1]+grid_sig[..., 2])/3))
        dict_sample['L_mS_sig_v'].append(np.mean((0.5*grid_sig[0,:,:, 0]+0.5*grid_sig[-1,:,:, 0]+\
                                                0.5*grid_sig[:,0,:, 1]+0.5*grid_sig[:,-1,:, 1]+\
                                                0.5*grid_sig[:,:,0, 2]+0.5*grid_sig[:,:,-1, 2])/3))

    #-------------------------------------------------------------------------------
    # close
    #-------------------------------------------------------------------------------

    # clean the dicts
    dict_sample.pop('L_grid_sig')
    dict_sample.pop('L_grid_eps')
    dict_sample.pop('L_phi')

    # plot
    fig, ax = plt.subplots(1,1, figsize=(16, 9))
    ax.plot(dict_user['L_h'], dict_sample['L_m_sig_v'], linewidth=6, color='r', label='m_volume')
    ax.plot(dict_user['L_h'], dict_sample['L_mS_sig_v'], linewidth=6, color='b', label='m_surface')
    ax.legend(fontsize=20)
    ax.set_xlabel('hydration (-)', fontsize=25)
    ax.set_ylabel('average of the mean stress (GPa)', fontsize=25)
    ax.tick_params(axis='both', width=4, length=6, labelsize=20)
    fig.tight_layout()
    fig.savefig('result/fig_hydration_mSigV.png')
    plt.close(fig)

    # save dict
    with open('dict/dict_user', 'wb') as handle:
        pickle.dump(dict_user, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open('dict/dict_sample', 'wb') as handle:
        pickle.dump(dict_sample, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # move to data
    os.mkdir(folder_name)
    shutil.copy('fft_solver.py', folder_name+'/fft_solver.py')
    shutil.copy('lib_ic.py', folder_name+'/lib_ic.py')
    shutil.copy('lib_numpy_to_vtk.py', folder_name+'/lib_numpy_to_vtk.py')
    shutil.copy('main.py', folder_name+'/main.py')
    shutil.copy('parameters.py', folder_name+'/parameters.py')
    shutil.move('result', folder_name+'/result')
    shutil.move('dict', folder_name+'/dict')

    # user
    print('\nEnd of the simulation')
