# this file is used to inform the main code about the parameters of the simulation.
# authors: Alexandre Sac-Morane, alexandre.sac-morane@enpc.fr

#------------------------------------------------------------------------------------------------------------------------------------------ #
# Librairies
#------------------------------------------------------------------------------------------------------------------------------------------#

import numpy as np

#------------------------------------------------------------------------------------------------------------------------------------------ #
# Parameters
#------------------------------------------------------------------------------------------------------------------------------------------#

def get_parameters():
    '''
    Define the parameters used in the simulation.
    '''
    # initialize the dictionaries
    dict_user = {}
    dict_sample = {}

    # ---------------------------------------------------------------------
    # Mesh description
    # an unit cell of 1-1-1 is considered

    dict_user['dim_x'] = 100
    dict_user['dim_y'] = 100
    dict_user['dim_z'] = 100

    # compute the mean size of the mesh
    if dict_user['dim_z'] == 1:
        m_size_mesh = (0.5*1/dict_user['dim_x'] + 0.5*1/dict_user['dim_y'])
    else :
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)

    # ---------------------------------------------------------------------
    # Grain geometry definition

    # size of the grain
    dict_user['radius'] = 0.3

    # number of mesh in the interface
    n_int = 3
    # the interface thickness
    dict_user['w_int'] = m_size_mesh*n_int

    # ---------------------------------------------------------------------
    # first-layer algorithm

    # number of increments
    dict_user['n_ite'] = 1

    # save the current increment
    dict_sample['i_ite'] = 1

    # method for the remaping
    # trimesh, pyvista  
    dict_user['method_construction_new_map'] = 'pyvista'

    # ---------------------------------------------------------------------
    # FFT simulation 
    
    # define the constitutive parameters for the simulation
    # 0: pore
    # 1: rock
    dict_user['E'] =  np.array([  1,   1])
    dict_user['nu'] = np.array([0.0, 0.3])
    dict_user['biot'] =        [  0,   0]
    dict_user['alpha'] =       [  0,   1]
    dict_user['alpha0'] = dict_user['alpha'].copy()

    # define the hydration increment
    dict_user['dhyd_ite'] = np.array([1])

    # define the tolerance for the resolution
    dict_user['tol_fft'] = 0.001

    # control in stress or in displacement
    dict_user['L_flag_control_stress'] = [True, True, True, False, False, False]
    dict_user['flag_control_stress'] = np.array(dict_user['L_flag_control_stress']).any()
    # control in stress
    if dict_user['flag_control_stress']:
        # tolerance
        dict_user['control_sigma_tol'] = 1e-3
        # proportional corrector
        dict_user['control_sigma_k'] = 0.5
    # control in stress if L_flag is True
    # control in displacement if L_flag is False 
    dict_user['control_macro'] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # ---------------------------------------------------------------------
    # output
    
    # FFT results (strain, stress, displacement)
    dict_user['flag_data_tiff'] = False

    # pp the displacement reconstruction (Brisard, 2017)
    dict_user['flag_print_un_mesh'] = False 

    # verify the volumetric deformation in the hydrating phase
    dict_user['flag_check_eps_vol'] = False

    # interpolation error during the interpolation of the next mesh from the previous one
    dict_user['flag_print_plot_error_interpolation'] = False 

    # ---------------------------------------------------------------------
    # trackers initialization

    # volume of the phase 1
    dict_sample['L_vol_phi1'] = []
    # check the volume of the phase 1
    dict_sample['L_vol_phi1_expected'] = []
    # volume of control
    dict_sample['L_vol_unit'] = []

    # hydration
    dict_sample['L_hyd'] = []

    # performance computing
    # fft, def_disp, int_mesh, prep_step, total
    dict_sample['L_tac_tic'] = [0, 0, 0, 0, 0]

    # ---------------------------------------------------------------------
    # outputs

    return dict_user, dict_sample