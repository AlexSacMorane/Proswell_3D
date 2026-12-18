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

    # ---------------------------------------------------------------------
    # selection of the ic

    # available: (homogeneous), 
    #            blob_bin
    dict_user['flag_ic'] = 'blob_bin'

    # ----------------------------------
    # parameters for blob_bin
    if dict_user['flag_ic'] == 'blob_bin':
        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['n_int'] = 3  
                
        # affect the aspect of the blob 
        dict_user['blobiness'] = 1

    # ---------------------------------------------------------------------
    # volume fraction of the anhydrite
    dict_user['f_anhydrite'] = 0.6

    # ---------------------------------------------------------------------
    # FFT simulation 
    
    # define the constitutive parameters for the simulation
    # 0: pore
    # 1: hydrating anhydrite
    # 2: clay
    dict_user['E'] =     np.array([  0,  None,  26])
    dict_user['nu'] =    np.array([0.0,   0.3, 0.3])
    dict_user['biot'] =  np.array([  1,     0,   0]) # not used but requested by the fft solver
    dict_user['alpha'] = np.array([  0, 0.5/3,   0])

    # define the tolerance for the resolution
    dict_user['tol_fft'] = 0.001

    # hydration degree to investigate
    dict_user['h'] = 1

    # tolerance for the control in stress
    dict_user['control_sigma_tol'] = 1e-3
    # proportional corrector
    dict_user['control_sigma_k'] = 0.01

    return dict_user, dict_sample