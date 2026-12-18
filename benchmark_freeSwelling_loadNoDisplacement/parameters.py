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

    dict_user['dim_x'] = 150
    dict_user['dim_y'] = 150
    dict_user['dim_z'] = 150

    # ---------------------------------------------------------------------
    # selection of the ic

    # available: (homogeneous), 
    #            blob_bin, blob_trans_p05
    #            snake_trans_bin, snake_trans_grey
    dict_user['flag_ic'] = 'snake_trans_grey'

    # ----------------------------------
    # parameters for homogeneous
    if dict_user['flag_ic'] == 'homogeneous':
        dict_user['f_porosity'] = 0
        dict_user['f_anhydrite'] = 0.1
        dict_user['f_clay'] = 1-dict_user['f_porosity']-dict_user['f_anhydrite']

    # ----------------------------------
    # parameters for sphe_incl_anhydrite_porous_clay
    if dict_user['flag_ic'] == 'sphe_incl_anhydrite_porous_clay':
        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['w_int'] = m_size_mesh*3  
        
        # radius of the anhydrite inclusion 
        dict_user['radius'] = 0.4
        # pore of the clay material
        dict_user['f_pore_clay'] = 0.2

    # ----------------------------------
    # parameters for sphe_porous_incl_anhydrite
    if dict_user['flag_ic'] == 'sphe_porous_incl_anhydrite':
        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['w_int'] = m_size_mesh*3  
        
        # radius of the anhydrite inclusion 
        dict_user['radius'] = 0.45
        # pore of the clay material
        dict_user['f_pore_anhydrite'] = 0.4

    # ----------------------------------
    # parameters for porous_blob
    if dict_user['flag_ic'] == 'porous_blob':
        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['n_int'] = 3  
                
        # radius of the anhydrite inclusion 
        dict_user['blobiness'] = 10

        # volume fraction of the anhydrite
        dict_user['f_anhydrite'] = 0.8
        # pore of the material
        dict_user['f_pore'] = 0.

    # ----------------------------------
    # parameters for blob_bin
    if dict_user['flag_ic'] == 'blob_bin':
        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['n_int'] = 3  
                
        # affect the aspect of the blob 
        dict_user['blobiness'] = 1

    # ----------------------------------
    # parameters for blob_trans_p05
    if dict_user['flag_ic'] == 'blob_trans_p05':
        # affect the aspect of the blob
        dict_user['blobiness'] = 1

        # volume fraction of the anhydrite
        # between 0.25 and 0.75

    # ----------------------------------
    # parameters for snake_trans_bin
    if dict_user['flag_ic'] == 'snake_trans_bin':
        # number of snakes
        dict_user['number_snakes'] = 4

        # noise in the snake displacement 
        dict_user['noise'] = 3 # pixels

        # radius of the snake
        dict_user['radius_snake'] = 5

        # compute the mesh size
        m_size_mesh = (1/dict_user['dim_x']/3 + 1/dict_user['dim_y']/3 + 1/dict_user['dim_z']/3)
        # interface 
        dict_user['n_int'] = 3  

    # ----------------------------------
    # parameters for snake_trans_grey
    if dict_user['flag_ic'] == 'snake_trans_grey':
        # number of snakes
        dict_user['number_snakes'] = 4

        # noise in the snake displacement 
        dict_user['noise'] = 3 # pixels

        # radius of the snake
        dict_user['radius_snake'] = 5

        # amplitude of the snake
        dict_user['amplitude_snake'] = 0.05
          

    # ---------------------------------------------------------------------
    # volume fraction of the anhydrite
    dict_user['L_f_anhydrite'] = [0.6]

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

    # control in displacement 
    dict_user['control_macro'] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # hydration degrees to investigate
    dict_user['L_h'] = np.linspace(0.7, 1, 10)



    # ---------------------------------------------------------------------
    # outputs

    # vtk of the simulation
    dict_user['flag_vtk'] = False

    return dict_user, dict_sample