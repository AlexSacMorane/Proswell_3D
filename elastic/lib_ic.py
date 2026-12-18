# this file is used to describe the initial conditions.
# authors: Alexandre Sac-Morane, alexandre.sac-morane@enpc.fr

#------------------------------------------------------------------------------------------------------------------------------------------ #
# Librairies
#------------------------------------------------------------------------------------------------------------------------------------------#

import skfmm
import numpy as np
import porespy as ps

#------------------------------------------------------------------------------------------------------------------------------------------ #
# Functions
#------------------------------------------------------------------------------------------------------------------------------------------#

def generateIC(dict_user, dict_sample):
    '''
    Select the method to generate the sample
    '''
    # homogeneous
    if dict_user['flag_ic'] == 'homogeneous':
        homogeneous(dict_user, dict_sample)
    # sphe_incl_anhydrite_porous_clay
    if dict_user['flag_ic'] == 'sphe_incl_anhydrite_porous_clay':
        sphe_incl_anhydrite_porous_clay(dict_user, dict_sample)
    # sphe_porous_incl_anhydrite
    if dict_user['flag_ic'] == 'sphe_porous_incl_anhydrite':
        sphe_porous_incl_anhydrite(dict_user, dict_sample)
    # porous_blob
    if dict_user['flag_ic'] == 'porous_blob':
        porous_blob(dict_user, dict_sample)
    # blob_bin
    if dict_user['flag_ic'] == 'blob_bin':
        blob_bin(dict_user, dict_sample)
    # blob_trans_p05
    if dict_user['flag_ic'] == 'blob_trans_p05':
        blob_trans_p05(dict_user, dict_sample)
    # snake_trans
    if dict_user['flag_ic'] == 'snake_trans_bin':
        snake_trans_bin(dict_user, dict_sample)
    # snake_trans_grey
    if dict_user['flag_ic'] == 'snake_trans_grey':
        snake_trans_grey(dict_user, dict_sample)

#------------------------------------------------------------------------------------------------------------------------------------------#

def homogeneous(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    The minerals and pore fraction are distributed in a homogeneous manner in the sample. 
    '''
    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # anhydrite
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # clay
                                    ])

    # check the input
    if dict_user['f_clay']+dict_user['f_porosity']+dict_user['f_anhydrite'] != 1:
        raise ValueError('Check the inputs: sum of f should be 1')
            
    # assign values
    dict_sample['L_phi'][0][:,:,:] = dict_user['f_porosity']
    dict_sample['L_phi'][1][:,:,:] = dict_user['f_anhydrite']
    dict_sample['L_phi'][2][:,:,:] = dict_user['f_clay']


    # do not work with FFT
    raise ValueError('Do not work as the FFT requires heterogeneities')

#------------------------------------------------------------------------------------------------------------------------------------------#

def sphe_incl_anhydrite_porous_clay(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    A spherical inclusion for the anhydrite into a porous clay
    '''
    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # anhydrite
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # clay
                                    ])

    # iterate on the mesh
    for i_x in range(dict_user['dim_x']):
        x_i = (i_x+0.5)/dict_user['dim_x']
        for i_y in range(dict_user['dim_y']):
            y_i = (i_y+0.5)/dict_user['dim_y']
            for i_z in range(dict_user['dim_z']):
                z_i = (i_z+0.5)/dict_user['dim_z']

                # compute the distance to the center
                sdf = dict_user['radius'] - np.linalg.norm(np.array([0.5, 0.5, 0.5])-np.array([x_i, y_i, z_i]))

                # determine the gray scale
                if sdf > dict_user['w_int']/2: # inside the grain
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = 0 # pore
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = 1 # anhydrite
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = 0 # clay
                elif sdf < -dict_user['w_int']/2: # outside the grain
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = dict_user['f_pore_clay']   # pore
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = 0                          # anhydrite
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = 1-dict_user['f_pore_clay'] # clay
                else : # in the interface
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = (1 - (0.5 + sdf/dict_user['w_int']))*dict_user['f_pore_clay'] # pore   
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = 0.5 + sdf/dict_user['w_int'] # anhydrite    
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = (1 - (0.5 + sdf/dict_user['w_int']))*(1 - dict_user['f_pore_clay']) # clay    

                # verify 
                if abs(dict_sample['L_phi'][0][i_x, i_y, i_z]+dict_sample['L_phi'][1][i_x, i_y, i_z]+dict_sample['L_phi'][2][i_x, i_y, i_z] - 1) > 0.01 :
                    raise ValueError('Error in the IC generation')

#------------------------------------------------------------------------------------------------------------------------------------------#

def sphe_porous_incl_anhydrite(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    A spherical porous inclusion for the anhydrite into a clay
    '''
    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # anhydrite
                                     np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # clay
                                    ])

    # iterate on the mesh
    for i_x in range(dict_user['dim_x']):
        x_i = (i_x+0.5)/dict_user['dim_x']
        for i_y in range(dict_user['dim_y']):
            y_i = (i_y+0.5)/dict_user['dim_y']
            for i_z in range(dict_user['dim_z']):
                z_i = (i_z+0.5)/dict_user['dim_z']

                # compute the distance to the center
                sdf = dict_user['radius'] - np.linalg.norm(np.array([0.5, 0.5, 0.5])-np.array([x_i, y_i, z_i]))

                # determine the gray scale
                if sdf > dict_user['w_int']/2: # inside the grain
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = dict_user['f_pore_anhydrite'] # pore
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = 1-dict_user['f_pore_anhydrite'] # anhydrite
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = 0 # clay
                elif sdf < -dict_user['w_int']/2: # outside the grain
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = 0 # pore
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = 0 # anhydrite
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = 1 # clay
                else : # in the interface
                    dict_sample['L_phi'][0][i_x, i_y, i_z] = (0.5 + sdf/dict_user['w_int'])*dict_user['f_pore_anhydrite'] # pore   
                    dict_sample['L_phi'][1][i_x, i_y, i_z] = (0.5 + sdf/dict_user['w_int'])*(1-dict_user['f_pore_anhydrite']) # anhydrite    
                    dict_sample['L_phi'][2][i_x, i_y, i_z] = (1 - (0.5 + sdf/dict_user['w_int'])) # clay    

                # verify 
                if abs(dict_sample['L_phi'][0][i_x, i_y, i_z]+dict_sample['L_phi'][1][i_x, i_y, i_z]+dict_sample['L_phi'][2][i_x, i_y, i_z] - 1) > 0.01 :
                    raise ValueError('Error in the IC generation')

#------------------------------------------------------------------------------------------------------------------------------------------#

def porous_blob(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    The blob is used to generate the distribution of the mineral
    The pore is homogeneous is the sample
    '''
    # generate the pattern of the anhydrite
    M_anhydrite_brut = ps.generators.blobs(shape = [dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']],\
                                           porosity = dict_user['f_anhydrite'],\
                                           blobiness = dict_user['blobiness'],\
                                           periodic = True)
    
    # Extension of the sample (considering the periodic condition)
    # this operation is conducted on the 3 axes
    M_anhydrite_brut_extended = np.zeros((dict_user['dim_x']+2*dict_user['n_int'], dict_user['dim_y']+2*dict_user['n_int'], dict_user['dim_z']+2*dict_user['n_int']))
    # main sample
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut
    # periodicity -x
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[-dict_user['n_int']:, :, :]
    # periodicity +x
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:dict_user['n_int'], :, :]
    # periodicity -y
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], :dict_user['n_int'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:, -dict_user['n_int']:, :]
    # periodicity +y
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:, :dict_user['n_int'], :]
    # periodicity -z
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], :dict_user['n_int']] = M_anhydrite_brut[:, :, -dict_user['n_int']:]
    # periodicity +z
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:, :, :dict_user['n_int']]

    # periodicity -x-y-z
    M_anhydrite_brut_extended[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']] = M_anhydrite_brut[-dict_user['n_int']:, -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity -x-y+z
    M_anhydrite_brut_extended[:dict_user['n_int'], :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[-dict_user['n_int']:, -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity -x+y-z
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_anhydrite_brut[-dict_user['n_int']:, :dict_user['n_int'], -dict_user['n_int']:]
    # periodicity -x+y+z
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[-dict_user['n_int']:, :dict_user['n_int'], :dict_user['n_int']]
    # periodicity +x-y-z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], :dict_user['n_int']] = M_anhydrite_brut[:dict_user['n_int'], -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity +x-y+z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:dict_user['n_int'], -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity +x+y-z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_anhydrite_brut[:dict_user['n_int'], :dict_user['n_int'], -dict_user['n_int']:]
    # periodicity +x+y+z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']]

    # compute the sdf on the extended sample
    M_sd_extended = skfmm.distance(M_anhydrite_brut_extended-0.5, dx = np.array([1, 1, 1]))

    # extract the sdf for the original sample
    M_sd = M_sd_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']]

    # Compute the microstructure
    M_anhydrite_pp = np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))
    for i_x in range(dict_user['dim_x']):
        for i_y in range(dict_user['dim_y']):
            for i_z in range(dict_user['dim_z']):
                if M_sd[i_x, i_y, i_z] > dict_user['n_int']/2: # inside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 1
                elif M_sd[i_x, i_y, i_z] < -dict_user['n_int']/2: # outside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 0
                else : # in the interface
                    M_anhydrite_pp[i_x, i_y, i_z] = 0.5 + M_sd[i_x, i_y, i_z]/dict_user['n_int']

    # recompute the volume fraction of the anhydrite
    dict_user['f_anhydrite_pp'] = np.mean(M_anhydrite_pp)

    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.ones((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))*dict_user['f_pore'], # pore
                                     M_anhydrite_pp*(1-dict_user['f_pore']), # anhydrite
                                     (1-M_anhydrite_pp)*(1-dict_user['f_pore']), # clay
                                    ])

#------------------------------------------------------------------------------------------------------------------------------------------#

def blob_bin(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    The blob is used to generate the distribution of the mineral
    '''
    # generate the pattern of the anhydrite
    M_anhydrite_brut = ps.generators.blobs(shape = [dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']],\
                                           porosity = dict_user['f_anhydrite'],\
                                           blobiness = dict_user['blobiness'],\
                                           periodic = True)
    
    # Extension of the sample (considering the periodic condition)
    # this operation is conducted on the 3 axes
    M_anhydrite_brut_extended = np.zeros((dict_user['dim_x']+2*dict_user['n_int'], dict_user['dim_y']+2*dict_user['n_int'], dict_user['dim_z']+2*dict_user['n_int']))
    # main sample
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut
    # periodicity -x
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[-dict_user['n_int']:, :, :]
    # periodicity +x
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:dict_user['n_int'], :, :]
    # periodicity -y
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], :dict_user['n_int'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:, -dict_user['n_int']:, :]
    # periodicity +y
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_anhydrite_brut[:, :dict_user['n_int'], :]
    # periodicity -z
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], :dict_user['n_int']] = M_anhydrite_brut[:, :, -dict_user['n_int']:]
    # periodicity +z
    M_anhydrite_brut_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:, :, :dict_user['n_int']]

    # periodicity -x-y-z
    M_anhydrite_brut_extended[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']] = M_anhydrite_brut[-dict_user['n_int']:, -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity -x-y+z
    M_anhydrite_brut_extended[:dict_user['n_int'], :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[-dict_user['n_int']:, -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity -x+y-z
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_anhydrite_brut[-dict_user['n_int']:, :dict_user['n_int'], -dict_user['n_int']:]
    # periodicity -x+y+z
    M_anhydrite_brut_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[-dict_user['n_int']:, :dict_user['n_int'], :dict_user['n_int']]
    # periodicity +x-y-z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], :dict_user['n_int']] = M_anhydrite_brut[:dict_user['n_int'], -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity +x-y+z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:dict_user['n_int'], -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity +x+y-z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_anhydrite_brut[:dict_user['n_int'], :dict_user['n_int'], -dict_user['n_int']:]
    # periodicity +x+y+z
    M_anhydrite_brut_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_anhydrite_brut[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']]

    # compute the sdf on the extended sample
    M_sd_extended = skfmm.distance(M_anhydrite_brut_extended-0.5, dx = np.array([1, 1, 1]))

    # extract the sdf for the original sample
    M_sd = M_sd_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']]

    # Compute the microstructure
    M_anhydrite_pp = np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))
    for i_x in range(dict_user['dim_x']):
        for i_y in range(dict_user['dim_y']):
            for i_z in range(dict_user['dim_z']):
                if M_sd[i_x, i_y, i_z] > dict_user['n_int']/2: # inside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 1
                elif M_sd[i_x, i_y, i_z] < -dict_user['n_int']/2: # outside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 0
                else : # in the interface
                    M_anhydrite_pp[i_x, i_y, i_z] = 0.5 + M_sd[i_x, i_y, i_z]/dict_user['n_int']

    # recompute the volume fraction of the anhydrite
    dict_user['f_anhydrite_pp'] = np.mean(M_anhydrite_pp)

    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     M_anhydrite_pp, # anhydrite
                                     1-M_anhydrite_pp, # clay
                                    ])

#------------------------------------------------------------------------------------------------------------------------------------------#

def blob_trans_p05(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    The blob is used to generate the distribution of the mineral
    the probability p05 is translated to control the volume fraction of the anhydrite
    '''
    # check the input
    if dict_user['f_anhydrite'] < 0.25 or dict_user['f_anhydrite'] >= 0.75:
        raise ValueError('Check the inputs: f_anhydrite should be between 0.25 and 0.75')
    # compute p05
    p05 = 3/2-2*dict_user['f_anhydrite']
    
    # generate the pattern of the anhydrite
    M_p_anhydrite = ps.generators.blobs(shape = [dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']],\
                                        blobiness = dict_user['blobiness'],\
                                        periodic = True, porosity = None)
    
    # Compute the microstructure
    M_anhydrite_pp = M_p_anhydrite.copy()
    # iterate on the mesh
    for i_x in range(dict_user['dim_x']):
        for i_y in range(dict_user['dim_y']):
            for i_z in range(dict_user['dim_z']):
                if M_p_anhydrite[i_x, i_y, i_z] <= p05: 
                    M_anhydrite_pp[i_x, i_y, i_z] = 0.5*M_p_anhydrite[i_x, i_y, i_z]/p05
                else :
                    M_anhydrite_pp[i_x, i_y, i_z] = 0.5+0.5*(M_p_anhydrite[i_x, i_y, i_z]-p05)/(1-p05)

    # recompute the volume fraction of the anhydrite
    dict_user['f_anhydrite_pp'] = np.mean(M_anhydrite_pp)

    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     M_anhydrite_pp, # anhydrite
                                     1-M_anhydrite_pp, # clay
                                    ])
    
#------------------------------------------------------------------------------------------------------------------------------------------#

def snake_trans_bin(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    A snake is used to generate the distribution of the anhydrite.
    A transverse isotropy is generated in the sample.
    '''
    # generate the sample
    M_bin = np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))
    # init the position of the snake
    L_center_snake = None
    count = 0
    # the snake crawls until the anhydrite fraction is reached
    while np.sum(M_bin)/(dict_user['dim_x']*dict_user['dim_y']*dict_user['dim_z']) < dict_user['f_anhydrite']:
        if L_center_snake is None:
            # generate a random position for the head of the snake
            L_center_snake = []
            for i_snake in range(dict_user['number_snakes']):
                if i_snake%2 == 0:
                    # face x-
                    center_snake = np.array([0, np.random.rand()*dict_user['dim_x'], np.random.rand()*dict_user['dim_y']])
                elif i_snake%2 == 1:
                    # face y-
                    center_snake = np.array([np.random.rand()*dict_user['dim_x'], 0, np.random.rand()*dict_user['dim_z']])
                center_snake = center_snake.astype(int)
                L_center_snake.append(center_snake)
        else:
            for i_snake in range(dict_user['number_snakes']):
                center_snake = L_center_snake[i_snake]
                if i_snake%2 == 0:
                    displacement = np.array([1+dict_user['noise'], np.random.randint(0,2*dict_user['noise']+1), np.random.randint(0,2*dict_user['noise']+1)])
                elif i_snake%2 == 1:
                    displacement = np.array([np.random.randint(0,2*dict_user['noise']+1), 1+dict_user['noise'], np.random.randint(0,2*dict_user['noise']+1)])
                displacement.astype(int)
                displacement = displacement - np.array([dict_user['noise'], dict_user['noise'], dict_user['noise']])
                center_snake = center_snake + displacement
                # consider the periodic condition
                # (x-axis)
                if center_snake[0] >= dict_user['dim_x'] :
                    center_snake[0] = center_snake[0] - dict_user['dim_x']
                if center_snake[0] < 0 :
                    center_snake[0] = center_snake[0] + dict_user['dim_x']
                # (y-axis)
                if center_snake[1] >= dict_user['dim_y'] :
                    center_snake[1] = center_snake[1] - dict_user['dim_y']
                if center_snake[1] < 0 :
                    center_snake[1] = center_snake[1] + dict_user['dim_y']
                # (z-axis)
                if center_snake[2] >= dict_user['dim_z'] :
                    center_snake[2] = center_snake[2] - dict_user['dim_z']
                if center_snake[2] < 0 :
                    center_snake[2] = center_snake[2] + dict_user['dim_z']
                # update
                L_center_snake[i_snake] = center_snake

        # count the number of steps
        count += 1
        if count % 500 == 0:
            print("Step n", count, " Current anhydrite fraction:", round(np.sum(M_bin)/(dict_user['dim_x']*dict_user['dim_y']*dict_user['dim_z']),2),'/', dict_user['f_anhydrite'])
        # generate the anhydrite fraction
        for i_snake in range(dict_user['number_snakes']):
            center_snake = L_center_snake[i_snake]
            for i_x in range(int(center_snake[0]-dict_user['radius_snake']-1), int(center_snake[0]+dict_user['radius_snake']+2)):
                for i_y in range(int(center_snake[1]-dict_user['radius_snake']-1), int(center_snake[1]+dict_user['radius_snake']+2)):
                    for i_z in range(int(center_snake[2]-dict_user['radius_snake']-1), int(center_snake[2]+dict_user['radius_snake']+2)):
                        # compute the distance
                        dist = np.sqrt((i_x-center_snake[0])**2 + (i_y-center_snake[1])**2 + (i_z-center_snake[2])**2)
                        # if the distance is lower than the radius, assign 0 to the voxel
                        if dist < dict_user['radius_snake']:
                            # periodic condition (x-axis)
                            if i_x >= dict_user['dim_x'] :
                                i_x_p = i_x - dict_user['dim_x']
                            elif i_x < 0 :
                                i_x_p = i_x + dict_user['dim_x']
                            else :
                                i_x_p = i_x
                            # periodic condition (y-axis)
                            if i_y >= dict_user['dim_y'] :
                                i_y_p = i_y - dict_user['dim_y']
                            elif i_y < 0 :
                                i_y_p = i_y + dict_user['dim_y']
                            else :
                                i_y_p = i_y
                            # periodic condition (z-axis)
                            if i_z >= dict_user['dim_z'] :
                                i_z_p = i_z - dict_user['dim_z']
                            elif i_z < 0 :
                                i_z_p = i_z + dict_user['dim_z']
                            else :
                                i_z_p = i_z
                            # assign
                            M_bin[i_x_p, i_y_p, i_z_p] = 1

    #-------------------------------------------------------------------------------
    # Compute the sdf 
    #-------------------------------------------------------------------------------

    print("Compute the sdf")

    # Extension of the sample (considering the periodic condition)
    # this operation is conducted on the 3 axes
    M_bin_extended = np.zeros((dict_user['dim_x']+2*dict_user['n_int'], dict_user['dim_y']+2*dict_user['n_int'], dict_user['dim_z']+2*dict_user['n_int']))
    # main sample
    M_bin_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_bin
    # periodicity -x
    M_bin_extended[:dict_user['n_int'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_bin[-dict_user['n_int']:, :, :]
    M_bin_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']] = M_bin[:dict_user['n_int'], :, :]
    # periodicity -z
    M_bin_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], :dict_user['n_int']] = M_bin[:, :, -dict_user['n_int']:]
    # periodicity +z
    M_bin_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']+dict_user['dim_z']:] = M_bin[:, :, :dict_user['n_int']]

    # periodicity -x-y-z
    M_bin_extended[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']] = M_bin[-dict_user['n_int']:, -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity -x-y+z
    M_bin_extended[:dict_user['n_int'], :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_bin[-dict_user['n_int']:, -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity -x+y-z
    M_bin_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_bin[-dict_user['n_int']:, :dict_user['n_int'], -dict_user['n_int']:]
    # periodicity -x+y+z
    M_bin_extended[:dict_user['n_int'], dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_bin[-dict_user['n_int']:, :dict_user['n_int'], :dict_user['n_int']]
    # periodicity +x-y-z
    M_bin_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], :dict_user['n_int']] = M_bin[:dict_user['n_int'], -dict_user['n_int']:, -dict_user['n_int']:]
    # periodicity +x-y+z
    M_bin_extended[dict_user['n_int']+dict_user['dim_x']:, :dict_user['n_int'], dict_user['n_int']+dict_user['dim_z']:] = M_bin[:dict_user['n_int'], -dict_user['n_int']:, :dict_user['n_int']]
    # periodicity +x+y-z
    M_bin_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, :dict_user['n_int']] = M_bin[:dict_user['n_int'], :dict_user['n_int'], -dict_user['n_int']:] 
    # periodicity +x+y+z
    M_bin_extended[dict_user['n_int']+dict_user['dim_x']:, dict_user['n_int']+dict_user['dim_y']:, dict_user['n_int']+dict_user['dim_z']:] = M_bin[:dict_user['n_int'], :dict_user['n_int'], :dict_user['n_int']]

    # compute the sdf on the extended sample
    M_sd_extended = skfmm.distance(M_bin_extended-0.5, dx = np.array([1, 1, 1]))

    # extract the sdf for the original sample
    M_sd = M_sd_extended[dict_user['n_int']:dict_user['n_int']+dict_user['dim_x'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_y'], dict_user['n_int']:dict_user['n_int']+dict_user['dim_z']]

    #-------------------------------------------------------------------------------
    # Compute the anhydrite phase
    #-------------------------------------------------------------------------------

    M_anhydrite_pp = np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))
    for i_x in range(dict_user['dim_x']):
        for i_y in range(dict_user['dim_y']):
            for i_z in range(dict_user['dim_z']):
                if M_sd[i_x, i_y, i_z] > dict_user['n_int']/2: # inside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 1
                elif M_sd[i_x, i_y, i_z] < -dict_user['n_int']/2: # outside the grain
                    M_anhydrite_pp[i_x, i_y, i_z] = 0
                else : # in the interface
                    M_anhydrite_pp[i_x, i_y, i_z] = 0.5 + M_sd[i_x, i_y, i_z]/dict_user['n_int']

    #-------------------------------------------------------------------------------
    # Output
    #-------------------------------------------------------------------------------

    # recompute the volume fraction of the anhydrite
    dict_user['f_anhydrite_pp'] = np.mean(M_anhydrite_pp)

    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                     M_anhydrite_pp, # anhydrite
                                     1-M_anhydrite_pp, # clay
                                    ])

#------------------------------------------------------------------------------------------------------------------------------------------#

def snake_trans_grey(dict_user, dict_sample):
    '''
    Generate the IC for the simulation.
    A snake is used to generate the distribution of the anhydrite.
    A transverse isotropy is generated in the sample.
    '''
    # generate the sample
    M_anhydrite_pp = np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z']))
    # init the position of the snake
    L_center_snake = None
    count = 0
    # the snake crawls until the anhydrite fraction is reached
    while np.sum(M_anhydrite_pp)/(dict_user['dim_x']*dict_user['dim_y']*dict_user['dim_z']) < dict_user['f_anhydrite']:
        if L_center_snake is None:
            # generate a random position for the head of the snake
            L_center_snake = []
            for i_snake in range(dict_user['number_snakes']):
                if i_snake%2 == 0:
                    # face x-
                    center_snake = np.array([0, np.random.rand()*dict_user['dim_x'], np.random.rand()*dict_user['dim_y']])
                elif i_snake%2 == 1:
                    # face y-
                    center_snake = np.array([np.random.rand()*dict_user['dim_x'], 0, np.random.rand()*dict_user['dim_z']])
                center_snake = center_snake.astype(int)
                L_center_snake.append(center_snake)
        else:
            for i_snake in range(dict_user['number_snakes']):
                center_snake = L_center_snake[i_snake]
                if i_snake%2 == 0:
                    displacement = np.array([1+dict_user['noise'], np.random.randint(0,2*dict_user['noise']+1), np.random.randint(0,2*dict_user['noise']+1)])
                elif i_snake%2 == 1:
                    displacement = np.array([np.random.randint(0,2*dict_user['noise']+1), 1+dict_user['noise'], np.random.randint(0,2*dict_user['noise']+1)])
                displacement.astype(int)
                displacement = displacement - np.array([dict_user['noise'], dict_user['noise'], dict_user['noise']])
                center_snake = center_snake + displacement
                # consider the periodic condition
                # (x-axis)
                if center_snake[0] >= dict_user['dim_x'] :
                    center_snake[0] = center_snake[0] - dict_user['dim_x']
                if center_snake[0] < 0 :
                    center_snake[0] = center_snake[0] + dict_user['dim_x']
                # (y-axis)
                if center_snake[1] >= dict_user['dim_y'] :
                    center_snake[1] = center_snake[1] - dict_user['dim_y']
                if center_snake[1] < 0 :
                    center_snake[1] = center_snake[1] + dict_user['dim_y']
                # (z-axis)
                if center_snake[2] >= dict_user['dim_z'] :
                    center_snake[2] = center_snake[2] - dict_user['dim_z']
                if center_snake[2] < 0 :
                    center_snake[2] = center_snake[2] + dict_user['dim_z']
                # update
                L_center_snake[i_snake] = center_snake

        # count the number of steps
        count += 1
        if count % 500 == 0:
            print("Step n", count, " Current anhydrite fraction:", round(np.sum(M_anhydrite_pp)/(dict_user['dim_x']*dict_user['dim_y']*dict_user['dim_z']),2),'/', dict_user['f_anhydrite'])
        # generate the anhydrite fraction
        for i_snake in range(dict_user['number_snakes']):
            center_snake = L_center_snake[i_snake]
            for i_x in range(int(center_snake[0]-dict_user['radius_snake']-1), int(center_snake[0]+dict_user['radius_snake']+2)):
                for i_y in range(int(center_snake[1]-dict_user['radius_snake']-1), int(center_snake[1]+dict_user['radius_snake']+2)):
                    for i_z in range(int(center_snake[2]-dict_user['radius_snake']-1), int(center_snake[2]+dict_user['radius_snake']+2)):
                        # compute the distance
                        dist = np.sqrt((i_x-center_snake[0])**2 + (i_y-center_snake[1])**2 + (i_z-center_snake[2])**2)
                        # if the distance is lower than the radius, assign 0 to the voxel
                        if dist < dict_user['radius_snake']:
                            # periodic condition (x-axis)
                            if i_x >= dict_user['dim_x'] :
                                i_x_p = i_x - dict_user['dim_x']
                            elif i_x < 0 :
                                i_x_p = i_x + dict_user['dim_x']
                            else :
                                i_x_p = i_x
                            # periodic condition (y-axis)
                            if i_y >= dict_user['dim_y'] :
                                i_y_p = i_y - dict_user['dim_y']
                            elif i_y < 0 :
                                i_y_p = i_y + dict_user['dim_y']
                            else :
                                i_y_p = i_y
                            # periodic condition (z-axis)
                            if i_z >= dict_user['dim_z'] :
                                i_z_p = i_z - dict_user['dim_z']
                            elif i_z < 0 :
                                i_z_p = i_z + dict_user['dim_z']
                            else :
                                i_z_p = i_z
                            # assign
                            M_anhydrite_pp[i_x_p, i_y_p, i_z_p] = M_anhydrite_pp[i_x_p, i_y_p, i_z_p] + dict_user['amplitude_snake'] 

    #-------------------------------------------------------------------------------
    # Output
    #-------------------------------------------------------------------------------

    # recompute the volume fraction of the anhydrite
    dict_user['f_anhydrite_pp'] = np.mean(M_anhydrite_pp)

    # preparation of the mineral maps
    dict_sample['L_phi'] = np.array([np.zeros((dict_user['dim_x'], dict_user['dim_y'], dict_user['dim_z'])), # pore
                                    M_anhydrite_pp, # anhydrite
                                    1-M_anhydrite_pp, # clay
                                    ])