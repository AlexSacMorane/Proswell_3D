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
    
    