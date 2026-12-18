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
    # blob_bin
    blob_bin(dict_user, dict_sample)
    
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

