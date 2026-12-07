"""Functional group of every neuron by name (display and search grouping, not an anatomical atlas): sensory, interneuron, head motor, body motor, pharynx."""
import re

import numpy as np

GROUP_NAMES = ('sensory', 'interneuron', 'head motor', 'body motor', 'pharynx')
SENSORY = ('AWA', 'AWB', 'AWC', 'ASE', 'ASG', 'ASH', 'ASI', 'ASJ', 'ASK', 'ADF', 'ADL', 'AFD', 'BAG', 'URX', 'AQR', 'PQR', 'FLP', 'PVD', 'ALM', 'AVM', 'PLM', 'PVM', 'OLL', 'OLQ', 'IL1', 'IL2', 'CEP', 'ADE', 'PDE',
           'PHA', 'PHB', 'PHC', 'AUA', 'URB', 'URY', 'SDQ', 'ALN', 'PLN')
HEAD_MOTOR = ('RMD', 'SMD', 'SMB', 'RME', 'RMF', 'RMH', 'SIA', 'SIB', 'SAA', 'SAB', 'URA')
PHARYNX = {'I1L', 'I1R', 'I2L', 'I2R', 'I3', 'I4', 'I5', 'I6', 'M1', 'M2L', 'M2R', 'M3L', 'M3R', 'M4', 'M5', 'MCL', 'MCR', 'MI', 'NSML', 'NSMR'}


def classify(ids):
    """Group code of every neuron: 0 sensory, 1 interneuron, 2 head motor, 3 body motor, 4 pharynx."""
    out = []
    for n in ids:
        if re.fullmatch(r'(DA|DB|VA|VB|DD|VD|AS|VC)\d+', n):
            out.append(3)
        elif n in PHARYNX:
            out.append(4)
        elif n.startswith(HEAD_MOTOR):
            out.append(2)
        elif n.startswith(SENSORY):
            out.append(0)
        else:
            out.append(1)
    return np.array(out)
