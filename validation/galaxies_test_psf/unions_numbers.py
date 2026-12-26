"""Numbers of UNIONS that are not released, for the forecasts only. They stay out of this public repository.

`logs/unions_numbers.json` holds them; ask a member of UNIONS for it. Its keys:
  neff, sigma_e           source density per arcmin2 and shape noise per component, in four redshift bins
  area_overlap            deg2 of Euclid DR1's wide survey in UNIONS's footprint; area_overlap_measured: the part with shapes; area_survey: all of UNIONS
  psf_e_rms               scatter per component of the PSF's ellipticity at 12 to 83 arcmin
  lens_bias, lens_number, lens_area   galaxy bias in five lens bins, and the lenses' total number and area in deg2
  reach                   rows of the figure of reach: name, lowest, highest, and "galaxies", "survey" or "other"
"""
import json

import numpy as np

N = json.load(open("logs/unions_numbers.json"))
NEFF, SIGMA = np.array(N["neff"]), np.array(N["sigma_e"])
AREA, MEASURED, SURVEY, E_RMS = N["area_overlap"], N["area_overlap_measured"], N["area_survey"], N["psf_e_rms"]
