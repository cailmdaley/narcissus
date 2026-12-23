# DES Y6 public inputs staged on Narval

[`run_desy6_som.py`](../../run_desy6_som.py) and [`validate_selection_optimise.py`](../../validate_selection_optimise.py) read these files; [`validate_transfer.py`](../../validate_transfer.py) and [`validate_population.py`](../../validate_population.py) read the deep-field photometry.

Staged under `$SCRATCH/desy6/` (`/scratch/cdaley/desy6/`, about 14 GB across `raw/` and `staged/`). Large DES HDF5 and Parquet catalogues were read remotely via HTTP byte-range requests from the NCSA OSN mirror (`https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/`) rather than downloaded whole (~383 GB uncompressed), keeping only the columns that these scripts need.

Staging script: [`stage_data.py`](stage_data.py).

## 1. Remote DES catalogues (column-streamed from OSN)

| Product | Exact URL | Remote size | Upstream MD5 (where published) | Columns / subsets extracted |
|---|---|---:|---|---|
| Y6 Metadetect wide shape catalogue | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/y6_psf/final_version/metadetect_2024-11-07.hdf5` | 149.45 GB | — | `noshear/tomo_bin_{0..3}`: `pgauss_band_flux_{g,r,i,z}`, `pgauss_band_flux_err_{g,r,i,z}`, `cell_wide` (139,662,173 galaxies), and `w`, `gauss_s2n`, `gauss_T_ratio` summed into 20×20 weight grids; `1p/1m/2p/2m`: `gauss_g_{1,2}`, `w`, `gauss_s2n`, `gauss_T_ratio` accumulated into 20×20 `R(s2n, T_ratio)` grid |
| Y6 Balrog injected catalogue | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/y6_balrog/Data_catalogs/fiducial_injected_noshear.hdf5` | 118.44 GB | `76b0d0dc6300f5bc2644784c63a01f00` | `id`, `ra`, `dec`, `flags_bad_zp`, `weight_scheme` (143,851,463 injections -> per-deep-object `N_inj` counts) |
| Y6 Balrog matched-measured detections | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/y6_balrog/Data_catalogs/fiducial_matched_measured_noshear.hdf5` | 109.76 GB | `0c1dfc8d978fe65166fe52dd85832ba3` | `id`, `meas_ra`, `meas_dec`, `meas_pgauss_band_flux_{g,r,i,z}`, `meas_pgauss_band_flux_err_{g,r,i,z}`, `flags_bad_zp`, `COSMOS2020`, `PAUS+COSMOS`, `specZ`, `highQz`, `WL_weight`, `WL_weight_highQz`, `bdf_flux_deredden`, `bdf_flux_err` (63,841,802 raw -> 41,065,732 passing Eq. 1 + joint mask + clean deep flags; 490,537 unique deep objects) |
| Y3 Deep-field photometry (COSMOS) | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-COSMOS-0000.parquet` | 1.71 GB | — | `ID`, `RA`, `DEC`, `FLAGS`, `FLAGS_NIR`, `MASK_FLAGS`, `MASK_FLAGS_NIR`, `BDF_FLUX[_ERR]_DERED_CALIB_{U,G,R,I,Z,J,H,KS}` (920,727 -> 403,147 clean) |
| Y3 Deep-field photometry (SN-C3) | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-C3-0000.parquet` | 1.30 GB | — | Same 24 columns (663,356 -> 462,739 clean) |
| Y3 Deep-field photometry (SN-E2) | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-E2-0000.parquet` | 1.14 GB | — | Same 24 columns (592,297 -> 386,946 clean) |
| Y3 Deep-field photometry (SN-X3) | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-X3-0000.parquet` | 1.25 GB | — | Same 24 columns (650,608 -> 430,555 clean) |

## 2. Downloaded raw public files (`$SCRATCH/desy6/raw/`)

### DES Y6 published answer key and joint mask

| File | URL | Bytes | SHA-256 |
|---|---|---:|---|
| `raw/desy6_source_redshift.h5` | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/y6_psf/final_version/desy6_source_redshift.h5` | 390,245,664 | `c145830ca498cb7c3cf854a99121c0c0cf31d9e5f4b5eba9c74ee8fb1b191dd9` |
| `raw/jointmask_DESY6_2024-06-04.hsp` | `https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/y6_psf/final_version/jointmask_DESY6_2024-06-04.hsp` | 729,639,360 | `d6421e6e12436e92ab3bfe4816aadff37a0d0c287a3755c8efa8b825f3293b64` |

### COSMOS2020 catalogues (IRSA)

| File | URL | Bytes | SHA-256 |
|---|---|---:|---|
| `raw/COSMOS2020_FARMER_R1_v2.2_p3.fits.gz` | `https://irsa.ipac.caltech.edu/data/COSMOS/tables/cosmos2020/COSMOS2020_FARMER_R1_v2.2_p3.fits.gz` | 2,125,875,783 | `5e51cb525b4a857681afac92ce21af82fae80ed77eb1db94977c5268d391061d` |
| `raw/COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz` | `https://irsa.ipac.caltech.edu/data/COSMOS/tables/cosmos2020/COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz` | 4,221,754,338 | `07414498107b68648a43e1c848733d3f5c45d0368cdf48c8dde5dd6c964385db` |

### Public spectroscopic catalogues (VizieR US mirror `https://vizier.cfa.harvard.edu/viz-bin/asu-tsv`)

| File | VizieR table | Bytes | SHA-256 |
|---|---|---:|---|
| `raw/specz/c3r2_dr1.tsv` | `J/ApJ/841/111/table3` | 52,550 | `283b29839302113f7a98cb4219f014bc31332bfa86875f9bdcccccebab627c5f` |
| `raw/specz/c3r2_dr2.tsv` | `J/ApJ/877/81/table6` | 178,985 | `15d1a3dd492d6a19f2d2ab337ff0b89d96357b57df9bd77c76539c9ed8acea96` |
| `raw/specz/c3r2_dr3.tsv` | `J/ApJS/256/9/table4` | 27,519 | `26af60f78995202ba4f2343d958a1f5bfa758f33e6c4af06dfe7a98922795666` |
| `raw/specz/zcosmos_dr3.tsv` | `J/ApJS/172/70/zcosmos3` | 830,034 | `6db2348e1b9653cb4e9ac8a29acd4a3a127e3990b6028804f6ebc9e8272d4969` |
| `raw/specz/vvds_cdfs.tsv` | `J/A+A/559/A14/cdfsdeep` | 64,306 | `b68a63bff1abbc84587ab9c7f37c9def8f6fdd148ed32e0d8633e1d30e88b2b7` |
| `raw/specz/vvds_f02deep.tsv` | `J/A+A/559/A14/f02deep` | 456,728 | `0a9d30cd6806815a38b7fe239eed5b7eccfaf07dbe8d5651f11f9003f884d436` |
| `raw/specz/vvds_f02udeep.tsv` | `J/A+A/559/A14/f02udeep` | 47,492 | `136ea4b98d2d939e8cef2828ca9330a813e8e190f34ab64440857cee7829607a` |
| `raw/specz/vipers_w1.tsv` | `J/A+A/609/A84/vipersw1` | 2,544,663 | `0c84b1f6adc3203f57ed67253c6e7c286676291e1b985e8a9991e9ce84b096ba` |
| `raw/specz/vipers_w4.tsv` | `J/A+A/609/A84/vipersw4` | 1,303,605 | `3541fefb98e9d558752f09f316d29757524725f35c843ff32b11c40f5e6117c0` |

## 3. Staged column subsets (`$SCRATCH/desy6/staged/`)

All compute scripts read only these `.npy`/`.npz` files (no `h5py` or `healsparse` needed in the shared JAX environment).

| File | Bytes | SHA-256 |
|---|---:|---|
| `staged/deep_y3.npz` | 149,823,561 | `6b67844a60a78ff3b4c16e8f0da96f6fe573fe71d4bd6d9a4fea4ebd8c832980` |
| `staged/balrog/deep_idx.npy` | 164,263,056 | `4a30099726e4f687410cd87017d6ee53b8a2f2d9d507c2dec62a7b52364a6519` |
| `staged/balrog/deep_meta.npz` | 107,740,102 | `28bf626a416be8634f406a51da050bd1b791d195b094fd8a9498b1625d376e58` |
| `staged/balrog/flux.npy` | 657,051,840 | `0627acd96f6861ec2846c84a0e73af631f67eac9a4d371e02edc5eb7759e81c8` |
| `staged/balrog/flux_err.npy` | 657,051,840 | `72d7f75c420684c7eba24ecea5f83cf3b6c4fab81b8edf914f6333fa728b52cf` |
| `staged/wide/cell_wide.npy` | 279,324,474 | `483154dd5f0c7e6dce9e80f74dcb2fd9bda5bb14e8d62f431bc8903e616f3a22` |
| `staged/wide/flux.npy` | 2,234,594,896 | `b2c69354664498c92cdfe939a97c14cd995ee8089ec635236e3d00b3145268bb` |
| `staged/wide/flux_err.npy` | 2,234,594,896 | `60c3a79026cacc6b08466180a854179dffee44c602bcab937089505d1f09e8a1` |
| `staged/wide/train_idx_10m.npy` | 40,000,128 | `d75cde01eb8fd97ef6a776f22f0e83ae1ce16d255c64266a23c3ec0baef02c9f` |
| `staged/wide/response_and_weight_grids.npz` | 184,528 | `da87610cb2070af8e433aaf12c0fbdd700a3831a8897d0973cc99f296cb95f09` |
| `staged/cosmos2020_matched.npz` | not recorded | not recorded |
| `staged/specz_matched.npz` | 167,595 | `6433cb284b0e4f9ac871c51694c5592cde03caac3e30080be977e735b6fbe327` |
| `staged/published_nz.npz` | 24,436,416 | `73ea0af8a45aefcddc1bbdf3ae492ae8a42482246c4c75a274018d892d566349` |

## 4. Inputs that DES doesn't publish

- **PAUS+COSMOS 66-band redshifts** sit behind a CosmoHub registration wall, so the 19,698 objects flagged `PAUS+COSMOS` without a public spectrum take their COSMOS2020 redshift.
- **DES's internal spectra.** The public VizieR catalogs recover 18,457 of DES's 35,147 `specZ`-flagged deep objects (69% in COSMOS, 78% in SN-X3, 6.5% in SN-C3, 0% in SN-E2).
- **DES's trained maps and `y6_shape_response_grid.txt`.** `run_desy6_som.py` recovers the wide map from the published `cell_wide`, and `stage_data.py wide` measures the 20×20 response grid from the sheared arms.
