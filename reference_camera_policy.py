"""Literal frozen v3 policy. Runtime performs no research-file reads."""

FROZEN_PROTOCOL_SHA256 = 'ea14193595c793750b8f060891dfc2ccc4a0c2420a8f551022543729408151cf'

POLICY = {'status': 'FROZEN_DEVELOPMENT_V3_BEFORE_NEW10SEEDS_AND_REAL132',
 'frozen_utc': '2026-12-10T21:33:00.777167+00:00',
 'scope': 'Explicit new development one-pixel model budget; preserves all old v2 FAIL evidence, not GT-tuned '
          'or production.',
 'parent_module_sha256': '23ad3abd46facdf29693fd10192cc113a2e3c02626f77d0be738598a76b1b718',
 'parent_protocol_sha256': 'b31b499fc9a1ce4920e339417296a4c3ff7cd07073c0edd97dbf96d0128ca48e',
 'klt': {'status': 'FROZEN_V2_CORRECTIVE_SUPPORT_BEFORE_NEW_OUTCOMES',
         'scope': 'Separate exploratory small-support source0-current KLT similarity4DOF; never edits ORB '
                  'protocol or production.',
         'feature': {'method': 'ShiTomasi + cornerSubPix',
                     'maxCorners': 2000,
                     'qualityLevel': 0.005,
                     'minDistance': 4,
                     'blockSize': 3,
                     'gradientSize': 3,
                     'subpixel_winSize': [3, 3],
                     'support_margin_px': 7,
                     'mask': 'Manual labels<0, image boundary excluded by distance support. No '
                             'central80percent restriction in this separate protocol. All disallowed raw '
                             'values replaced0 in pose-copy; original source/labels unchanged.',
                     'endpoint_dedup_min_distance_px': 2.0},
         'lk': {'winSize': [9, 9],
                'maxLevel': 0,
                'maximum_iterations': 30,
                'epsilon': 0.01,
                'minEigThreshold': 0.0001,
                'maximum_mean_patch_l1': 20.0,
                'maximum_forward_backward_px': 0.5,
                'minimum_zero_mean_patch_ncc': 0.8,
                'initialization': 'Forward initialFlow is recorded cumulativeA*ref; backward initialFlow is '
                                  'inverse cumulativeA*forward current. Prior is not output or a '
                                  'regularizer. Only small local search at original processing resolution; '
                                  'no pyramids or raw road pixels.'},
         'fit': {'model': 'cv2.estimateAffinePartial2D similarity4DOF ref->current',
                 'split': 'Sort refined reference(y,x); alternating evenTRAIN/oddHOLDOUT; primary fit TRAIN '
                          'only. Independent HOLDOUT similarity used only for crossfit acceptance.',
                 'ransac_px': 1.0,
                 'maxIters': 3000,
                 'confidence': 0.995,
                 'refineIters': 10,
                 'rng_seed': 20261211},
         'acceptance': {'minimum_train_inliers': 12,
                        'minimum_holdout_matches': 8,
                        'minimum_holdout_consistent': 8,
                        'minimum_holdout_fraction': 0.7,
                        'maximum_holdout_median_px': 1.0,
                        'minimum_max_axis_span_fraction': 0.2,
                        'span': 'Train inliers and consistent holdout, in both images; similarity can be '
                                'identified from a narrow strip, no claim full affine is identified.',
                        'maximum_crossfit_grid_rms_px': 1.0,
                        'maximum_crossfit_grid_error_px': 2.0,
                        'grid_fractions': [0.1, 0.5, 0.9],
                        'rejection': 'output_matrix=None; candidates explicitly diagnostic only'},
         'synthetic': {'seed': 20261211,
                       'positives': ['identity',
                                     'subpixeltranslation_noise',
                                     'similarity_noise',
                                     'narrowverticalstrip_translation'],
                       'diagnostic': 'known small shear affine: if accepted, known-grid RMS<=.5, otherwise '
                                     'honest model rejection',
                       'negative': ['nonroad_occlusion', 'unrelated_texture', 'concentrated_geometry'],
                       'invariance': 'Changing only raw road intensity in both images leaves all tracks and '
                                     'fit exactly equal.',
                       'success': 'All 4 predefined positives accepted with GTgridRMS<=.5; any accepted '
                                  'known-affine diagnostic also GTgridRMS<=.5; all negatives rejected; exact '
                                  'road adversary invariance. Failure is reported and does not authorize '
                                  'tuning; real5 may still collect exploratory counts but no deployment.'},
         'real_five': [['normal_1900-151662242', 2086],
                       ['normal_1900-151662242', 2700],
                       ['normal_UA_DETRAC_MVI_40241_normal_candidate', 531],
                       ['normal_UA_DETRAC_MVI_40241_normal_candidate', 686],
                       ['normal_UA_DETRAC_MVI_39031_normal_candidate', 380]],
         'resources': {'cpu_affinity': 1,
                       'opencv_threads': 1,
                       'opencl': False,
                       'max_rss_mib': 480,
                       'nn': False,
                       'gpu': False,
                       'ssh': False,
                       'bg_detector_fullvideo': False},
         'limitations': ['Source0/current images only; KLT is local and depends on search prior landing near '
                         'correct basin.',
                         'Forward seed, backward seed, and final forward/backward patch centers require '
                         'full7px NONROAD support. InternalLK/SubPix search paths remain unbounded; all '
                         'rawforbidden pixels are0 in pose-copy, so road-adversary invariance still holds.',
                         'Distinct endpoint tracks have>=2px separation in BOTH images before alternating '
                         'split. Nearby patch pixels and image noise remain correlated; crossfit is '
                         'geometric consistency, not independent statistical cameraGT.',
                         'Similarity does not represent full affine/shear/parallax; narrow geometry may '
                         'still extrapolate unreliably and be rejected.'],
         'frozen_utc': '2026-12-10T20:57:02.406081+00:00',
         'real_prior_arms': ['recorded_cumulativeA', 'identity'],
         'real_prior_arms_note': 'Predeclared diagnostic comparison only; each arm independently fits '
                                 'source0-current tracks. No arm selection or threshold tuning based on '
                                 'outcomes, redROI or detector. Identity arm directly diagnoses '
                                 'local-search-prior dependence and discrete I-vs-cumA interpretation.',
         'parent_protocol_sha256': '88a445c3f65d838723deb9d6f1426cf17ea3f417acbfa1f2cd4ef77bda514c5a',
         'variant': 'strict_backward_seed_support_and_endpoint_dedup',
         'correction': 'V1 backward initialFlow did not check NONROAD support before LK. V2 filters that '
                       'seed. AfterSubPix/source-current track endpoints are greedily de-duplicated with2px '
                       'separation in reference AND current before frozen alternating train/holdout split. '
                       'No threshold relaxation or real-case tuning.'},
 'photometric': {'gaussian': 3,
                 'nonroad_erosion': 7,
                 'tile_size': 32,
                 'minimum_tile_pixels': 64,
                 'minimum_tiles': 12,
                 'minimum_common_pixels': 2000,
                 'minimum_common_fraction': 0.5,
                 'loss_cap': 30.0,
                 'minimum_relative_gain': 0.1,
                 'minimum_absolute_gain': 1.0,
                 'minimum_winning_tile_fraction': 0.6,
                 'recipe': 'Same source/current NONROAD erosion7x7 pixels and interpolation-valid NONROAD '
                           'source donors for predictedA AND candidateA. Per-transform GLOBAL medianoffset; '
                           'clipped tilemeans, no GT/ROI, no localphotometric fit, no photometric refit of '
                           'pose.',
                 'independence': 'Different image-intensity check after geometric fitting, not statistically '
                                 'independent data: tracks and photometric comparison share images.'},
 'synthetic': {'seeds': [621211, 621233, 621247, 621269, 621287, 621301, 621323, 621341, 621359, 621379],
               'positive_cases': 10,
               'minimum_positive_accepted': 8,
               'accepted_gt_grid_rms_px': 1.0,
               'generator': 'Each seed creates independent Gaussian3 random textured640x360. '
                            'rotation[-.6,.6]deg, sx/sy[.999,1.001], shearxy/yx[-.001,.001], tx/ty[-4,4]px; '
                            'BORDER_REFLECT INTER_LINEAR. Searchprior=truth plus fixed '
                            'translation[1.6,-1.3]px. Similarity output may reject true anisotropy; any '
                            'accepted GTgridRMS must<=1.',
               'checks': ['exact road-only car/texture adversary invariance',
                          'featureless nonroad reject',
                          'all-road no support reject'],
               'no_tuning': 'One frozen10seed run; no threshold/list/generator change from outcomes. If '
                            'scientific FAIL stop before132.'},
 'resources': {'cpu_affinity': 1,
               'opencv_threads': 1,
               'opencl': False,
               'data_limit_mib': 460,
               'noNN': True,
               'noGPU': True},
 'no_full_video_run': True,
 'no_production_change': True,
 'online_future': 'If later authorized, entire KLT+photo call in dedicated ThreadPoolExecutor1 and main '
                  'awaits result. Never perturb main CameraMotion RANSAC RNG thread; legacy '
                  'confirmation/FOgrace2 unchanged.'}
