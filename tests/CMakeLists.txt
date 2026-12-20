# ========== #
# Unit Tests #
# ========== #

enable_testing()

add_executable(test_acoustic_filter test_acoustic_filter.cpp)
target_include_directories(test_acoustic_filter PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR})
foreach(case jacobian conservation cloud_edge tracer_pair cosine panel_regions)
  add_test(NAME test_acoustic_filter_${case} COMMAND test_acoustic_filter --case ${case})
endforeach()
# The mesh executable defaults to the partition comparison.
setup_test(test_acoustic_mesh)
set(acoustic_mesh_tests test_acoustic_mesh.${buildl})
foreach(case conservation seam bypass_3d horizontal_vic)
  add_test(NAME test_acoustic_mesh_${case}.${buildl}
    COMMAND test_acoustic_mesh.${buildl} --case ${case})
  list(APPEND acoustic_mesh_tests test_acoustic_mesh_${case}.${buildl})
endforeach()
foreach(case partition seam)
  add_test(NAME test_acoustic_mesh_mp_${case}.${buildl}
    COMMAND torchrun --standalone --no-python --nproc-per-node=2
      $<TARGET_FILE:test_acoustic_mesh.${buildl}> --case ${case})
  list(APPEND acoustic_mesh_tests test_acoustic_mesh_mp_${case}.${buildl})
endforeach()
set_tests_properties(${acoustic_mesh_tests}
  PROPERTIES TIMEOUT 180 LABELS "hydro;parallel"
  ENVIRONMENT "DEVICE=cpu;BACKEND=gloo;OMP_NUM_THREADS=1")

setup_test(test_eos)
# shallow water: the primitive limiter has no pressure or species row
setup_test(test_shallow_water_limiter)
# the implicit index under ANEOS takes the state being solved (audit 1 E1)
setup_test(test_aneos_gamma)
# ideal-gas refuses a moist card; the output frame keeps float32 values
setup_test(test_eos_io_core)
# aneos lowers momenta and raises velocities with the cell metric
setup_test(test_aneos_metric)
setup_test(test_split_reference)
setup_test(test_precision_policy)
# lane 2: the fused CUDA RK stage is pyharp bitwise in FP64, the delta form in FP32
setup_test(test_rk_stage_dtypes)
# lane 2: the eager FP32 delta combine without the fused kernel (CPU)
setup_test(test_rk_stage_eager)
# moist-mixture W->T returns a tensor the next call does not overwrite
setup_test(test_moist_mixture_temp_alias)
setup_test(test_fp32_typed_constants)
set_tests_properties(test_fp32_typed_constants.${buildl} PROPERTIES LABELS "fp32-foundations;recon;riemann")
setup_test(test_state_store)
# ideal-gas U->W reads cons in the dtype and row stride it writes prim with
setup_test(test_ideal_gas_cons2prim_layout)
set_tests_properties(test_split_reference.${buildl} PROPERTIES LABELS "fp32-foundations;fp32-dynamics;hydro")
setup_test(test_pressure_scan_x1)
set_tests_properties(test_pressure_scan_x1.${buildl} PROPERTIES
  LABELS "fp32-foundations;fp32-pressure-scan;hydro")
setup_test(test_implicit_cfl)
setup_test(test_implicit_face_work_jacobian)
setup_test(test_vic_partial_tangential)
setup_test(test_radiating_boundary)
setup_test(test_plm)
setup_test(test_weno)
setup_test(test_x1_coeffs)
setup_test(test_x1_dim_guard)
setup_test(test_x1_stretched_refusal)
setup_test(test_x1_qmax_guard)
setup_test(test_hydro_ref_x1_rf_wall)
setup_test(test_uniform_module_tree)
setup_test(test_riemann)
if(CUDA)
  setup_test(test_dry_flux_covariance)
  setup_test(test_weno5_cuda_line)
  # the EOS species sums: one CUDA launch, bitwise to the per-species loop
  setup_test(test_species_sum_cuda)
endif()
setup_test(test_backward_substitution)
setup_test(test_lu_failure)
setup_test(test_redo_causes)
setup_test(test_scalar)
setup_test(test_eb_geometry)
setup_test(test_weighted_srd)
setup_test(test_eb_transport)
setup_test(test_eb_sphere_transport)
setup_test(test_eb_sphere_rotation)
add_test(NAME test_eb_sphere_decomp
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_eb_sphere_decomp.py
                 $<TARGET_FILE:test_eb_sphere_transport.${buildl}>)
set_tests_properties(test_eb_sphere_transport.${buildl} test_eb_sphere_decomp
                     test_eb_sphere_rotation.${buildl}
                     PROPERTIES LABELS "weighted-srd;cubed-sphere" TIMEOUT 150)
setup_test(test_eb_vic)
set_tests_properties(test_eb_vic.${buildl} PROPERTIES LABELS "weighted-srd;implicit")
set_tests_properties(test_eb_geometry.${buildl} test_weighted_srd.${buildl}
                     test_eb_transport.${buildl} PROPERTIES LABELS "weighted-srd")
setup_test(test_cubed_sphere_exchange)
setup_test(test_coordinate)
# cubed-sphere seams
setup_test(test_cubed_sphere_seams)
setup_test(test_eb_sphere_slope)
setup_test(test_eb_sphere_limiter)
setup_test(test_eb_sphere_cfl_warning)
set_tests_properties(test_eb_sphere_slope.${buildl}
                     test_eb_sphere_limiter.${buildl}
                     test_eb_sphere_cfl_warning.${buildl}
                     PROPERTIES LABELS "weighted-srd;cubed-sphere" TIMEOUT 150)
# the one panel rotation (V3 S step (1))
setup_test(test_panel_rotation)
setup_test(test_cp5_nghost)
setup_test(test_stretched_x1)
setup_test(test_deck_x1_wiring)
# the scalar keeps the r^3/3 table under SNAP_X1_CENTROID_EXACT, hydro not
add_test(NAME test_deck_x1_wiring_x1_centroid.${buildl}
         COMMAND test_deck_x1_wiring.${buildl}
                 --gtest_filter=DeckX1Wiring.spherical_scalar_x1_*)
set_tests_properties(test_deck_x1_wiring_x1_centroid.${buildl}
                     PROPERTIES ENVIRONMENT "SNAP_X1_CENTROID_EXACT=1")
setup_test(test_stretched_x1_ref)
add_test(NAME test_stretched_x1_ref_x1_centroid.${buildl}
         COMMAND test_stretched_x1_ref.${buildl}
                 --gtest_filter=StretchedX1Ref.x1_centroid_switch_runs:StretchedX1Ref.balance_column_x1_centroid_runs)
set_tests_properties(test_stretched_x1_ref_x1_centroid.${buildl}
                     PROPERTIES ENVIRONMENT "SNAP_X1_CENTROID_EXACT=1")
setup_test(test_radial_face_moments)
setup_test(test_hydrostatic)
setup_test(test_hydro_options)
setup_test(test_options_defaults)
setup_test(test_cycle_diagnostics)
setup_test(test_flux_positivity_carry)
# its limiter-off arm must run without the step 4.C donor limiter, which the
# face-flux covariance (on by default, #289) also switches on: its card sets
# dynamics/flux-covariance false
setup_test(test_yaml_keys)

# gate G-3 (lane O): the option tables against the pin's members, defaults and
# parsers, on every in-tree deck; and the checked-in stub blocks against them
setup_test(test_input_report)
setup_test(test_options_table)
target_compile_definitions(test_options_table.${buildl}
                           PRIVATE SNAPY_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(
  NAME test_options_pyi
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_options.py
          --check-pyi --root ${CMAKE_SOURCE_DIR} ${SNAP_OPTION_TABLES})

# Reads the example decks from the source tree; it needs no build and no snapy import.
add_test(
  NAME test_example_species_composition
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/test_example_species_composition.py
)
set_tests_properties(test_example_species_composition PROPERTIES
  TIMEOUT 60
  LABELS "examples;species"
)

# Reads patches/ from the source tree; the compile arm uses the build's own compiler.
add_test(
  NAME test_yamlcpp_cstdint_patch
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/test_yamlcpp_cstdint_patch.py
          --cxx ${CMAKE_CXX_COMPILER}
          --yaml-cpp-src ${yaml-cpp_SOURCE_DIR}
)
set_tests_properties(test_yamlcpp_cstdint_patch PROPERTIES
  TIMEOUT 120
  LABELS "build;patches"
)

setup_test(test_sedimentation_guards)
setup_test(test_sedimentation_cutcell)
setup_test(test_balance_column)
setup_test(test_hydro_ref_x1)
setup_test(test_uranus_cycle1_abort)
setup_test(test_pref_local_seam)
setup_test(test_gravity_work_cache_to)
setup_test(test_gravity_work_rows)
setup_test(test_x1_seam_split)
# one arm per entry: its environment, its one test, which must run and pass (a
# skip or an empty filter prints "PASSED ] 0 tests" and fails the entry)
function(seam_arm name env test)
  set(_n test_x1_seam_split${name}.${buildl})
  if(name)
    add_test(NAME ${_n} COMMAND test_x1_seam_split.${buildl})
  endif()
  set_tests_properties(
    ${_n} PROPERTIES ENVIRONMENT "GTEST_FILTER=X1SeamSplit.${test};${env}"
                     PASS_REGULAR_EXPRESSION "\\[  PASSED  \\] 1 test\\.")
endfunction()
seam_arm("" "" switches_off_nghost_1_sets_up)
seam_arm(_relays_are_seam_sides "" the_x1_relays_are_seam_sides)
seam_arm(_x1_centroid "SNAP_X1_CENTROID_EXACT=1"
         centroid_exact_split_matches_one_block)
seam_arm(_radial_exact "" radial_exact_split_gap)
# conversion-order 4: its face-density flag switching on next to the seam
seam_arm(_co4_face_density "" co4_face_density_at_the_seam_split_matches_one_block)
# the nghost >= 3 check of SNAP_X1_CENTROID_EXACT and of conversion-order 4
seam_arm(_nghost_check_conversion_order_4 ""
         nghost_check_refuses_fewer_than_3_ghosts)
seam_arm(_nghost_check_x1_centroid "SNAP_X1_CENTROID_EXACT=1"
         nghost_check_refuses_fewer_than_3_ghosts)
# the VIC row's per-block slope relies on an implicit scheme refusing an x1 split
seam_arm(_vic_refuses_split "" vic_refuses_x1_split)
# dynamics/x1-mass-covariance refuses a block with fewer than 3 x1 cells
seam_arm(_x1_mass_covariance "" x1_mass_covariance_needs_3_x1_cells)
if(CUDA)
  # the same arms on the GPU; without one the test skips and so does the entry
  seam_arm(_x1_centroid_cuda "SNAP_X1_CENTROID_EXACT=1"
           centroid_exact_split_matches_one_block_cuda)
  seam_arm(_radial_exact_cuda "" radial_exact_split_gap_cuda)
  seam_arm(_co4_face_density_cuda ""
           co4_face_density_at_the_seam_split_matches_one_block_cuda)
  foreach(_a _x1_centroid_cuda _radial_exact_cuda _co4_face_density_cuda)
    set_tests_properties(
      test_x1_seam_split${_a}.${buildl}
      PROPERTIES SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\] 1 test")
  endforeach()
endif()
# the same column with its two x1 blocks on two ranks; the arm is the env
setup_parallel_test(test_x1_seam_split_mp 2)
function(seam_arm_mp name env)
  set(_n test_x1_seam_split_mp${name}.${buildl})
  add_test(NAME ${_n} COMMAND torchrun --no-python --nproc-per-node=2
                              $<TARGET_FILE:test_x1_seam_split_mp.${buildl}>)
  set_tests_properties(${_n} PROPERTIES ENVIRONMENT "${env}")
endfunction()
seam_arm_mp(_x1_centroid "SNAP_X1_CENTROID_EXACT=1")
seam_arm_mp(_radial_exact "X1_SEAM_ARM=face")
seam_arm_mp(_co4_face_density "X1_SEAM_ARM=co4")
setup_test(test_wb_wall_corner)
setup_test(test_face_floor)
setup_test(test_wb_ref_wall)
# these two pin values of the kernel's x1 reference; run them again with
# SNAP_X1_CENTROID_EXACT set: the same checks hold on their Cartesian columns
foreach(_t test_balance_column test_face_floor)
  add_test(NAME ${_t}_x1_centroid.${buildl} COMMAND ${_t}.${buildl})
  set_tests_properties(${_t}_x1_centroid.${buildl}
                       PROPERTIES ENVIRONMENT "SNAP_X1_CENTROID_EXACT=1")
endforeach()
setup_test(test_netcdf_utils)
# lane O, O6b: combine_parts on the G-2 cases (each part at its offset)
setup_test(test_combine_parts)
target_compile_definitions(test_combine_parts.${buildl}
                           PRIVATE SNAPY_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# gate G-4 (lane O, O7): restart bundle round trip, broken bundles throw
setup_test(test_restart_bundle)
target_compile_definitions(test_restart_bundle.${buildl}
                           PRIVATE SNAPY_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
# lane O, O8 budget part: the budget consumer and G-4's BudgetCarry cases
setup_test(test_budget)
add_test(NAME test_budget_cuda.${buildl} COMMAND test_budget.${buildl})
set_tests_properties(test_budget_cuda.${buildl} PROPERTIES
  ENVIRONMENT "SNAP_BUDGET_CUDA=1" SKIP_REGULAR_EXPRESSION "no CUDA")
setup_test(test_user_output)
# lane 1: one stream per output entry per process, and the key rules
setup_test(test_output_stream)
setup_test(test_process_group)
setup_test(test_diffusion)
setup_test(test_diffusion_cubed_sphere)
set_tests_properties(test_diffusion_cubed_sphere.${buildl} PROPERTIES TIMEOUT 120)
add_test(NAME test_diffusion_cubed_sphere_mp.${buildl}
  COMMAND torchrun --standalone --no-python --nproc-per-node=2
    $<TARGET_FILE:test_diffusion_cubed_sphere.${buildl}>
    --gtest_filter=CubedSphereDiffusion.constant_state_and_rigid_rotation:CubedSphereDiffusion.split_panels_preserve_constants_and_rotation:CubedSphereDiffusion.distributed_shared_heat_flux)
set_tests_properties(test_diffusion_cubed_sphere_mp.${buildl}
  PROPERTIES TIMEOUT 120 LABELS "parallel;forcing" ENVIRONMENT "BACKEND=gloo")
setup_test(test_diffusion_cubed_sphere_two_gpu)
set_tests_properties(test_diffusion_cubed_sphere_two_gpu.${buildl} PROPERTIES
  TIMEOUT 60
  SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
  LABELS "forcing;gpu")
if(CUDA AND UCX_FOUND AND COMMUX_CUDA_FOUND)
  find_program(SNAPY_TWO_GPU_TORCHRUN_EXECUTABLE NAMES torchrun)
  if(SNAPY_TWO_GPU_TORCHRUN_EXECUTABLE)
    add_test(NAME test_diffusion_cubed_sphere_two_gpu_ucx.${buildl}
      COMMAND ${SNAPY_TWO_GPU_TORCHRUN_EXECUTABLE}
        --standalone --no-python --nproc-per-node=2
        $<TARGET_FILE:test_diffusion_cubed_sphere_two_gpu.${buildl}>)
    set_tests_properties(test_diffusion_cubed_sphere_two_gpu_ucx.${buildl}
      PROPERTIES TIMEOUT 60 PROCESSORS 2 LABELS "parallel;forcing;gpu;ucx"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
        SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
        ENVIRONMENT "BACKEND=ucx;DEVICE=cuda;UCX_TLS=self,tcp,cuda_copy,cuda_ipc")
  endif()
endif()
setup_test(test_diffusion_moist)
setup_test(test_diffusion_x1_scale)
setup_test(test_condensate_conservation)
setup_test(test_parentless_cloud)
setup_test(test_fix_vapor_volume)
setup_test(test_fix_vapor_deficit)
setup_test(test_check_redo_vapor_deficit)
# dynamics.perturbation: the static reference column (CANOE-77)
setup_test(test_reference_column)
# dynamics.perturbation lane 3: species departures, phase write-back, Gate 1
setup_test(test_perturbation_moist)
set_tests_properties(test_perturbation_moist.${buildl} PROPERTIES LABELS "hydro;perturbation")
setup_test(test_flux_register)
# V3 S4: the post-implicit apply after a source's post
setup_test(test_prescribed_after_sources)
setup_test(test_species_face_clamp)
setup_test(test_parentless_cloud_nb1)
setup_test(test_global_phase)
setup_test(test_global_phase_closure)
# lane B: a Mesh owns one stage executor; Mesh::forward runs through it
setup_test(test_mesh_executor)
# V3 B2: a Mesh captures its blocks' stages
setup_test(test_mesh_capture)
# V3 B3 (d)/(e): a Mesh whose blocks disagree runs eager, in bounded time
setup_test(test_mesh_disagree)
# a Mesh's block worker pool gives every block a stream of its own
setup_test(test_mesh_worker_streams)
# the capture save list holds the register monitor's amounts
setup_test(test_graph_monitor_amounts)
# V3 A2: the segment types of the graph interface
setup_test(test_stage_schedule)
# V3 A2: one segment per stage, keyed (block, stage, segment)
setup_test(test_stage_segments)
setup_test(test_vapor_column_nb1)
setup_test(test_wall_saturation)
setup_test(test_cloud_parent_slots)
setup_test(test_two_cards_species)
setup_test(test_forcing)
setup_test(test_source_registry)
setup_test(test_axial_momentum)
setup_test(test_conservation_budget)
add_test(NAME test_conservation_budget_cuda.${buildl}
         COMMAND test_conservation_budget.${buildl})
set_tests_properties(test_conservation_budget_cuda.${buildl} PROPERTIES
  ENVIRONMENT "SNAP_BUDGET_CUDA=1" SKIP_REGULAR_EXPRESSION "no CUDA")
# E2: the budget of a Cartesian slab split in x2 over three ranks (periodic)
add_test(NAME test_conservation_budget_mp.${buildl}
         COMMAND torchrun --no-python --nproc-per-node=3
                 $<TARGET_FILE:test_conservation_budget.${buildl}>)
set_tests_properties(test_conservation_budget_mp.${buildl} PROPERTIES
  ENVIRONMENT "SNAP_BUDGET_MP=1;BACKEND=gloo" TIMEOUT 120)  # a mispaired edge hangs
setup_parallel_test(test_exchange 2)
setup_parallel_test(test_output_barrier 2)
# The Gloo device must honor the selected interface rather than resolve the host.
add_test(NAME test_gloo_invalid_interface.${buildl}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/expect_gloo_invalid_interface.py
    torchrun --local-addr=127.0.0.1 --no-python --nproc-per-node=2
    $<TARGET_FILE:test_output_barrier.${buildl}>)
set_tests_properties(test_gloo_invalid_interface.${buildl}
  PROPERTIES ENVIRONMENT "BACKEND=gloo;GLOO_SOCKET_IFNAME=snapy_no_such_interface"
    TIMEOUT 60)
setup_parallel_test(test_check_redo_parallel 2)
setup_parallel_test(test_cycle_diagnostics_parallel 2)
if(APPLE)  # Gloo is the Mac backend; Linux runs UCX
  setup_parallel_test(test_gloo_one_tensor 2)
endif()
setup_parallel_test(test_sedimentation_cubed_seam 2)
# The same two ranks on Gloo, which Linux CI (UCX by default) would not reach:
# the limiter exchanges more than one variable, and a Gloo send takes one
# tensor. With UCX built, the Gloo result must equal the UCX one bit for bit.
if(UCX_FOUND)
  add_test(NAME test_sedimentation_cubed_seam_gloo
           COMMAND ${Python3_EXECUTABLE}
                   ${CMAKE_CURRENT_SOURCE_DIR}/run_seam_backends.py
                   --exe $<TARGET_FILE:test_sedimentation_cubed_seam.${buildl}>
                   --compare-ucx)
  set_tests_properties(test_sedimentation_cubed_seam_gloo PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    SKIP_RETURN_CODE 125
    LABELS "exchange")
endif()

setup_parallel_test(test_parentless_cloud_nb1_mp 2)
if(UCX_FOUND)  # the same two ranks on Gloo, which Linux (UCX) would not reach
  add_test(NAME test_parentless_cloud_nb1_mp_gloo
           COMMAND torchrun --no-python --nproc-per-node=2
                   $<TARGET_FILE:test_parentless_cloud_nb1_mp.${buildl}>)
  set_tests_properties(test_parentless_cloud_nb1_mp_gloo PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    ENVIRONMENT "BACKEND=gloo")
endif()

if(UCX_FOUND)
  setup_parallel_test(test_ucx_progress_default 2)
  add_test(
    NAME test_exchange_ucx
    COMMAND torchrun
            --no-python
            --nproc-per-node=2
            $<TARGET_FILE:test_exchange.${buildl}>
  )
  set_tests_properties(test_exchange_ucx PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    ENVIRONMENT
      "BACKEND=ucx;BLOCKS_PER_PROCESS=3;EXPECT_LOCAL_NEIGHBOR=1;EXPECT_REMOTE_NEIGHBOR=1"
    LABELS "ucx;exchange"
  )

  if(CUDA)
    add_test(
      NAME test_exchange_ucx_cuda
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/run_exchange_backend.py
              --build-dir ${CMAKE_BINARY_DIR}
              --build-type ${buildl}
              --backend ucx
              --device cuda
    )
    set_tests_properties(test_exchange_ucx_cuda PROPERTIES
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
      SKIP_RETURN_CODE 125
      LABELS "ucx;exchange;gpu"
    )
  endif()
endif()
set_tests_properties(test_exchange.release PROPERTIES
  ENVIRONMENT
    "BLOCKS_PER_PROCESS=3;EXPECT_LOCAL_NEIGHBOR=1;EXPECT_REMOTE_NEIGHBOR=1"
)

add_test(
  NAME test_radiating_boundary_python
  COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/test_radiating_boundary_python.py
)
set_tests_properties(test_radiating_boundary_python PROPERTIES
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
  LABELS "python;boundary"
)
set_property(GLOBAL APPEND PROPERTY SNAPY_PYTHON_TESTS test_radiating_boundary_python)

# Every python ctest that imports snapy goes through this, so it is enrolled for
# SNAPY_TEST_PYTHONPATH below; the raw add_test ones drive a built binary and import none.
function(snapy_add_python_test name)
  cmake_parse_arguments(ARG "" "TIMEOUT;SCRIPT" "LABELS;ARGS" ${ARGN})
  if(NOT ARG_SCRIPT)
    set(ARG_SCRIPT ${name}.py)
  endif()
  add_test(
    NAME ${name}_python
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/${ARG_SCRIPT} ${ARG_ARGS}
  )
  set_tests_properties(${name}_python PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    LABELS "${ARG_LABELS}"
  )
  if(ARG_TIMEOUT)
    set_tests_properties(${name}_python PROPERTIES TIMEOUT ${ARG_TIMEOUT})
  endif()
  set_property(GLOBAL APPEND PROPERTY SNAPY_PYTHON_TESTS ${name}_python)
endfunction()

snapy_add_python_test(test_eb_advection TIMEOUT 180 LABELS "python;weighted-srd")
snapy_add_python_test(test_eb_moist TIMEOUT 120 LABELS "python;weighted-srd")
snapy_add_python_test(test_eb_gravity TIMEOUT 120 LABELS "python;weighted-srd")
# embedded gravity with ideal-moist and moist-mixture (zero vapor, moist rest, wall pressure)
snapy_add_python_test(test_eb_moist_gravity TIMEOUT 300 LABELS "python;weighted-srd")
snapy_add_python_test(test_eb_sedimentation TIMEOUT 300 LABELS "python;weighted-srd")
snapy_add_python_test(test_eb_distributed TIMEOUT 120 LABELS "python;weighted-srd")
# #405: flux-covariance with embedded gravity, paired with the corrected-PE
# gravity work (install, pairing, conservation, seams)
snapy_add_python_test(test_eb_flux_covariance TIMEOUT 600 LABELS "python;weighted-srd")
snapy_add_python_test(test_mesh_exchange LABELS "python;exchange")
snapy_add_python_test(test_cubed_sphere_vertical_velocity_exchange
                      LABELS "python;exchange;cubed-sphere;diagnostic")
# periodic corner ghosts from the diagonal neighbour (V3 S step (2), P)
snapy_add_python_test(test_periodic_corners TIMEOUT 120 LABELS "python;exchange")
# S-L1: a second Mesh in the same process leaves the first one bitwise
snapy_add_python_test(test_mesh_second_instance TIMEOUT 900 LABELS "python;exchange")
snapy_add_python_test(test_jit_user_forcing TIMEOUT 30 LABELS "python;forcing")
# a gnomonic block's netcdf lon/lat are its coordinate's (cubed layout, nb1 = 2)
snapy_add_python_test(test_netcdf_cubed_lonlat TIMEOUT 120 LABELS "python;output")
set_tests_properties(test_netcdf_cubed_lonlat_python PROPERTIES
                     SKIP_RETURN_CODE 125)
snapy_add_python_test(test_fix_vapor_reports_failure TIMEOUT 60 LABELS "python;eos;positivity")
snapy_add_python_test(test_fix_vapor_stale_count TIMEOUT 60 LABELS "python;eos;positivity;redo")
snapy_add_python_test(test_fix_vapor_counts_every_column TIMEOUT 120 LABELS "python;eos;positivity")
snapy_add_python_test(test_implicit_advection_cfl TIMEOUT 60 LABELS "python;hydro;implicit")
# axial angular momentum in flux form on six cubed-sphere panels (#314)
# FaceFloor counts on the FP32 split path (V3 C5)
snapy_add_python_test(test_fp32_face_floor_counts TIMEOUT 300
                      LABELS "python;hydro;fp32-foundations")
snapy_add_python_test(test_face_event_counts TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_axial_momentum_flux_form TIMEOUT 1200
                      LABELS "python;cubed-sphere;hydro;conservation")
snapy_add_python_test(test_implicit_gravity_tall_column TIMEOUT 120 LABELS "python;hydro;implicit;gravity")
# the same ladder on one cubed-sphere face block, where the corrected-PE work carries the
# centroid term (#300)
snapy_add_python_test(test_implicit_gravity_tall_column_cubed SCRIPT test_implicit_gravity_tall_column.py
                      ARGS --geometry gnomonic-equiangle TIMEOUT 120
                      LABELS "python;hydro;implicit;gravity;cubed-sphere")
# past the wall mode of a lumped wall row: vertical acoustic Courant 1000 and 2000
# (N dt 113 and 227), where both corrected-PE wall rows must be inside the operator
snapy_add_python_test(test_implicit_gravity_tall_column_large_courant
                      SCRIPT test_implicit_gravity_tall_column.py
                      ARGS --courants 1000 2000 TIMEOUT 300
                      LABELS "python;hydro;implicit;gravity")
# #299: the runner above fails when a ladder child dies or prints an incomplete ladder
snapy_add_python_test(test_tall_column_runner_child_failure TIMEOUT 120 LABELS "python;hydro;implicit")
snapy_add_python_test(test_implicit_face_work_operator TIMEOUT 300 LABELS "python;hydro;implicit;gravity")
snapy_add_python_test(test_implicit_stratified_solid TIMEOUT 300 LABELS "python;hydro;implicit;gravity")
snapy_add_python_test(test_const_gravity_options TIMEOUT 60 LABELS "python;hydro;gravity")
snapy_add_python_test(test_gravity_work_radial_exact TIMEOUT 300 LABELS "python;hydro;gravity")
snapy_add_python_test(test_python_option_print LABELS "python;options")
snapy_add_python_test(test_implicit_options_type TIMEOUT 60 LABELS "python;implicit")
snapy_add_python_test(test_shear_cfl TIMEOUT 60 LABELS "python;hydro;implicit")
snapy_add_python_test(test_check_redo_floor TIMEOUT 60 LABELS "python;mesh;redo")
snapy_add_python_test(test_check_redo_saturation TIMEOUT 60 LABELS "python;mesh;redo;eos")
# a redo restores the EfStatus positivity meters with the flux register
snapy_add_python_test(test_redo_positivity_meters TIMEOUT 300 LABELS "python;mesh;redo;positivity")
# lane K, S-K1: the ThermoY failure counter in the reset list and the retry stack
snapy_add_python_test(test_sk1_failure_counter TIMEOUT 120 LABELS "python;mesh;redo;eos")
# lane K, S-K2: the active set snapshot at stage 0, restored on a retry (K-G5)
snapy_add_python_test(test_sk2_active_set TIMEOUT 180 LABELS "python;mesh;redo;eos")
snapy_add_python_test(test_sk4_chemistry_source TIMEOUT 600 LABELS "python;mesh;eos;kinetics")
snapy_add_python_test(test_sk4_mesh_chemistry TIMEOUT 600 LABELS "python;mesh;eos;kinetics")
# A Mesh runs chemistry in the bare block's order relative to the axial closure
snapy_add_python_test(test_mesh_chemistry_order TIMEOUT 600 LABELS "python;mesh;eos;kinetics")
snapy_add_python_test(test_eos_temp2inteng TIMEOUT 60 LABELS "python;eos")
# a submodule handle (block.module("hydro.eos")) keeps its block alive
snapy_add_python_test(test_module_outlives_block TIMEOUT 120 LABELS "python;eos")
# EF-13: the ideal-moist species sums give bitwise-equal x2 columns
snapy_add_python_test(test_eos_species_sum_layout TIMEOUT 120 LABELS "python;eos")
# fp32 roadmap Step 1a: anomaly storage of hydro_u
snapy_add_python_test(test_anomaly_storage TIMEOUT 600 LABELS "python;eos;anomaly")
# the base arm is the unlimited scheme and must go negative; with the face-flux
# covariance on (the default, #289) the donor limiter runs in every arm
snapy_add_python_test(test_flux_positivity ARGS --flux-covariance 0 TIMEOUT 300
                      LABELS "python;positivity")
snapy_add_python_test(test_flux_positivity_cubedsphere TIMEOUT 300
                      LABELS "python;positivity;cubed-sphere")
# with the covariance on (the default) the donor limiter runs in the base arm
# too; this arm keeps the unlimited base arm covered
snapy_add_python_test(test_flux_positivity_cubedsphere_cov_off
                      SCRIPT test_flux_positivity_cubedsphere.py
                      ARGS --flux-covariance 0 TIMEOUT 300
                      LABELS "python;positivity;cubed-sphere")
# UCzhangxi/snapy#44 (B1): the six-panel scalar seam test with the x2/x3
# face-flux covariance on, whose x1 differences read the cross-panel face
# states' x1 ghost rows next to the radial walls
snapy_add_python_test(test_flux_positivity_cubedsphere_flux_covariance
                      SCRIPT test_flux_positivity_cubedsphere.py
                      ARGS --flux-covariance 1 TIMEOUT 300
                      LABELS "python;positivity;cubed-sphere")
snapy_add_python_test(test_flux_positivity_cubedsphere_moist TIMEOUT 300
                      LABELS "python;positivity;cubed-sphere")
snapy_add_python_test(test_roe_cubed_sphere_rest TIMEOUT 120
                      LABELS "python;riemann;cubed-sphere")
# UCzhangxi/snapy#319: shallow-roe on the cubed sphere refuses dir: xy
snapy_add_python_test(test_shallow_roe_cubed_sphere_dir TIMEOUT 120
                      LABELS "python;riemann;cubed-sphere")
snapy_add_python_test(test_cubed_sphere_cell_volume TIMEOUT 120
                      LABELS "python;coordinate;cubed-sphere")
snapy_add_python_test(test_wall4_sphere TIMEOUT 300 LABELS "python;cubed-sphere")
snapy_add_python_test(test_stage2_cubed_stretched ARGS --device cpu TIMEOUT 3600
                      LABELS "python;coordinate;cubed-sphere;stage2")
if(CUDA)
  snapy_add_python_test(test_stage2_cubed_stretched_cuda SCRIPT test_stage2_cubed_stretched.py
                        ARGS --device cuda TIMEOUT 3600 LABELS "python;coordinate;cubed-sphere;stage2")
endif()
snapy_add_python_test(test_outflow_stale_ghosts TIMEOUT 120
                      LABELS "python;boundary;implicit;cubed-sphere")
snapy_add_python_test(test_tracer_dry_convention TIMEOUT 120 LABELS "python;scalar;implicit;forcing")
snapy_add_python_test(test_mps_matches_cpu TIMEOUT 300 LABELS "python;mps")
set_tests_properties(test_mps_matches_cpu_python PROPERTIES SKIP_RETURN_CODE 125)
snapy_add_python_test(test_eos_species_registry TIMEOUT 120 LABELS "python;eos")
snapy_add_python_test(test_stage_forcing_dry_tracer TIMEOUT 60 LABELS "python;forcing;scalar")
snapy_add_python_test(test_forcing_species_clip TIMEOUT 120 LABELS "python;forcing;positivity")
snapy_add_python_test(test_dry_carry_zero_base TIMEOUT 60 LABELS "python;forcing;scalar")
snapy_add_python_test(test_local_horizontal_cells TIMEOUT 60 LABELS "python;mesh;coordinate")
snapy_add_python_test(test_diffusion_x1_scale TIMEOUT 120 LABELS "python;forcing")
snapy_add_python_test(test_horizontal_flux_covariance TIMEOUT 180 LABELS "python;hydro")
# conversion-order 4: the x2 face mass flux converges at fourth order
snapy_add_python_test(test_conversion4_face_mass TIMEOUT 120 LABELS "python;hydro")
# dynamics/x1-mass-covariance at conversion-order 4 corrects only W(u) cells
snapy_add_python_test(test_x1_mass_covariance_key4 TIMEOUT 120 LABELS "python;hydro")
snapy_add_python_test(test_flux_covariance_rows TIMEOUT 300
                      LABELS "python;hydro;cubed-sphere")
snapy_add_python_test(test_flux_covariance_seams TIMEOUT 300
                      LABELS "python;hydro;cubed-sphere")
# which flux rows the covariance changes: Cartesian vs curved, dry vs moist
snapy_add_python_test(test_flux_covariance_rowset TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_wb_ref4_order TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_x1_centroid_rest TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_radial_order TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_fp32_split SCRIPT test_perturbation_flux_split.py
  ARGS --precision float32 TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_compute TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_horizontal_sweep TIMEOUT 120 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_science TIMEOUT 300 LABELS "python;hydro;fp32-science")
# no cuda label: its setup checks run on CPU builds too; the capture part
# skips without a CUDA device
snapy_add_python_test(test_stage_executor_capture TIMEOUT 300 LABELS "python;hydro;fp32-science")
snapy_add_python_test(test_execution_capability TIMEOUT 120 LABELS "python;hydro")
snapy_add_python_test(test_graph_pool_recapture TIMEOUT 600 LABELS "python;hydro")
snapy_add_python_test(test_graph_user_forcing TIMEOUT 600 LABELS "python;hydro;forcing")
snapy_add_python_test(test_cubed_sphere_fp32_rest SCRIPT test_cubed_sphere_cell_volume.py
                      ARGS --split-precision float32 TIMEOUT 300
                      LABELS "python;hydro;cubed-sphere;fp32-foundations")
snapy_add_python_test(test_jw06 TIMEOUT 300 LABELS "python;hydro;cubed-sphere;fp32-foundations")
snapy_add_python_test(test_jw06_subdivided SCRIPT test_jw06.py ARGS --subdivide 2
                      TIMEOUT 300 LABELS "python;hydro;cubed-sphere;fp32-foundations")
snapy_add_python_test(test_cubed_sphere_capture TIMEOUT 900 LABELS "python;hydro")
# a stretched x1 (explicit faces) cubed sphere captures: no host copy of the
# x1 reference rows inside a captured segment
snapy_add_python_test(test_graph_stretched_x1 TIMEOUT 900 LABELS "python;hydro")
# the panel-seam rotation operands are built once per grid and rebuilt on a change
snapy_add_python_test(test_seam_rotation_cache TIMEOUT 300 LABELS "python;hydro;cubed-sphere")
snapy_add_python_test(test_mesh_capture_moist TIMEOUT 900 LABELS "python;hydro;eos")
snapy_add_python_test(test_graph_builtin_forcing TIMEOUT 900 LABELS "python;hydro;forcing")
snapy_add_python_test(test_graph_radial_dt TIMEOUT 300 LABELS "python;hydro;forcing")
# the shipped dry Straka (ideal-gas, lmars; 1 and 2 blocks; no forcing) captures
snapy_add_python_test(test_graph_capture_lifts TIMEOUT 600 LABELS "python;hydro")
# the EOS limiter on a dry state and on ideal-moist species rows captures
snapy_add_python_test(test_graph_eos_limiter_dry TIMEOUT 900 LABELS "python;hydro;eos")
# integration.execution defaults to cuda-graph on a CUDA device, eager on CPU
snapy_add_python_test(test_default_execution TIMEOUT 600 LABELS "python;hydro")
set_tests_properties(test_default_execution_python PROPERTIES SKIP_RETURN_CODE 125)
# #314: an outflow boundary is refused before a capture; CPU part on every build
snapy_add_python_test(test_graph_outflow_refused TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_sk3_capture_moist TIMEOUT 600 LABELS "python;hydro;eos;fp32-science")
# V3 C4: an implicit scheme captures; one capture per stage serves every dt
snapy_add_python_test(test_graph_implicit_dt TIMEOUT 900 LABELS "python;hydro;implicit")
# rk3s4 in the capture allow-list: four stages capture and replay at every dt,
# strict, bitwise against eager, with the vertical implicit correction on
snapy_add_python_test(test_graph_rk3s4_strict TIMEOUT 900 LABELS "python;hydro;implicit")
# V3 C: the chemistry slot as an eager segment beside captured ones, and the
# vertical implicit correction (with its predicated FP64 retry) under graph
snapy_add_python_test(test_graph_chemistry_slot TIMEOUT 600 LABELS "python;hydro;eos")
# V3 C5: a Mesh with chemistry captures its blocks' stages, chemistry an eager
# segment of each block's last stage
snapy_add_python_test(test_graph_mesh_chemistry TIMEOUT 900 LABELS "python;hydro;eos")
snapy_add_python_test(test_graph_implicit TIMEOUT 600 LABELS "python;hydro;implicit")
# audit-3 lead 4: with the x1 flux off the implicit solve books its transfers
# in the register
snapy_add_python_test(test_implicit_register_x1_off TIMEOUT 600 LABELS "python;hydro;implicit")
# the block's EfStatus meters (positivity census, lim_cut/lim_flux) and the
# budget line under graph equal eager: the capture warm-ups count nothing
snapy_add_python_test(test_graph_positivity_meters_match_eager TIMEOUT 600 LABELS "python;hydro;eos")
# a Mesh of many blocks captures: no two concurrent captures share a stream
snapy_add_python_test(test_graph_mesh_many_blocks TIMEOUT 600 LABELS "python;hydro")
# P1: two ranks under torchrun capture together and equal eager ranks bitwise
snapy_add_python_test(test_rank_capture TIMEOUT 3600 LABELS "python;hydro;parallel")
set_tests_properties(test_rank_capture_python PROPERTIES PROCESSORS 2)
snapy_add_python_test(test_mesh_block_job_failure TIMEOUT 600 LABELS "python;hydro")
snapy_add_python_test(test_mesh_restep_after_failure TIMEOUT 1200 LABELS "python;hydro")
# the graph tests end with tests/cuda_build.py's SKIP_RETURN_CODE when the build
# has no CUDA (or no device is visible): ctest reports them skipped, not passed,
# after any CPU part they run
set_tests_properties(
  test_stage_executor_capture_python test_execution_capability_python
  test_graph_pool_recapture_python test_graph_user_forcing_python
  test_cubed_sphere_capture_python test_mesh_capture_moist_python
  test_graph_builtin_forcing_python test_graph_radial_dt_python test_graph_capture_lifts_python test_graph_outflow_refused_python
  test_graph_eos_limiter_dry_python
  test_sk3_capture_moist_python test_graph_implicit_dt_python
  test_graph_rk3s4_strict_python
  test_graph_chemistry_slot_python test_graph_mesh_chemistry_python
  test_graph_implicit_python test_graph_stretched_x1_python
  test_graph_positivity_meters_match_eager_python
  test_graph_mesh_many_blocks_python
  test_rank_capture_python
  test_mesh_block_job_failure_python
  test_mesh_restep_after_failure_python
  test_implicit_register_x1_off_python
  PROPERTIES SKIP_RETURN_CODE 125)
snapy_add_python_test(test_fp32_restart TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-restart")
snapy_add_python_test(test_fp32_policy TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_implicit TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_vic_pivot TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-compute")
snapy_add_python_test(test_fp32_compute_1000 SCRIPT test_fp32_compute.py
  ARGS --steps 1000 TIMEOUT 600 LABELS "python;hydro;fp32-acceptance")
snapy_add_python_test(test_fp32_jupiter TIMEOUT 600 LABELS "python;hydro;fp32-acceptance")
snapy_add_python_test(test_perturbation_flux_split TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-dynamics")
# lane 2: an FP32 perturbation step performs no dtype conversion (CUDA probe)
# lane 5: the key-on JW06 C24 state starts as balanced as the key-off one (t = 0 radial tendency)
snapy_add_python_test(test_pert_jw06_balance TIMEOUT 600 LABELS "python;hydro;perturbation;lane5")
snapy_add_python_test(test_perturbation_no_cast TIMEOUT 300 LABELS "python;hydro;perturbation;cuda")
# the probe needs a CUDA build and a visible device; without one it ends with
# tests/cuda_build.py's SKIP_RETURN_CODE, which ctest then reports as skipped
set_tests_properties(test_perturbation_no_cast_python PROPERTIES SKIP_RETURN_CODE 125)
# lane 3: a moist FP32 perturbation step converts only in the phase step's FP64 solve (CPU, and CUDA when built)
snapy_add_python_test(test_perturbation_moist_no_cast TIMEOUT 300 LABELS "python;hydro;perturbation")
# #443: FP32 LMARS under dynamics.perturbation, one case per promise (admission,
# no-cast on CUDA, Cartesian rest); nocast skips (125) without a CUDA build
foreach(case admission nocast rest)
  snapy_add_python_test(test_lmars_fp32_${case} SCRIPT test_lmars_fp32_perturbation.py
    ARGS --case ${case} TIMEOUT 300 LABELS "python;hydro;perturbation;fp32-dynamics")
endforeach()
set_tests_properties(test_lmars_fp32_nocast_python PROPERTIES SKIP_RETURN_CODE 125)
# a 2-block FP32 perturbation Mesh.initialize returns (no GIL deadlock in run_block_jobs);
# each arm runs in a child under a 90 s limit, so a hang fails instead of stalling ctest
snapy_add_python_test(test_mesh_initialize_gil TIMEOUT 240
                      LABELS "python;mesh;perturbation;fp32-dynamics")
# lane 2: at t = 0 the FP32 stored departures are within 1 ulp32 of the departure (CPU, and CUDA when built)
snapy_add_python_test(test_fp32_init_departures TIMEOUT 300 LABELS "python;hydro;perturbation;fp32-dynamics")
snapy_add_python_test(test_perturbation_flux TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-dynamics")
snapy_add_python_test(test_perturbation_flux_x1_mass_covariance SCRIPT test_perturbation_flux.py
  ARGS --x1-mass-covariance TIMEOUT 300 LABELS "python;hydro;fp32-foundations;fp32-dynamics")
foreach(case rest pulse coupled vic_precision)
  snapy_add_python_test(test_acoustic_sphere_${case} SCRIPT test_acoustic_sphere.py
    ARGS --case ${case} TIMEOUT 300 LABELS "python;hydro;perturbation")
endforeach()
snapy_add_python_test(test_acoustic_sphere_graph SCRIPT test_acoustic_sphere.py
  ARGS --case graph TIMEOUT 300 LABELS "python;hydro;perturbation;cuda")
set_tests_properties(test_acoustic_sphere_graph_python PROPERTIES SKIP_RETURN_CODE 125)
snapy_add_python_test(test_pert_tracer_walls SCRIPT test_acoustic_coupling.py
  ARGS --case tracer_walls TIMEOUT 120 LABELS "python;scalar;perturbation")
snapy_add_python_test(test_acoustic_coupling TIMEOUT 300 LABELS "python;hydro;perturbation")
# lane 5 (#436): the perturbation form on the cubed sphere, one case per promise
foreach(case admission reference rest seam x1face cache gravity_work total_sources graph)
  snapy_add_python_test(test_pert_sphere_${case} SCRIPT test_pert_sphere.py
    ARGS --case ${case} TIMEOUT 900 LABELS "python;hydro;perturbation;lane5")
endforeach()
snapy_add_python_test(test_conversion_order TIMEOUT 600 LABELS "python;hydro")
# conversion-order 4: fourth order in the two cells at a 1.5x x1 width jump
snapy_add_python_test(test_conversion_width_jump TIMEOUT 300 LABELS "python;hydro")
snapy_add_python_test(test_balance_column_order4 TIMEOUT 60 LABELS "python;hydro")
snapy_add_python_test(test_radial_order_x1_centroid SCRIPT test_radial_order.py
                      ARGS --x1-centroid TIMEOUT 300 LABELS "python;hydro")
# #289: a passive scalar and the same tracer as a hydro species, covariance on and off
snapy_add_python_test(test_scalar_flux_covariance TIMEOUT 300 LABELS "python;hydro;scalar")
snapy_add_python_test(test_scalar_stratified TIMEOUT 300 LABELS "python;scalar")
# upper-bound must not drive a donor negative
snapy_add_python_test(test_scalar_upper_bound_donor TIMEOUT 300 LABELS "python;scalar")
# tracer and species ratios under the species positivity limiter (#338)
snapy_add_python_test(test_tracer_ratio TIMEOUT 120 LABELS "python;hydro;scalar;positivity;fp32-foundations")
# #289: the same, on a column split in x1, four blocks in one process vs one
snapy_add_python_test(test_scalar_cov_x1_split TIMEOUT 300 LABELS "python;hydro;scalar")
# #298: the x1 stencil caches on blocks with too few x1 cells
snapy_add_python_test(test_stencil_cache_small_block TIMEOUT 300 LABELS "python;hydro")
# the x1 density reference at a 1.5 cell-width jump: the jump-cell state error
# converges at order 4 (conversion-order 4) and 1.8 (conversion-order 2) or better
snapy_add_python_test(test_density_ref_width_jump TIMEOUT 300 LABELS "python;hydro")

# CUDA variants reuse the same scripts and assertions.
if(CUDA)
  snapy_add_python_test(test_fp32_horizontal_sweep_cuda
    SCRIPT test_fp32_horizontal_sweep.py ARGS --device cuda
    TIMEOUT 120 LABELS "python;hydro;cuda;fp32-foundations;fp32-compute")
  set_tests_properties(test_fp32_horizontal_sweep_cuda_python
    PROPERTIES SKIP_RETURN_CODE 125)
  snapy_add_python_test(test_anomaly_storage_cuda
    SCRIPT test_anomaly_storage.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;anomaly;cuda;fp32-foundations")
  snapy_add_python_test(test_fix_vapor_reports_failure_cuda
    SCRIPT test_fix_vapor_reports_failure.py ARGS --device cuda
    TIMEOUT 60 LABELS "python;eos;positivity;cuda")
  snapy_add_python_test(test_fix_vapor_stale_count_cuda
    SCRIPT test_fix_vapor_stale_count.py ARGS --device cuda
    TIMEOUT 60 LABELS "python;eos;positivity;redo;cuda")
  snapy_add_python_test(test_check_redo_saturation_cuda
    SCRIPT test_check_redo_saturation.py ARGS --device cuda
    TIMEOUT 60 LABELS "python;mesh;redo;eos;cuda")
  snapy_add_python_test(test_sk1_failure_counter_cuda
    SCRIPT test_sk1_failure_counter.py ARGS --device cuda
    TIMEOUT 60 LABELS "python;mesh;redo;eos;cuda")
  snapy_add_python_test(test_sk2_active_set_cuda
    SCRIPT test_sk2_active_set.py ARGS --device cuda
    TIMEOUT 180 LABELS "python;mesh;redo;eos;cuda")
  snapy_add_python_test(test_sk4_chemistry_source_cuda
    SCRIPT test_sk4_chemistry_source.py ARGS --device cuda
    TIMEOUT 600 LABELS "python;mesh;eos;kinetics;cuda")
  snapy_add_python_test(test_sk4_mesh_chemistry_cuda
    SCRIPT test_sk4_mesh_chemistry.py ARGS --device cuda
    TIMEOUT 600 LABELS "python;mesh;eos;kinetics;cuda")
  snapy_add_python_test(test_conversion_order_cuda SCRIPT test_conversion_order.py
    ARGS --device cuda TIMEOUT 600 LABELS "python;hydro;cuda")
  snapy_add_python_test(test_flux_positivity_cubedsphere_cuda
    SCRIPT test_flux_positivity_cubedsphere.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;positivity;cubed-sphere;cuda")
  snapy_add_python_test(test_flux_positivity_cubedsphere_moist_cuda
    SCRIPT test_flux_positivity_cubedsphere_moist.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;positivity;cubed-sphere;cuda")
  snapy_add_python_test(test_implicit_face_work_operator_cuda SCRIPT test_implicit_face_work_operator.py
    ARGS --device cuda TIMEOUT 300 LABELS "python;hydro;implicit;gravity;cuda")
  snapy_add_python_test(test_implicit_gravity_tall_column_large_courant_cuda
    SCRIPT test_implicit_gravity_tall_column.py ARGS --device cuda --courants 1000 2000
    TIMEOUT 300 LABELS "python;hydro;implicit;gravity;cuda")
  snapy_add_python_test(test_vic_moist_device
    TIMEOUT 120 LABELS "python;implicit;cuda")
  snapy_add_python_test(test_wb_ref4_order_cuda
    SCRIPT test_wb_ref4_order.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;cuda")
  snapy_add_python_test(test_x1_centroid_rest_cuda
    SCRIPT test_x1_centroid_rest.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;cuda")
  snapy_add_python_test(test_radial_order_cuda
    SCRIPT test_radial_order.py ARGS --device cuda TIMEOUT 300 LABELS "python;hydro;cuda")
  snapy_add_python_test(test_radial_order_x1_centroid_cuda SCRIPT test_radial_order.py
    ARGS --device cuda --x1-centroid TIMEOUT 300 LABELS "python;hydro;cuda")
  snapy_add_python_test(test_gravity_work_radial_exact_cuda
    SCRIPT test_gravity_work_radial_exact.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;gravity;cuda")
  snapy_add_python_test(test_scalar_flux_covariance_cuda
    SCRIPT test_scalar_flux_covariance.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;scalar;cuda")
  snapy_add_python_test(test_scalar_upper_bound_donor_cuda
    SCRIPT test_scalar_upper_bound_donor.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;scalar;cuda")
  snapy_add_python_test(test_tracer_ratio_cuda
    SCRIPT test_tracer_ratio.py ARGS --device cuda
    TIMEOUT 120 LABELS "python;hydro;scalar;positivity;cuda")
  snapy_add_python_test(test_tracer_dry_convention_cuda
    SCRIPT test_tracer_dry_convention.py ARGS --device cuda
    TIMEOUT 120 LABELS "python;scalar;implicit;forcing;cuda")
  set_tests_properties(
    test_anomaly_storage_cuda_python
    test_fix_vapor_reports_failure_cuda_python
    test_fix_vapor_stale_count_cuda_python
    test_check_redo_saturation_cuda_python
    test_sk1_failure_counter_cuda_python
    test_sk2_active_set_cuda_python
    test_sk4_chemistry_source_cuda_python
    test_sk4_mesh_chemistry_cuda_python
    test_flux_positivity_cubedsphere_cuda_python
    test_flux_positivity_cubedsphere_moist_cuda_python
    test_vic_moist_device_python
    test_conversion_order_cuda_python
    test_implicit_gravity_tall_column_large_courant_cuda_python
    test_wb_ref4_order_cuda_python
    test_x1_centroid_rest_cuda_python
    test_radial_order_cuda_python
    test_radial_order_x1_centroid_cuda_python
    test_gravity_work_radial_exact_cuda_python
    test_scalar_flux_covariance_cuda_python
    test_scalar_upper_bound_donor_cuda_python
    test_tracer_ratio_cuda_python
    test_tracer_dry_convention_cuda_python
    PROPERTIES SKIP_RETURN_CODE 125)
  # the density-reference width-jump ladder on the GPU
  snapy_add_python_test(test_density_ref_width_jump_cuda
    SCRIPT test_density_ref_width_jump.py ARGS --device cuda
    TIMEOUT 300 LABELS "python;hydro;cuda")
  set_tests_properties(test_density_ref_width_jump_cuda_python
    PROPERTIES SKIP_RETURN_CODE 125)
endif()

# Checks the SNAPY_TEST_PYTHONPATH wiring below. Its own PYTHONPATH stands in for the
# caller's and must survive behind SNAPY_TEST_PYTHONPATH.
set(_marker "${CMAKE_CURRENT_BINARY_DIR}/caller_pythonpath_marker")
if(SNAPY_TEST_PYTHONPATH)
  set(_import_path_args "${SNAPY_TEST_PYTHONPATH}" "${_marker}")
endif()
snapy_add_python_test(test_python_import_path LABELS "python" ARGS ${_import_path_args})
set_tests_properties(test_python_import_path_python PROPERTIES
  ENVIRONMENT "PYTHONPATH=${_marker}"
  SKIP_RETURN_CODE 125
)

snapy_add_python_test(test_example_ic_stretched TIMEOUT 120 LABELS "python;examples"
  ARGS --exe ${CMAKE_BINARY_DIR}/bin/run_hydro.${buildl})
set_tests_properties(test_example_ic_stretched_python PROPERTIES
                     SKIP_RETURN_CODE 125)

file(GLOB inputs *.yaml *.py)
# create tests folder if does not exist
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
foreach(input ${inputs})
  get_filename_component(input_name ${input} NAME)
  execute_process(COMMAND ln -sf ${input} ${CMAKE_BINARY_DIR}/tests/${input_name})
endforeach()

if (DEFINED KINTERA_DATA_DIR AND EXISTS "${KINTERA_DATA_DIR}/nasa9.dat")
  execute_process(
    COMMAND ln -sf ${KINTERA_DATA_DIR}/nasa9.dat
            ${CMAKE_BINARY_DIR}/tests/nasa9.dat)
endif()

# ---- Python ctests: say which snapy they test -------------------------------------------
# `COMMAND ${Python3_EXECUTABLE} <test>.py` imports `snapy` through sys.path, so with nothing
# set these exercise whatever snapy is installed, not the tree they were configured from --
# a false red when the branch is fine and the install is stale, and a false green when the
# branch is broken and the install is fine. cmake builds only the C++ libraries here (the
# importable package comes from `pip install`), so there is nothing in the build tree to point
# at by default; give the directory that holds this build's installed snapy:
#     cmake -B build -DSNAPY_TEST_PYTHONPATH=/path/to/site-packages
set(SNAPY_TEST_PYTHONPATH "" CACHE PATH
    "PYTHONPATH for the *_python ctests; empty means they test the installed snapy")
get_property(SNAPY_PYTHON_TESTS GLOBAL PROPERTY SNAPY_PYTHON_TESTS)
if(SNAPY_TEST_PYTHONPATH)
  # Prepend, do not replace: the caller's PYTHONPATH may be what selects the kintera/pyharp
  # this tree was configured against, and a test's own ENVIRONMENT must survive.
  set_tests_properties(${SNAPY_PYTHON_TESTS} PROPERTIES ENVIRONMENT_MODIFICATION
                       "PYTHONPATH=path_list_prepend:${SNAPY_TEST_PYTHONPATH}")
  message(STATUS "python ctests import snapy from ${SNAPY_TEST_PYTHONPATH}")
else()
  message(WARNING
    "SNAPY_TEST_PYTHONPATH is unset: the *_python ctests will import the installed snapy, "
    "not this tree. Their verdicts do not constrain this branch.")
endif()

# ============= #
# Example Tests #
# ============= #
add_test(NAME test_double_mach
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_double_mach.py
          $<TARGET_FILE:double_mach.${buildl}> ${CMAKE_SOURCE_DIR}/examples/double_mach.yaml)
set_tests_properties(test_double_mach PROPERTIES TIMEOUT 120 LABELS "reference;hydro"
                     ENVIRONMENT "OMP_NUM_THREADS=2")
if(CUDA)
  add_test(NAME test_double_mach_cuda
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_double_mach.py
            $<TARGET_FILE:double_mach.${buildl}> ${CMAKE_SOURCE_DIR}/examples/double_mach.yaml --device cuda)
  set_tests_properties(test_double_mach_cuda PROPERTIES TIMEOUT 180 LABELS "reference;hydro;cuda"
                       SKIP_RETURN_CODE 125 ENVIRONMENT "OMP_NUM_THREADS=2")
endif()
set(reference_examples straka)
if(FULL_TESTS)
  list(APPEND reference_examples shallow_xy shallow_splash)
endif()
foreach(example IN LISTS reference_examples)
  add_test(NAME test_${example}
           COMMAND ${CMAKE_COMMAND} -Dbuildl=release
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/run_${example}.cmake)
  set_tests_properties(test_${example} PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    LABELS "reference")
endforeach()

# straka at cfl 1.6 needs redos: a non-finite step must reach check_redo
# (face-based gravity work, V3 I-7), not stop the run
add_test(NAME test_straka_redo
         COMMAND ${CMAKE_COMMAND} -Dbuildl=release
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/run_straka_redo.cmake)
set_tests_properties(test_straka_redo PROPERTIES
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
  TIMEOUT 600)

add_test(
  NAME test_bryan_balance_ic
  COMMAND ${CMAKE_COMMAND}
          -Dbuildl=release
          -P ${CMAKE_CURRENT_SOURCE_DIR}/run_bryan_balance_ic.cmake
)

# three bryan runs, 6.4-6.8 s on one 16-core CPU node: three times that
set_tests_properties(test_bryan_balance_ic PROPERTIES
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
  TIMEOUT 21
)

if (NOT APPLE)
    add_test(
      NAME test_restart_multiblock
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/run_restart_multiblock.py
              --build-dir ${CMAKE_BINARY_DIR}
              --build-type release
    )

    set_tests_properties(test_restart_multiblock PROPERTIES
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
      TIMEOUT 600
      LABELS "restart;examples"
    )

    # a failed netCDF-C call in the netcdf writer stops the run (#429): a
    # preloaded library makes one call fail (RTLD_NEXT, Linux only)
    if(NETCDF)
      add_library(netcdf_fault_inject MODULE netcdf_fault_inject.c)
      target_link_libraries(netcdf_fault_inject PRIVATE ${CMAKE_DL_LIBS})
      add_test(
        NAME test_netcdf_return_codes
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/run_netcdf_return_codes.py
                --build-dir ${CMAKE_BINARY_DIR}
                --build-type release
                --inject $<TARGET_FILE:netcdf_fault_inject>
      )
      set_tests_properties(test_netcdf_return_codes PROPERTIES
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
        TIMEOUT 300
        SKIP_RETURN_CODE 125
        LABELS "output;examples"
      )
    endif()

    # a failed combine on the root rank stops every rank (two ranks, gloo)
    add_test(
      NAME test_combine_root_throw
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/run_combine_root_throw.py
              --build-dir ${CMAKE_BINARY_DIR}
              --build-type release
    )
    set_tests_properties(test_combine_root_throw PROPERTIES
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
      TIMEOUT 300
      SKIP_RETURN_CODE 125
      LABELS "output;examples"
    )

    set(restart_tests
      cycle_limit
      dt_change
      output_schedule
      key_collision
      inplace_reorder)
    foreach(restart_test IN LISTS restart_tests)
      add_test(
        NAME test_restart_${restart_test}
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/run_restart_${restart_test}.py
                --build-dir ${CMAKE_BINARY_DIR}
                --build-type release
      )
      set_tests_properties(test_restart_${restart_test} PROPERTIES
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
        TIMEOUT 600
        SKIP_RETURN_CODE 125
        LABELS "restart;examples"
      )
    endforeach()

    add_test(
      NAME test_netcdf_axis_attrs
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_netcdf_axis_attrs.py
              --build-dir ${CMAKE_BINARY_DIR}
              --build-type release
    )
    set_tests_properties(test_netcdf_axis_attrs PROPERTIES
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
      TIMEOUT 300
      SKIP_RETURN_CODE 125
      LABELS "output;examples"
    )

    add_test(
      NAME test_restart_resume_schedule
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/test_restart_resume_schedule.py
              --build-dir ${CMAKE_BINARY_DIR}
              --build-type release
    )
    set_tests_properties(test_restart_resume_schedule PROPERTIES
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
      TIMEOUT 600
      SKIP_RETURN_CODE 125
      LABELS "restart;examples"
    )
endif()

setup_parallel_test(test_mesh_multi_block 2)

if(NOT APPLE OR FULL_TESTS)
  add_test(
    NAME test_exchange_decomp
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_exchange_decomp.py
            --build-dir ${CMAKE_BINARY_DIR}
            --build-type release
  )

  set_tests_properties(test_exchange_decomp PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    PROCESSORS 6
    RUN_SERIAL TRUE
    TIMEOUT 1200
    LABELS "decomp;gloo"
  )
endif()

if(FULL_TESTS)
  add_test(
    NAME test_shallow_splash_decomp
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_shallow_splash_decomp.py
            --build-dir ${CMAKE_BINARY_DIR}
            --build-type release
            --backend gloo
  )

  set_tests_properties(test_shallow_splash_decomp PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    PROCESSORS 6
    RUN_SERIAL TRUE
    TIMEOUT 2400
    LABELS "decomp;gloo"
  )

  add_test(
    NAME test_shallow_xy_decomp
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_shallow_xy_decomp.py
            --build-dir ${CMAKE_BINARY_DIR}
            --build-type release
  )

  set_tests_properties(test_shallow_xy_decomp PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    PROCESSORS 4
    RUN_SERIAL TRUE
    TIMEOUT 1200
    LABELS "decomp;gloo"
  )

  add_test(
    NAME test_shallow_splash_ucx_cuda_decomp
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_shallow_splash_decomp.py
            --build-dir ${CMAKE_BINARY_DIR}
            --build-type release
            --backend ucx
            --device cuda
  )

  set_tests_properties(test_shallow_splash_ucx_cuda_decomp PROPERTIES
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/tests
    SKIP_RETURN_CODE 125
    PROCESSORS 2
    RUN_SERIAL TRUE
    TIMEOUT 2400
    LABELS "gpu;ucx;long"
  )
endif()

# A build without CUDA skips every CUDA test, even when a GPU is visible.
# Registration is the gate; torch.cuda.is_available() is not.
if(NOT CUDA)
  get_property(_snapy_tests DIRECTORY PROPERTY TESTS)
  foreach(_t IN LISTS _snapy_tests)
    set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                 "SNAPY_BUILD_CUDA=set:0")
    set(_disable FALSE)
    if(_t MATCHES "cuda")
      set(_disable TRUE)
    endif()
    get_property(_labels TEST ${_t} PROPERTY LABELS)
    foreach(_l IN LISTS _labels)
      if(_l STREQUAL "cuda" OR _l STREQUAL "gpu")
        set(_disable TRUE)
      endif()
    endforeach()
    if(_disable)
      set_tests_properties(${_t} PROPERTIES DISABLED TRUE)
    endif()
  endforeach()
endif()

add_executable(g3_decks.${buildl} EXCLUDE_FROM_ALL g3_decks.cpp)
set_target_properties(g3_decks.${buildl}
                      PROPERTIES COMPILE_FLAGS ${CMAKE_CXX_FLAGS_${buildu}})
target_include_directories(
  g3_decks.${buildl}
  PRIVATE ${CMAKE_BINARY_DIR}
          ${KINTERA_INCLUDE_DIR}
          ${SNAP_INCLUDE_DIR}
          ${HARP_INCLUDE_DIR}
          ${NETCDF_INCLUDES}
          ${TORCH_INCLUDE_DIR}
          ${TORCH_API_INCLUDE_DIR})
target_link_libraries(g3_decks.${buildl}
  PRIVATE snapy::snap
          $<IF:$<BOOL:${CUDAToolkit_FOUND}>,snapy::snap_cu,>)
if (UNIX AND NOT APPLE)
  target_link_options(g3_decks.${buildl} PRIVATE -Wl,--no-as-needed)
endif()

# Reproducible gate for the FP32 foundations. This does not replace the coupled
# Jupiter/production-GPU acceptance runs in V3_ROADMAP.md.
foreach(_t IN ITEMS
    test_eos test_coordinate test_balance_column
    test_balance_column_x1_centroid
    test_hydro_ref_x1 test_hydro_ref_x1_rf_wall test_gravity_work_cache_to
    test_implicit_face_work_jacobian test_riemann test_stretched_x1_ref
    test_stretched_x1_ref_x1_centroid
    test_wb_ref_wall test_wb_wall_corner test_x1_seam_split
    test_x1_seam_split_x1_centroid test_x1_seam_split_radial_exact
    test_x1_seam_split_vic_refuses_split
    test_x1_seam_split_x1_mass_covariance)
  set_property(TEST ${_t}.${buildl} APPEND PROPERTY LABELS "fp32-foundations")
endforeach()
foreach(_t IN ITEMS
    test_anomaly_storage test_gravity_work_radial_exact
    test_implicit_face_work_operator
    test_implicit_gravity_tall_column test_implicit_gravity_tall_column_cubed)
  set_property(TEST ${_t}_python APPEND PROPERTY LABELS "fp32-foundations")
endforeach()
