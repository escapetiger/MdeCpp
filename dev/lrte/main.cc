// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: lrte/main.cc
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#include "config.h"
// #include "problem.h"

int main(int argc, char const* argv[]) {
  mde::mout << "[M] Environment Setup: started.\n";
  Config config;
  mde::MdeMkdir(kTmpPath);
  mde::MdeMkdir(kOutPath);
  mde::OptionParser parser("LRTE Configuration");
  parser.Add<mde::Variable<int>>("pr", "problem", "Problem ID", 1, &config.id);
  parser.Add<mde::Variable<int>>("ox", "order_x", "Spatial accuracy", 1,
                                 &config.order_x);
  parser.Add<mde::Variable<int>>("ot", "order_t", "Spatial accuracy", 1,
                                 &config.order_t);
  parser.Add<mde::Variable<mde::real_t>>("tf", "t_final", "Final time", 0.,
                                       &config.t_final);
  parser.Add<mde::Variable<mde::real_t>>("cfl", "cfl", "CFL number", .5,
                                       &config.cfl);
  parser.Add<mde::Variable<int>>(
      "nx0", "Nx", "Spatial resolution in dimension 0", 1, &config.nx[0]);
  parser.Add<mde::Variable<int>>(
      "nx1", "Ny", "Spatial resolution in dimension 1", 1, &config.nx[1]);
  parser.Add<mde::Variable<int>>(
      "nx2", "Nz", "Spatial resolution in dimension 2", 1, &config.nx[2]);
  parser.Add<mde::Variable<int>>(
      "nv0", "Nv1", "Velocity resolution in dimension 0", 1, &config.nv[0]);
  parser.Add<mde::Variable<int>>(
      "nv1", "Nv2", "Velocity resolution in dimension 1", 1, &config.nv[1]);
  parser.Add<mde::Variable<int>>("nth", "n_threads", "Number of threads", 1,
                                 &config.nth);
  try {
    parser.Parse(argc, argv);
    parser.PrintUsage(mde::mout);
  } catch (const std::exception& e) {
    mde::merr << "[E] Fail to parse arguments." << std::endl;
    parser.PrintHelp(mde::merr);
  }
  mde::mout << "[M] Environment Setup: finished.\n";

  // Lrte* problem = nullptr;
  // if (config.id == 1) {
  //   problem = new Lrte1x0vAccuracyTest;
  //   problem->SpatialDomain().Print();
  //   problem->VelocityDomain().Print();
  // } else {
  //   MDE_ASSERT(0, "Invalid problem ID.")
  // }

  // // set internal global variables
  // N_VERT = CalcNumVert2D(NX, NY);
  // N_EDGE = CalcNumEdge2D(NX, NY);
  // N_ELEM = CalcNumElem2D(NX, NY);
  // N_P = CalcP(ORDER_X);
  // N_LDOF = CalcNumLDoF2D(N_P);
  // N_GDOF = CalcNumGDoF2D(N_ELEM, N_P);
  // N_GL_1D = CalcNumGL1D(N_P);
  // N_GL_2D = CalcNumGL2D(N_P);
  // VEPS2 = CalcVEPS2(VEPS);

  // switch (PROBLEM)
  // {
  // case NTE_ACCURACY_TEST_HU:
  //     PROB_DIR = "accuracy_test_hu/";
  //     break;
  // case NTE_ACCURACY_TEST_CAI:
  //     PROB_DIR = "accuracy_test_cai/";
  //     break;
  // }

  // MakeDir((DATA_DIR + PROB_DIR).c_str());

  // mde::mout << "===== Option Setup: finished ====" << '\n';
  // mde::mout << '\n';

  // mde::mout << "===== Simulate: started ====" << '\n';
  // SolverBase *solver = nullptr;
  // switch (ORDER_T)
  // {
  // case 1:
  //     solver = new SL1_LDG(argc, argv);
  //     break;
  // case 2:
  //     solver = new SL2_LDG(argc, argv);
  //     break;
  // }
  // if (solver == nullptr)
  // {
  //     MCM_ABORT("Fail to initilialize solver!");
  // }
  // solver->Simulate();
  // mde::mout << "===== Simulate: finished ====" << '\n';
  // mde::mout << '\n';

  // mde::mout << "===== Postprocess: started ====" << '\n';
  // PostProcess post(*solver);
  // // runtime
  // if (true)
  // {
  //     String rt_file = DATA_DIR + PROB_DIR + "runtime" + DATA_EXT;
  //     post.PrintRunTime(rt_file);
  // }
  // // solution info
  // if (DBG_MODE)
  // {
  //     String rho_slice_1D_file = DATA_DIR + PROB_DIR + "sol_u_slice_1D" +
  //     DATA_EXT; String rho_3D_file = DATA_DIR + PROB_DIR + "sol_u_3D" +
  //     DATA_EXT; post.PrintSolutionSlice1D_Rho(rho_slice_1D_file);
  //     post.PrintSolution2D_Rho(rho_3D_file);
  // }
  // // debug info
  // if (DBG_MODE)
  // {
  //     String dgref_file = DEBUG_DIR + "dgref" + DATA_EXT;
  //     String vert_e_file = DEBUG_DIR + "vert_e" + DATA_EXT;
  //     String edge_e_file = DEBUG_DIR + "edge_e" + DATA_EXT;
  //     String elem_e_file = DEBUG_DIR + "elem_e" + DATA_EXT;
  //     String vspace_file = DEBUG_DIR + "vspace" + DATA_EXT;
  //     String vert_u_file;
  //     String elem_u_file;
  //     String sub_elem_file;
  //     String sub_flux_file;
  //     String parent_file;
  //     String slmat_file;

  //     post.PrintVertE(vert_e_file);
  //     post.PrintEdgeE(edge_e_file);
  //     post.PrintElemE(elem_e_file);
  //     post.PrintDGREF(dgref_file);
  //     post.PrintVSpace(vspace_file);

  //     int s = 0;
  //     vert_u_file = DEBUG_DIR + "vert_u_" + std::to_string(s) + DATA_EXT;
  //     elem_u_file = DEBUG_DIR + "elem_u_" + std::to_string(s) + DATA_EXT;
  //     sub_elem_file = DEBUG_DIR + "sub_elem_" + std::to_string(s) + DATA_EXT;
  //     sub_flux_file = DEBUG_DIR + "sub_flux_" + std::to_string(s) + DATA_EXT;
  //     parent_file = DEBUG_DIR + "parent_" + std::to_string(s) + DATA_EXT;
  //     slmat_file = DEBUG_DIR + "slmat_" + std::to_string(s) + DATA_EXT;
  //     post.PrintParent(s, parent_file);
  //     post.PrintVertU(s, vert_u_file);
  //     post.PrintElemU(s, elem_u_file);
  //     post.PrintSubElem(s, sub_elem_file);
  //     post.PrintSubFlux(s, sub_flux_file);
  //     post.PrintSLDGMat(s, slmat_file);
  // }
  // // residual
  // if (RSD_MODE)
  // {
  //     String res_file = DATA_DIR + PROB_DIR + "residual" + DATA_EXT;
  //     post.PrintResidual_Rho(res_file);
  // }
  // mde::mout << "===== Postprocess: finished ====" << '\n';
  // mde::mout << '\n';
  // delete solver;
  return 0;
}
