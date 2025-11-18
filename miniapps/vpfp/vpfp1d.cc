// Emacs will be in -*- Mode: c++ -*-
//--------------------------------------------------------//
//                                                        //
//         AUTHOR : Francis FILBET                        //
//         E-MAIL : filbet@math.univ-toulouse.fr          //
//         ORGANISM : IMT, University of Toulouse         //
//         CREATION           :  04/07/25                 //
//         MODIFICATION       :  04/07/25                 //
//         MODIFIED BY Myself :  21/08/25                 //
//         E-MAIL : francis.filbet@math.univ-toulouse.fr  //
//                                                        //
//--------------------------------------------------------//

#include "dghs.h"

int main(int argc, char const* argv[]) {
  mout << "========= Configuration: started ========\n";

  // Define and parse command line options
  std::string config_file;
  int testcase;
  int n_steps;
  double n_units, tfreq;
  OptionParser parser;
  parser.AddOption<Variable<std::string>>("F", "config_file", "Configuration file path",
                     "config.ini", &config_file);
  parser.AddOption<Variable<int>>("tc", "testcase", "Test case number", 0, &testcase);
  parser.AddOption<Variable<int>>("nt", "n_steps", "Number of steps per unit", 1, &n_steps);
  parser.AddOption<Variable<double>>("nb", "n_units", "Number of time units", 1.0, &n_units);
  parser.AddOption<Variable<double>>("tfreq", "tfreq", "Frequency of diagnostic", 0.25, &tfreq);
  try {
    parser.Parse(argc, argv);
  } catch (const std::exception& e) {
    parser.PrintHelp();
  }

  DGHS scheme(config_file, parser);

  parser.PrintUsage();
  mout << "========= Configuration: finished ========\n\n";

  mout << "========= Simulation: started ========\n";
  double tn = 0., td = 0.;
  int nt = 0, nd = 0;
  double dt = 1. / (n_steps);
  int N = static_cast<int>(n_steps * n_units);
  double T = N * dt;
  double tq = static_cast<int>(tfreq / dt) * dt;
  Timer timer;
  double rt_trans;

  mout << "[M] Initialization. \n";
  scheme.Initialize(testcase);
  scheme.Diagnostic(tn, nd);

  for (tn = td = 0., nd = 0; FuzzyLt(tn, T); nt++, tn += dt, td += dt) {
    timer.Start();
    scheme.Transport(tn, dt);
    timer.Stop();

    if (FuzzyEqual(td, tq)) {
      rt_trans = timer.TotalTime(TimeUnit::kMilliSecond);
      mout << "[" << nt << "]"
           << " tn = " << tn << ";"
           << " transport = " << rt_trans << " ms" << ";" << '\n';
      scheme.Diagnostic(tn, nd);
      nd++;
      td = 0.;
    }
  }
  mout << "========= Simulation: finished ========\n";

  return 0;
}
