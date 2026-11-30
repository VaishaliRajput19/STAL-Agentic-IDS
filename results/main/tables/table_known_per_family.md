Fraction of flows flagged (score > tau_a); the Benign row is the FPR.

model                    hybrid  hybrid_knn  hybrid_max  isolation_forest    knn  xgboost
dataset    family                                                                        
cicids2017 Benign         0.010       0.010       0.011             0.010  0.010    0.010
           Bot            0.910       0.962       0.962             0.002  0.029    0.976
           BruteForce     0.997       0.998       0.998             0.000  0.437    1.000
           DDoS           0.999       1.000       1.000             0.001  0.836    1.000
           DoS            0.999       1.000       1.000             0.023  0.769    1.000
           Heartbleed     1.000       1.000       1.000             0.800  1.000    1.000
           Infiltration   0.839       0.861       0.811             0.586  0.861    0.811
           PortScan       0.995       0.999       0.997             0.047  0.380    0.999
           WebAttack      0.961       0.986       0.986             0.000  0.041    0.992
ciciot2023 Benign         0.010       0.009       0.010             0.009  0.010    0.013
           BruteForce     0.281       0.301       0.188             0.015  0.192    0.408
           DDoS           0.999       1.000       1.000             0.989  0.995    1.000
           DoS            0.999       1.000       1.000             0.983  0.975    1.000
           Mirai          0.997       1.000       1.000             0.985  0.992    1.000
           Recon          0.560       0.695       0.690             0.284  0.348    0.770
           Spoofing       0.532       0.695       0.699             0.161  0.125    0.767
           Web            0.461       0.590       0.597             0.087  0.102    0.738