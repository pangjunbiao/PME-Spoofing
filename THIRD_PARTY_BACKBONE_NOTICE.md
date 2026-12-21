CfC uses the published default cell from the `ncps` project (Apache-2.0):
https://github.com/mlech26l/ncps

R. Hasani et al., “Closed-form continuous-time neural networks,” Nature Machine Intelligence 4, 992–1003 (2022), doi:10.1038/s42256-022-00556-7.

The runtime NumPy equations are independently written for this project's fixed readouts and tested against `ncps.torch.CfCCell` 1.0.1. The original ncps package is a dependency and is not vendored in this overlay. CfC is not a newly proposed architecture of the GNSS paper. Its long/short masking and time conventions are recorded separately.
