#region License notice

/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

#endregion

#region Using directives

using System;
using ManagedCuda;
using ManagedCuda.BasicTypes;
using Ceres.Base.CUDA;
using Ceres.Base.DataTypes;

#endregion

// NOTE: This file is a highly derivative of the LC0 CUDA backend source code in the Leela Chess Zero project
//       constituting largely a transliteration of C++ code into C#, with certain enhancements.

namespace Ceres.Chess.NNBackends.CUDA
{
  public class LayerConv1CUDA : BaseLayerCUDA
  {
    /// <summary>
    /// Number of channels.
    /// </summary>
    public readonly int C;

    /// <summary>
    /// If bias weights included.
    /// </summary>
    bool UseBias;

    // Constants
    CudaDeviceVariable<FP16> halfOne;
    CudaDeviceVariable<FP16> halfZero;

    CudaDeviceVariable<FP16> biasesCUDA;
    CudaDeviceVariable<FP16> weightsCUDA;


    public LayerConv1CUDA(NNBackendExecContext parent, string name, int layerIndex, 
                          BaseLayerCUDA ip, int c, int h, int w, 
                          int Cin, bool bias, ActivationFunction activation)
      : base(parent, name, layerIndex, c, h, w, ip, activation)
    {
      C = Cin;
      UseBias = bias;

      halfOne = new CudaDeviceVariable<FP16>(1);
      halfOne.CopyToDevice(new FP16[] { 1 });
      halfZero = new CudaDeviceVariable<FP16>(1);
      halfZero.CopyToDevice(new FP16[] { 0 });

    }

    CudaKernel kernel;
    public override void LoadKernels()
    {
      const string knAddBias = "_ZN6lczero13cudnn_backend19addBias_NCHW_kernelI6__halfEEvPT_S4_S4_iiiiNS0_18ActivationFunctionE";
      kernel = Parent.Device.GetKernel(Parent.PTXAssembly, COMMON_KERNELS_PTX_NAME, knAddBias);
    }


    public void LoadWeights(float[] pfilter, float[] pBias)
    {
      if (Parent.ReferenceLayers != null)
      {
        LayerConv1CUDA refLayer = Parent.ReferenceLayers.Layers[LayerIndex] as LayerConv1CUDA;
        biasesCUDA = refLayer.biasesCUDA;
        weightsCUDA = refLayer.weightsCUDA;
      }
      else
      {
        biasesCUDA = LoadedWeights(pBias, base.C);
        weightsCUDA = LoadedWeights(pfilter, base.C * C);
      }
    }


    protected override void DoEval(CudaStream stream, int N, CudaDeviceVariable<FP16> output, 
                                   CudaDeviceVariable<FP16> input, CudaDeviceVariable<FP16> input2,
                                   CudaDeviceVariable<FP16> scratch, long scratch_size,
                                   CudaDeviceVariable<FP16> scratchSecondHalf)
    {
      cublasRowMajorMatrixMul(weightsCUDA, input, output, base.C, GetH * W, C, N, true);

#if NOT
if (use_bias_)
    addBias_NCHW(output, output, biases_, N, C, H, W, act_, stream);
  else if (act_ != NONE)
    addVectors(output, output, (DataType*)nullptr, N * C * H * W, N * C * H * W, 0, act_, stream);
#endif
      if (UseBias)
      {
        const int kBlockDimension = 256;
        int size = N * base.C * GetH * W;
        kernel.BlockDimensions = kBlockDimension;
        kernel.GridDimensions = CUDAUtils.DivUp(size, kBlockDimension);

        LaunchKernel(stream, kernel, output.DevicePointer, 
                     output.DevicePointer, biasesCUDA.DevicePointer,
                     N, base.C, GetH, W, (int)Activation, stream.Stream.Pointer);
      }
      else if (Activation != ActivationFunction.NONE)
      {
        // Not currently used. If it were, look in LayerFCCUDA for example of calling the addVectors kernel.
        throw new Exception("Unimplemented.");
        //addVectors(output, output, (DataType*)nullptr, N * C * H * W, N * C * H * W, 0, act_, stream);
      }

    }

    public override void Dispose()
    {
      halfOne?.Dispose();
      halfZero?.Dispose();
      if (OwnsWeights)
      {
        biasesCUDA?.Dispose();
        weightsCUDA?.Dispose();
      }
    }

  }

}
