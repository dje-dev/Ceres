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
using System.Reflection;

using ManagedCuda;
using ManagedCuda.BasicTypes;

using Ceres.Base.CUDA;

#endregion

namespace Ceres.Chess.NNBackends.CUDA;

/// <summary>
/// The kernels in fused_conv_kernels.ptx and split_conv_kernels.ptx (documented in the corresponding .cu files),
/// and their launching without managed memory allocations.
///
/// Not thread safe (each backend instance has its own object).
/// </summary>
internal sealed class FusedConvKernels
{
  const string PTX_FILE_NAME = "fused_conv_kernels.ptx";
  const string PTX_FILE_NAME_SPLIT = "split_conv_kernels.ptx";

  /// <summary>
  /// Minimum compute capability (for the tensor core instructions with FP16 inputs).
  /// </summary>
  public const int MIN_COMPUTE_CAPABILITY_MAJOR = 8;

  /// <summary>
  /// Fused Winograd convolution. The blocks compute 64 output channels for 8 or 4 positions, or 32 output channels for 4 positions,
  /// the latter also in a variant with more threads per block for few positions. All produce identical results.
  /// </summary>
  public readonly CudaKernel Conv8;
  public readonly CudaKernel Conv4;
  public readonly CudaKernel Conv2;
  public readonly CudaKernel ConvSmall;

  public readonly CudaKernel SqueezeExcite;

  public readonly CudaKernel ExpandPlanes;
  public readonly CudaKernel Conv1x1;
  public readonly CudaKernel HeadDense;
  public readonly CudaKernel AttentionLogits;
  public readonly CudaKernel GatherOutputs;
  public readonly CudaKernel ToNCHW;

  /// <summary>
  /// Conversions between the Winograd domain (inputs and results of matrix multiplications by cuBLAS) and the spatial domain, combined
  /// with everything else between two convolutions, and a variant of Conv1x1 for the same devices. Only available after LoadSplit.
  /// </summary>
  public CudaKernel SplitInput { get; private set; }
  public CudaKernel SplitInner { get; private set; }
  public CudaKernel SplitOuter { get; private set; }
  public CudaKernel SplitOutput { get; private set; }
  public CudaKernel SplitSqueeze { get; private set; }
  public CudaKernel SplitConv1x1 { get; private set; }

  /// <summary>
  /// Shared memory needed by Conv8 (more than possible as static allocation within the kernel).
  /// </summary>
  public const int CONV8_SHARED_BYTES = 73_728;

  /// <summary>
  /// Layout of inputs and results of separate matrix multiplications (Winograd domain): the matrices for the 36 frequencies are interleaved,
  /// with these distances (in FP16 values) between consecutive frequencies and between tiles (WINO_*_BYTES in split_conv_kernels.cu).
  /// </summary>
  public const int SPLIT_FREQUENCY_STRIDE = 512;
  public const int SPLIT_TILE_STRIDE = SplitConvWeights.NUM_FREQUENCIES * SPLIT_FREQUENCY_STRIDE;

  /// <summary>
  /// Shared memory needed by SplitConv1x1.
  /// </summary>
  public const int SPLIT_CONV1X1_SHARED_BYTES = 73_728;

  const int MAX_ARGS = 16;
  readonly IntPtr[] argPointers = new IntPtr[MAX_ARGS];


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="device"></param>
  /// <param name="assembly"></param>
  public FusedConvKernels(CUDADevice device, Assembly assembly)
  {
    Conv8 = device.GetKernel(assembly, PTX_FILE_NAME, "FusedConv8");
    Conv8.MaxDynamicSharedSizeBytes = CONV8_SHARED_BYTES;
    Conv4 = device.GetKernel(assembly, PTX_FILE_NAME, "FusedConv4");
    Conv2 = device.GetKernel(assembly, PTX_FILE_NAME, "FusedConv2");
    ConvSmall = device.GetKernel(assembly, PTX_FILE_NAME, "FusedConvSmall");
    SqueezeExcite = device.GetKernel(assembly, PTX_FILE_NAME, "SqueezeExcite");
    ExpandPlanes = device.GetKernel(assembly, PTX_FILE_NAME, "ExpandPlanesGrouped");
    Conv1x1 = device.GetKernel(assembly, PTX_FILE_NAME, "Conv1x1");
    HeadDense = device.GetKernel(assembly, PTX_FILE_NAME, "HeadDense");
    AttentionLogits = device.GetKernel(assembly, PTX_FILE_NAME, "AttentionLogits");
    GatherOutputs = device.GetKernel(assembly, PTX_FILE_NAME, "GatherOutputs");
    ToNCHW = device.GetKernel(assembly, PTX_FILE_NAME, "GroupedToNCHW");
  }


  /// <summary>
  /// Loads the kernels needed for separate matrix multiplications and conversions.
  /// </summary>
  public void LoadSplit(CUDADevice device, Assembly assembly)
  {
    SplitInput = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitInput");
    SplitInner = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitInner");
    SplitOuter = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitOuter");
    SplitOutput = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitOutput");
    SplitSqueeze = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitSqueeze");
    SplitConv1x1 = device.GetKernel(assembly, PTX_FILE_NAME_SPLIT, "SplitConv1x1");
    SplitConv1x1.MaxDynamicSharedSizeBytes = SPLIT_CONV1X1_SHARED_BYTES;
  }


  /// <summary>
  /// Launches a kernel (or records it, if the stream is capturing a graph).
  /// </summary>
  /// <param name="stream"></param>
  /// <param name="kernel"></param>
  /// <param name="gridX"></param>
  /// <param name="gridY"></param>
  /// <param name="blockSize"></param>
  /// <param name="args">pointers (as is) or 32 bit values (in the low order bits)</param>
  public void Launch(CudaStream stream, CudaKernel kernel, int gridX, int gridY, int blockSize, params ReadOnlySpan<ulong> args)
    => LaunchWithSharedMemory(stream, kernel, gridX, gridY, blockSize, 0, args);


  /// <summary>
  /// Launches a kernel which uses dynamic shared memory.
  /// </summary>
  /// <param name="stream"></param>
  /// <param name="kernel"></param>
  /// <param name="gridX"></param>
  /// <param name="gridY"></param>
  /// <param name="blockSize"></param>
  /// <param name="sharedMemoryBytes">size per block</param>
  /// <param name="args">see Launch</param>
  public unsafe void LaunchWithSharedMemory(CudaStream stream, CudaKernel kernel, int gridX, int gridY, int blockSize, int sharedMemoryBytes, params ReadOnlySpan<ulong> args)
  {
    ArgumentOutOfRangeException.ThrowIfGreaterThan(args.Length, MAX_ARGS);

    fixed (ulong* argsPtr = args)
    {
      for (int i = 0; i < args.Length; i++)
      {
        argPointers[i] = (IntPtr)(argsPtr + i);
      }

      CUDAUtils.Check(DriverAPINativeMethods.Launch.cuLaunchKernel(kernel.CUFunction, (uint)gridX, (uint)gridY, 1, (uint)blockSize, 1, 1,
                                                                   (uint)sharedMemoryBytes, stream.Stream, argPointers, null));
    }
  }


  /// <summary>
  /// Returns a device pointer in the form expected by Launch.
  /// </summary>
  public static ulong Ptr(CUdeviceptr pointer) => (ulong)pointer.Pointer;
}
