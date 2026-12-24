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
using System.Collections.Generic;
using System.Numerics.Tensors;
using System.Threading;
using System.Threading.Tasks;

using ManagedCuda;

#endregion

namespace Ceres.Chess.NNBackends.CUDA;

/// <summary>
/// Weights in device memory of the 3x3 convolutions of an LC0 network in the Winograd domain, for evaluation with
/// separate matrix multiplications by cuBLAS and conversions by the kernels in split_conv_kernels.cu.
/// These need 4 times the memory of the weights used by the fused kernels.
///
/// Read only after construction and therefore shared (reference counted) between
/// backends evaluating the same network on the same device.
/// </summary>
internal sealed class SplitConvWeights
{
  /// <summary>
  /// Number of values per tile in the Winograd domain (and thus of matrix multiplications).
  /// </summary>
  internal const int NUM_FREQUENCIES = 36;

  const int NUM_TAPS = 9;
  const int NUM_FREQUENCIES_1D = 6;

  /// <summary>
  /// Points of the transform (see P and Q in conv_helpers.h).
  /// </summary>
  const float P = 0.625f;
  const float Q = 1.5f;

  /// <summary>
  /// Transform of filters in one dimension, for the frequencies 0, +P, -P, +Q, -Q, infinity.
  /// </summary>
  static readonly float[][] FilterTransform = [[1, 0, 0], [1, P, P * P], [1, -P, P * P], [1, Q, Q * Q], [1, -Q, Q * Q], [0, 0, 1]];


  /// <summary>
  /// Number of sums over the board from which the channel means needed for squeeze and excitation are
  /// calculated (NUM_BOARD_SUMS in split_conv_kernels.cu).
  /// </summary>
  internal const int NUM_BOARD_SUMS = 9;

  /// <summary>
  /// Device addresses of the weights for one residual block.
  /// </summary>
  /// <param name="Conv1">first convolution</param>
  /// <param name="Conv2">second convolution</param>
  /// <param name="SqueezeWeights">hidden units of squeeze and excitation as function of the board sums of the inputs of the second convolution</param>
  /// <param name="SqueezeBias"></param>
  internal readonly record struct Block(ulong Conv1, ulong Conv2, ulong SqueezeWeights, ulong SqueezeBias);

  public readonly Block[] Blocks;

  /// <summary>
  /// Device address of the weights for the first convolution of the network.
  /// </summary>
  public readonly ulong InputConv;

  /// <summary>
  /// Device addresses of the weights for a convolutional policy head (otherwise null).
  /// </summary>
  public readonly ulong[] PolicyConvs;

  readonly List<IDisposable> allocations = new();
  int refCount = 1;


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="weights"></param>
  /// <param name="numInputPlanes"></param>
  /// <param name="policyIsConvolutional"></param>
  public SplitConvWeights(LC0LegacyWeights weights, int numInputPlanes, bool policyIsConvolutional)
  {
    int numFilters = weights.input.biases.Length;
    try
    {
      InputConv = Load(weights.input, numInputPlanes);

      Blocks = new Block[weights.residual.Length];
      for (int i = 0; i < Blocks.Length; i++)
      {
        LC0LegacyWeights.Residual residual = weights.residual[i];
        (ulong squeezeWeights, ulong squeezeBias) = residual.has_se ? LoadSqueeze(residual, numFilters) : default;
        Blocks[i] = new Block(Load(residual.conv1, numFilters), Load(residual.conv2, numFilters), squeezeWeights, squeezeBias);
      }

      if (policyIsConvolutional)
      {
        PolicyConvs = [Load(weights.policy1, numFilters), Load(weights.policy, numFilters)];
      }
    }
    catch
    {
      Release();
      throw;
    }
  }


  ulong ToDevice<T>(T[] data) where T : unmanaged
  {
    CudaDeviceVariable<T> variable = new(data.Length);
    allocations.Add(variable);
    variable.CopyToDevice(data);
    return FusedConvKernels.Ptr(variable.DevicePointer);
  }


  ulong Load(LC0LegacyWeights.ConvBlock block, int numIn)
    => ToDevice(Transform(block.weights, numIn, block.biases.Length, FusedConvWeights.NumOutPadded(block.biases.Length)));


  /// <summary>
  /// Combines the second convolution of a block with the first layer of squeeze and excitation.
  ///
  /// The mean over the board of an output channel is a sum over input channels and taps of weight * (sum of the inputs over those
  /// squares which are seen by the tap). The latter is the sum over the whole board, except for a row and/or column
  /// at the border: the taps of the first row of the filter never see the last row of the board, and so on.
  /// Therefore the hidden units (before activation) are a linear function of only 9 sums per input channel.
  /// </summary>
  (ulong weights, ulong bias) LoadSqueeze(LC0LegacyWeights.Residual residual, int numFilters)
  {
    const int GROUP = FusedConvWeights.GROUP;
    float[] conv = residual.conv2.weights;
    float[] w1 = residual.se.w1;
    int numHidden = residual.se.b1.Length;
    int hiddenGroups = FusedConvWeights.RoundedUpToGroups(numHidden);
    int channelGroups = numFilters / GROUP;
    int numWeightsPerOut = numFilters * NUM_TAPS;

    // [board sum][hidden unit][input channel]
    float[][] combined = new float[NUM_BOARD_SUMS][];
    for (int i = 0; i < NUM_BOARD_SUMS; i++)
    {
      combined[i] = new float[numHidden * numFilters];
    }

    float[] bias = new float[hiddenGroups * GROUP];
    Parallel.For(0, numHidden, hidden =>
    {
      float[] taps = new float[numWeightsPerOut];
      float hiddenBias = residual.se.b1[hidden];
      for (int channel = 0; channel < numFilters; channel++)
      {
        float factor = w1[hidden * numFilters + channel];
        TensorPrimitives.MultiplyAdd(conv.AsSpan(channel * numWeightsPerOut, numWeightsPerOut), factor, taps, taps);
        hiddenBias += factor * residual.conv2.biases[channel];
      }
      bias[hidden] = hiddenBias;

      for (int channel = 0; channel < numFilters; channel++)
      {
        ReadOnlySpan<float> tap = taps.AsSpan(channel * NUM_TAPS, NUM_TAPS);
        int index = hidden * numFilters + channel;
        combined[0][index] = TensorPrimitives.Sum(tap);
        combined[1][index] = -(tap[6] + tap[7] + tap[8]); // first row
        combined[2][index] = -(tap[0] + tap[1] + tap[2]); // last row
        combined[3][index] = -(tap[2] + tap[5] + tap[8]); // first column
        combined[4][index] = -(tap[0] + tap[3] + tap[6]); // last column
        combined[5][index] = tap[8];                      // corners
        combined[6][index] = tap[6];
        combined[7][index] = tap[2];
        combined[8][index] = tap[0];
      }
    });

    // [channel group][board sum][hidden group][fragment]
    int[] columns = FusedConvWeights.ChannelColumns(1);
    uint[] packed = new uint[channelGroups * NUM_BOARD_SUMS * hiddenGroups * FusedConvWeights.WORDS_PER_FRAGMENT];
    for (int sum = 0; sum < NUM_BOARD_SUMS; sum++)
    {
      Half[] source = FusedConvWeights.ToHalf(combined[sum]);
      for (int channelGroup = 0; channelGroup < channelGroups; channelGroup++)
      {
        for (int hiddenGroup = 0; hiddenGroup < hiddenGroups; hiddenGroup++)
        {
          int destIndex = ((channelGroup * NUM_BOARD_SUMS + sum) * hiddenGroups + hiddenGroup) * FusedConvWeights.WORDS_PER_FRAGMENT;
          FusedConvWeights.PackFragment(source, (long)hiddenGroup * GROUP * numFilters + channelGroup * GROUP, numFilters, columns,
                                        numHidden - hiddenGroup * GROUP, packed.AsSpan(destIndex, FusedConvWeights.WORDS_PER_FRAGMENT));
        }
      }
    }

    return (ToDevice(packed), ToDevice(bias));
  }


  /// <summary>
  /// Returns weights as [frequency][input channel][output channel], with channels in the order of the kernels
  /// (within each group of 16 the pairs of channels p and p + 8) and zeros for output channels not present.
  /// </summary>
  static Half[] Transform(float[] weights, int numIn, int numOut, int numOutPadded)
  {
    // Combined transform of both dimensions: [frequency][tap]
    float[][] transform = new float[NUM_FREQUENCIES][];
    for (int f = 0; f < NUM_FREQUENCIES; f++)
    {
      transform[f] = new float[NUM_TAPS];
      for (int tap = 0; tap < NUM_TAPS; tap++)
      {
        transform[f][tap] = FilterTransform[f / NUM_FREQUENCIES_1D][tap / 3] * FilterTransform[f % NUM_FREQUENCIES_1D][tap % 3] * FusedConvWeights.CONV_WEIGHTS_SCALE;
      }
    }

    Half[] ret = new Half[NUM_FREQUENCIES * numIn * numOutPadded];
    Parallel.For(0, numIn, indexIn =>
    {
      // Collect weights of this input channel for all output channels: [tap][output channel]
      Span<float> taps = stackalloc float[NUM_TAPS * numOutPadded];
      Span<float> sum = stackalloc float[numOutPadded];
      taps.Clear();
      int channelIn = FusedConvWeights.ChannelAtIndex(indexIn);
      for (int indexOut = 0; indexOut < numOutPadded; indexOut++)
      {
        int channelOut = FusedConvWeights.ChannelAtIndex(indexOut);
        if (channelOut < numOut)
        {
          ReadOnlySpan<float> source = weights.AsSpan((channelOut * numIn + channelIn) * NUM_TAPS, NUM_TAPS);
          for (int tap = 0; tap < NUM_TAPS; tap++)
          {
            taps[tap * numOutPadded + indexOut] = source[tap];
          }
        }
      }

      for (int f = 0; f < NUM_FREQUENCIES; f++)
      {
        sum.Clear();
        for (int tap = 0; tap < NUM_TAPS; tap++)
        {
          if (transform[f][tap] != 0)
          {
            TensorPrimitives.MultiplyAdd(taps.Slice(tap * numOutPadded, numOutPadded), transform[f][tap], sum, sum);
          }
        }
        TensorPrimitives.ConvertToHalf(sum, ret.AsSpan((f * numIn + indexIn) * numOutPadded, numOutPadded));
      }
    });
    return ret;
  }


  #region Reference counting

  /// <summary>
  /// Adds a reference (each of which must be released).
  /// </summary>
  public SplitConvWeights AddReference()
  {
    Interlocked.Increment(ref refCount);
    return this;
  }


  /// <summary>
  /// Removes a reference, and releases device memory if this was the last one.
  /// </summary>
  public void Release()
  {
    if (Interlocked.Decrement(ref refCount) == 0)
    {
      foreach (IDisposable allocation in allocations)
      {
        allocation.Dispose();
      }
      allocations.Clear();
    }
  }

  #endregion
}
