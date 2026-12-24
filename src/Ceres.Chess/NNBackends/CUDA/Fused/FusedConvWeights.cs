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

using Ceres.Base.CUDA;

#endregion

namespace Ceres.Chess.NNBackends.CUDA;

/// <summary>
/// Weights in device memory of the convolutional part of an LC0 network,
/// arranged as expected by the kernels in fused_conv_kernels.cu.
///
/// Read only after construction and therefore shared (reference counted) between
/// backends evaluating the same network on the same device.
/// </summary>
internal sealed class FusedConvWeights
{
  /// <summary>
  /// Number of channels processed together by the kernels.
  /// </summary>
  internal const int GROUP = 16;

  const int NUM_TAPS = 9;

  /// <summary>
  /// Weights of convolutions are multiplied by this factor, which the output transform of the kernels undoes
  /// (WEIGHTS_SCALE in fused_conv_kernels.cu). This prevents an overflow of the accumulators in FP16,
  /// which otherwise would be possible for unusually large activations.
  /// </summary>
  internal const float CONV_WEIGHTS_SCALE = 1.0f / 8;

  /// <summary>
  /// Number of lanes and 32 bit words per lane of a matrix fragment held by one warp (16 rows by 16 columns, FP16).
  /// </summary>
  const int LANES = 32;
  const int WORDS_PER_LANE = 4;
  internal const int WORDS_PER_FRAGMENT = LANES * WORDS_PER_LANE;

  const int BYTES_PER_LINE = 128;


  /// <summary>
  /// A convolution with 3x3 filters.
  /// </summary>
  /// <param name="NumIn">number of input channels</param>
  /// <param name="NumOut">number of output channels (rounded up to a multiple of 32)</param>
  /// <param name="Weights">device address of weights</param>
  /// <param name="Bias">device address of bias (FP32)</param>
  /// <param name="NumLines">size of weights in units of cache lines (128 bytes)</param>
  internal readonly record struct Conv(int NumIn, int NumOut, ulong Weights, ulong Bias, int NumLines);

  /// <summary>
  /// A convolution with 1x1 filters.
  /// </summary>
  internal readonly record struct PointConv(int NumIn, int NumOut, ulong Weights, ulong Bias);

  /// <summary>
  /// Squeeze and excitation unit (device addresses).
  /// </summary>
  internal readonly record struct SE(ulong W1, ulong B1, ulong W2, ulong B2);

  /// <summary>
  /// One residual block.
  /// </summary>
  internal readonly record struct Block(Conv Conv1, Conv Conv2, SE SE);


  public readonly int NumFilters;

  /// <summary>
  /// Number of hidden units of squeeze and excitation in units of 16 (zero if not used).
  /// </summary>
  public readonly int NumSEGroups;

  public readonly Conv InputConv;
  public readonly Block[] Blocks;

  /// <summary>
  /// The two convolutions of a convolutional policy head (otherwise null).
  /// </summary>
  public readonly Conv[] PolicyConvs;

  /// <summary>
  /// Attention policy head: embedding, followed by joint calculation of queries and keys (otherwise default).
  /// Not used if the policy head has encoder layers.
  /// </summary>
  public readonly PointConv PolicyEmbedding;
  public readonly PointConv PolicyQueriesKeys;
  public readonly ulong PolicyPromotion;

  /// <summary>
  /// Value and moves left heads: joint convolution, joint first fully connected layer, and joint last layer.
  /// </summary>
  public readonly PointConv HeadConv;
  public readonly ulong HeadDense;
  public readonly ulong HeadDenseBias;
  public readonly ulong HeadFinal;

  /// <summary>
  /// Limits of the kernels for the value and moves left heads.
  /// </summary>
  const int MAX_VALUE_CHANNELS = 32;
  const int MAX_MLH_CHANNELS = 8;
  const int NUM_HIDDEN = 128;
  const int MAX_VALUE_OUTPUTS = 3;

  readonly List<IDisposable> allocations = new();
  int refCount = 1;


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="weights"></param>
  /// <param name="numInputPlanes"></param>
  /// <param name="policyIsConvolutional"></param>
  public FusedConvWeights(LC0LegacyWeights weights, int numInputPlanes, bool policyIsConvolutional)
  {
    try
    {
      NumFilters = weights.input.biases.Length;
      NumSEGroups = weights.residual[0].has_se ? RoundedUpToGroups(weights.residual[0].se.b1.Length) : 0;

      InputConv = LoadConv(weights.input, numInputPlanes);

      Blocks = new Block[weights.residual.Length];
      for (int i = 0; i < Blocks.Length; i++)
      {
        LC0LegacyWeights.Residual residual = weights.residual[i];
        Blocks[i] = new Block(LoadConv(residual.conv1, NumFilters), LoadConv(residual.conv2, NumFilters),
                              residual.has_se ? LoadSE(residual.se) : default);
      }

      if (policyIsConvolutional)
      {
        PolicyConvs = [LoadConv(weights.policy1, NumFilters), LoadConv(weights.policy, NumFilters)];
      }
      else if (HasFusedAttentionPolicy(weights))
      {
        int numEmbedding = weights.ip_pol_b.Length;
        int dim = weights.ip2_pol_b.Length;
        PolicyEmbedding = LoadPointConv(weights.ip_pol_w, weights.ip_pol_b, NumFilters);
        PolicyQueriesKeys = LoadPointConv([.. weights.ip2_pol_w, .. weights.ip3_pol_w], [.. weights.ip2_pol_b, .. weights.ip3_pol_b], numEmbedding);
        PolicyPromotion = FusedConvKernels.Ptr(ToDevice(PackMatrix(ToHalf(weights.ip4_pol_w), dim, weights.ip4_pol_w.Length / dim)).DevicePointer);
      }

      HeadConv = LoadHeadConv(weights);
      (HeadDense, HeadDenseBias) = LoadHeadDense(weights);
      HeadFinal = LoadHeadFinal(weights);
    }
    catch
    {
      Release();
      throw;
    }
  }


  /// <summary>
  /// If the dimensions of the value and moves left heads are within the limits of the kernels.
  /// </summary>
  public static bool HeadsSupported(LC0LegacyWeights weights)
    => weights.value.biases.Length <= MAX_VALUE_CHANNELS
    && weights.ip1_val_b.Length <= NUM_HIDDEN
    && weights.ip2_val_b.Length is 1 or MAX_VALUE_OUTPUTS
    && (weights.moves_left?.weights == null || (weights.moves_left.biases.Length <= MAX_MLH_CHANNELS && weights.ip1_mov_b.Length <= NUM_HIDDEN));


  /// <summary>
  /// If the network has an attention policy head which can be evaluated by the fused kernels (no encoder layers).
  /// </summary>
  public static bool HasFusedAttentionPolicy(LC0LegacyWeights weights)
    => weights.ip4_pol_w != null
    && (weights.policyEncoders == null || weights.policyEncoders.Length == 0)
    && weights.ip_pol_b.Length % GROUP == 0
    && weights.ip2_pol_b.Length % (8 * GROUP) == 0
    && weights.ip3_pol_b.Length == weights.ip2_pol_b.Length;


  internal static int RoundedUpToGroups(int count) => (count + GROUP - 1) / GROUP;


  /// <summary>
  /// The kernels hold channels p and p + 8 of a group together,
  /// therefore element k of the summation over a group is channel k / 2, plus 8 if k is odd.
  /// </summary>
  static int ChannelOfElement(int k) => (k >> 1) + ((k & 1) << 3);

  /// <summary>
  /// Returns the channel at a specified position if all groups are ordered as above.
  /// </summary>
  internal static int ChannelAtIndex(int index) => index / GROUP * GROUP + ChannelOfElement(index % GROUP);

  /// <summary>
  /// Number of output channels actually computed by a convolution. The kernels compute at least two groups of output channels
  /// per thread block, therefore pad to an even number (relevant for the policy head, which has for example 80 outputs).
  /// </summary>
  internal static int NumOutPadded(int numOut) => CUDAUtils.DivUp(numOut, 2 * GROUP) * 2 * GROUP;


  #region Loading

  CudaDeviceVariable<T> ToDevice<T>(T[] data) where T : unmanaged
  {
    CudaDeviceVariable<T> variable = new(data.Length);
    allocations.Add(variable);
    variable.CopyToDevice(data);
    return variable;
  }


  internal static Half[] ToHalf(float[] data, float scale = 1)
  {
    const int BLOCK_SIZE = 1024;
    Half[] ret = new Half[data.Length];
    Span<float> scaled = stackalloc float[BLOCK_SIZE];
    for (int i = 0; i < data.Length; i += BLOCK_SIZE)
    {
      int count = Math.Min(BLOCK_SIZE, data.Length - i);
      TensorPrimitives.Multiply(data.AsSpan(i, count), scale, scaled);
      TensorPrimitives.ConvertToHalf(scaled[..count], ret.AsSpan(i, count));
    }
    return ret;
  }


  static uint Pack(Half low, Half high) => BitConverter.HalfToUInt16Bits(low) | ((uint)BitConverter.HalfToUInt16Bits(high) << 16);


  /// <summary>
  /// Copies a 16 by 16 block of a matrix into the register layout of the first operand of the
  /// tensor core instruction (mma.sync.m16n8k16). Elements not present in the matrix are left as zero.
  /// </summary>
  /// <param name="source">matrix</param>
  /// <param name="sourceOffset">index of the first element of the block</param>
  /// <param name="rowStride">distance between rows</param>
  /// <param name="columns">offset of each of the 16 columns (or negative if not present)</param>
  /// <param name="numRows">number of rows actually present</param>
  /// <param name="dest"></param>
  internal static void PackFragment(ReadOnlySpan<Half> source, long sourceOffset, int rowStride, ReadOnlySpan<int> columns, int numRows, Span<uint> dest)
  {
    for (int lane = 0; lane < LANES; lane++)
    {
      for (int word = 0; word < WORDS_PER_LANE; word++)
      {
        int row = lane / 4 + ((word & 1) << 3);
        if (row < numRows)
        {
          int k = 2 * (lane % 4) + ((word & 2) << 2);
          int rowStart = checked((int)(sourceOffset + (long)row * rowStride));
          Half low = columns[k] < 0 ? Half.Zero : source[rowStart + columns[k]];
          Half high = columns[k + 1] < 0 ? Half.Zero : source[rowStart + columns[k + 1]];
          dest[lane * WORDS_PER_LANE + word] = Pack(low, high);
        }
      }
    }
  }


  /// <summary>
  /// Offsets of the columns of a block if these are channels (with a specified distance between channels) or simply consecutive.
  /// </summary>
  internal static int[] ChannelColumns(int stride)
  {
    int[] ret = new int[GROUP];
    for (int k = 0; k < GROUP; k++)
    {
      ret[k] = ChannelOfElement(k) * stride;
    }
    return ret;
  }

  static readonly int[] ConsecutiveColumns = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];


  /// <summary>
  /// Returns matrix (with channels as columns) arranged as [output group][input group][fragment].
  /// </summary>
  static uint[] PackMatrix(Half[] source, int numIn, int numOut)
  {
    int outGroups = RoundedUpToGroups(numOut);
    int inGroups = numIn / GROUP;
    int[] columns = ChannelColumns(1);
    uint[] packed = new uint[outGroups * inGroups * WORDS_PER_FRAGMENT];
    for (int outGroup = 0; outGroup < outGroups; outGroup++)
    {
      for (int inGroup = 0; inGroup < inGroups; inGroup++)
      {
        PackFragment(source, (long)outGroup * GROUP * numIn + inGroup * GROUP, numIn, columns, numOut - outGroup * GROUP,
                     packed.AsSpan((outGroup * inGroups + inGroup) * WORDS_PER_FRAGMENT, WORDS_PER_FRAGMENT));
      }
    }
    return packed;
  }


  Conv LoadConv(LC0LegacyWeights.ConvBlock block, int numIn)
  {
    int numOutUsed = block.biases.Length;
    int outGroups = NumOutPadded(numOutUsed) / GROUP;
    int inGroups = numIn / GROUP;
    Half[] source = ToHalf(block.weights, CONV_WEIGHTS_SCALE);

    int[] columns = ChannelColumns(NUM_TAPS);

    // [output group][input group][tap][fragment]
    uint[] packed = new uint[outGroups * inGroups * NUM_TAPS * WORDS_PER_FRAGMENT];
    Parallel.For(0, outGroups, outGroup =>
    {
      for (int inGroup = 0; inGroup < inGroups; inGroup++)
      {
        for (int tap = 0; tap < NUM_TAPS; tap++)
        {
          int destIndex = ((outGroup * inGroups + inGroup) * NUM_TAPS + tap) * WORDS_PER_FRAGMENT;
          long sourceIndex = ((long)outGroup * GROUP * numIn + inGroup * GROUP) * NUM_TAPS + tap;
          PackFragment(source, sourceIndex, numIn * NUM_TAPS, columns, numOutUsed - outGroup * GROUP, packed.AsSpan(destIndex, WORDS_PER_FRAGMENT));
        }
      }
    });

    float[] bias = new float[outGroups * GROUP];
    block.biases.CopyTo(bias, 0);

    return new Conv(numIn, outGroups * GROUP, FusedConvKernels.Ptr(ToDevice(packed).DevicePointer),
                    FusedConvKernels.Ptr(ToDevice(bias).DevicePointer), packed.Length * sizeof(uint) / BYTES_PER_LINE);
  }


  SE LoadSE(LC0LegacyWeights.SEunit se)
  {
    int numHidden = se.b1.Length;
    int channelGroups = NumFilters / GROUP;

    // First layer: [hidden group][channel group][fragment]
    uint[] packed1 = PackMatrix(ToHalf(se.w1), NumFilters, numHidden);

    // Second layer, possibly with padding of the hidden units: [channel group][scale, offset][hidden group][fragment]
    int numHiddenPadded = NumSEGroups * GROUP;
    float[] w2Padded = new float[2 * NumFilters * numHiddenPadded];
    for (int i = 0; i < 2 * NumFilters; i++)
    {
      se.w2.AsSpan(i * numHidden, numHidden).CopyTo(w2Padded.AsSpan(i * numHiddenPadded));
    }
    Half[] source2 = ToHalf(w2Padded);
    uint[] packed2 = new uint[channelGroups * 2 * NumSEGroups * WORDS_PER_FRAGMENT];
    for (int channelGroup = 0; channelGroup < channelGroups; channelGroup++)
    {
      for (int part = 0; part < 2; part++)
      {
        for (int hiddenGroup = 0; hiddenGroup < NumSEGroups; hiddenGroup++)
        {
          long sourceIndex = ((long)part * NumFilters + channelGroup * GROUP) * numHiddenPadded + hiddenGroup * GROUP;
          PackFragment(source2, sourceIndex, numHiddenPadded, ConsecutiveColumns, GROUP,
                       packed2.AsSpan(((channelGroup * 2 + part) * NumSEGroups + hiddenGroup) * WORDS_PER_FRAGMENT, WORDS_PER_FRAGMENT));
        }
      }
    }

    // Biases of second layer: for each pair (p, p + 8) of a group the two scales and the two offsets.
    float[] b1 = new float[numHiddenPadded];
    se.b1.CopyTo(b1, 0);
    float[] b2 = new float[2 * NumFilters];
    for (int channelGroup = 0; channelGroup < channelGroups; channelGroup++)
    {
      for (int p = 0; p < GROUP / 2; p++)
      {
        int channel = channelGroup * GROUP + p;
        int dest = (channelGroup * (GROUP / 2) + p) * 4;
        b2[dest] = se.b2[channel];
        b2[dest + 1] = se.b2[channel + GROUP / 2];
        b2[dest + 2] = se.b2[NumFilters + channel];
        b2[dest + 3] = se.b2[NumFilters + channel + GROUP / 2];
      }
    }

    return new SE(FusedConvKernels.Ptr(ToDevice(packed1).DevicePointer), FusedConvKernels.Ptr(ToDevice(b1).DevicePointer),
                  FusedConvKernels.Ptr(ToDevice(packed2).DevicePointer), FusedConvKernels.Ptr(ToDevice(b2).DevicePointer));
  }


  PointConv LoadPointConv(float[] weights, float[] bias, int numIn)
    => new(numIn, bias.Length, FusedConvKernels.Ptr(ToDevice(PackMatrix(ToHalf(weights), numIn, bias.Length)).DevicePointer),
           FusedConvKernels.Ptr(ToDevice(bias).DevicePointer));


  static bool HasMLH(LC0LegacyWeights weights) => weights.moves_left?.weights != null;


  /// <summary>
  /// Row of the joint convolution which computes a specified channel of the moves left head.
  /// All are in the first four of the eight channel pairs of the third group.
  /// </summary>
  static int HeadConvRowOfMLHChannel(int channel) => MAX_VALUE_CHANNELS + (channel < 4 ? channel : channel + 4);


  PointConv LoadHeadConv(LC0LegacyWeights weights)
  {
    float[] joint = new float[(MAX_VALUE_CHANNELS + GROUP) * NumFilters];
    float[] bias = new float[MAX_VALUE_CHANNELS + GROUP];
    weights.value.weights.CopyTo(joint, 0);
    weights.value.biases.CopyTo(bias, 0);
    if (HasMLH(weights))
    {
      for (int channel = 0; channel < weights.moves_left.biases.Length; channel++)
      {
        int row = HeadConvRowOfMLHChannel(channel);
        weights.moves_left.weights.AsSpan(channel * NumFilters, NumFilters).CopyTo(joint.AsSpan(row * NumFilters));
        bias[row] = weights.moves_left.biases[channel];
      }
    }
    return LoadPointConv(joint, bias, NumFilters);
  }


  /// <summary>
  /// First fully connected layer of value and moves left heads, arranged as
  /// [group of 16 outputs][summation step][fragment], see the kernel HeadDense for the assignment of inputs to steps.
  /// </summary>
  (ulong weights, ulong bias) LoadHeadDense(LC0LegacyWeights weights)
  {
    const int NUM_SQUARES = 64;
    const int STEPS_VALUE = 128;
    const int STEPS_MLH = 32;
    const int STEPS = STEPS_VALUE + STEPS_MLH;

    int numValueInputs = weights.value.biases.Length * NUM_SQUARES;
    int numMLHInputs = HasMLH(weights) ? weights.moves_left.biases.Length * NUM_SQUARES : 0;
    Half[] sourceValue = ToHalf(weights.ip1_val_w);
    Half[] sourceMLH = numMLHInputs > 0 ? ToHalf(weights.ip1_mov_w) : null;

    uint[] packed = new uint[NUM_HIDDEN / GROUP * STEPS * WORDS_PER_FRAGMENT];
    Span<int> columns = stackalloc int[GROUP];
    for (int step = 0; step < STEPS; step++)
    {
      bool isValue = step < STEPS_VALUE;
      int numInputs = isValue ? numValueInputs : numMLHInputs;
      for (int k = 0; k < GROUP; k++)
      {
        int pair = (k & 7) >> 1;
        int squareOfPair = k >> 3;
        int channelOfPair = k & 1;
        int column = isValue ? ((step >> 6) * GROUP + (step & 1) * 4 + pair + channelOfPair * 8) * NUM_SQUARES + ((step >> 1) & 31) * 2 + squareOfPair
                             : (pair + channelOfPair * 4) * NUM_SQUARES + (step - STEPS_VALUE) * 2 + squareOfPair;
        columns[k] = column < numInputs ? column : -1;
      }

      int numRows = isValue ? weights.ip1_val_b.Length : (numMLHInputs > 0 ? weights.ip1_mov_b.Length : 0);
      for (int outGroup = 0; outGroup < NUM_HIDDEN / GROUP; outGroup++)
      {
        PackFragment(isValue ? sourceValue : sourceMLH, (long)outGroup * GROUP * numInputs, numInputs, columns, numRows - outGroup * GROUP,
                     packed.AsSpan((outGroup * STEPS + step) * WORDS_PER_FRAGMENT, WORDS_PER_FRAGMENT));
      }
    }

    float[] bias = new float[2 * NUM_HIDDEN];
    weights.ip1_val_b.CopyTo(bias, 0);
    if (numMLHInputs > 0)
    {
      weights.ip1_mov_b.CopyTo(bias, NUM_HIDDEN);
    }

    return (FusedConvKernels.Ptr(ToDevice(packed).DevicePointer), FusedConvKernels.Ptr(ToDevice(bias).DevicePointer));
  }


  /// <summary>
  /// Last layer of value and moves left heads: for each hidden unit the weights of the
  /// three value outputs (or possibly only one) and of moves left, followed by the biases.
  /// </summary>
  ulong LoadHeadFinal(LC0LegacyWeights weights)
  {
    float[] final = new float[(NUM_HIDDEN + 1) * 4];
    int numHiddenValue = weights.ip1_val_b.Length;
    for (int output = 0; output < weights.ip2_val_b.Length; output++)
    {
      for (int i = 0; i < numHiddenValue; i++)
      {
        final[i * 4 + output] = weights.ip2_val_w[output * numHiddenValue + i];
      }
      final[NUM_HIDDEN * 4 + output] = weights.ip2_val_b[output];
    }

    if (HasMLH(weights))
    {
      for (int i = 0; i < weights.ip1_mov_b.Length; i++)
      {
        final[i * 4 + 3] = weights.ip2_mov_w[i];
      }
      final[NUM_HIDDEN * 4 + 3] = weights.ip2_mov_b[0];
    }
    return FusedConvKernels.Ptr(ToDevice(final).DevicePointer);
  }

  #endregion


  #region Sharing

  /// <summary>
  /// Adds a reference. Must be balanced by a call to Release.
  /// </summary>
  /// <returns></returns>
  public FusedConvWeights AddReference()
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
