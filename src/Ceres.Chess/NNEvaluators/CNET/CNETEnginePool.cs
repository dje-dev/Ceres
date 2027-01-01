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
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;

using Ceres.Chess.NNBackends.CNET;
using Ceres.Chess.NNEvaluators.TensorRT;

#endregion

namespace Ceres.Chess.NNEvaluators.CNET
{
  /// <summary>
  /// Runs the batches of NNEvaluatorTensorRT with a CNETEngine in place of TensorRT engines.
  ///
  /// A batch may have any size. If it is larger than what the engine computes at once, it is split into parts. Two parts
  /// are always queued on the device while the results of the one before them are handled, so that the device never waits.
  /// </summary>
  public sealed class CNETEnginePool : INNEnginePool
  {
    readonly CNETEngine engine;
    readonly bool useGraphs;

    // The batch in progress: where it begins in the input, and its parts, in order
    int firstPosition;
    int numParts;
    int[] starts = new int[8];
    int[] counts = new int[8];


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="file">the net</param>
    /// <param name="gpuID">CUDA device index</param>
    /// <param name="useGraphs">if the kernels are launched as CUDA graphs</param>
    public CNETEnginePool(CNETFile file, int gpuID, bool useGraphs)
    {
      engine = new CNETEngine(file, gpuID, useGraphs);
      this.useGraphs = useGraphs;
    }


    #region Properties

    public int InputElementsPerPosition => engine.Input.Size;
    public int OutputElementsPerPosition => engine.Outputs.Sum(o => o.Size);
    public long MaxTotalOutputSize => engine.NumOutputElements(engine.MaxRunSize);
    public int MaxEngineBatchSize => engine.MaxRunSize;
    public int MaxPositionsWithoutWaiting => engine.SmallRunSize;
    public bool UseByteInputs => true;
    public string GetInputName(int index) => engine.Input.Name;

    public OutputTensorInfo[] GetOutputTensorInfo()
    {
      OutputTensorInfo[] infos = new OutputTensorInfo[engine.Outputs.Length];
      long offset = 0;
      for (int i = 0; i < infos.Length; i++)
      {
        (string name, int size) = engine.Outputs[i];
        infos[i] = new OutputTensorInfo(name, offset, (long)size * engine.MaxRunSize);
        offset += CNETEngine.NumElements(engine.MaxRunSize, size);
      }
      return infos;
    }

    #endregion


    #region Parts of a batch

    /// <summary>
    /// Divides a batch into parts of the full size and a rest.
    /// </summary>
    void Split(int totalPositions)
    {
      int max = engine.MaxRunSize;
      numParts = (totalPositions + max - 1) / max;
      if (numParts > starts.Length)
      {
        starts = new int[numParts * 2];
        counts = new int[numParts * 2];
      }
      for (int i = 0; i < numParts; i++)
      {
        starts[i] = i * max;
        counts[i] = Math.Min(max, totalPositions - i * max);
      }

      // Every run has costs which do not depend on its size, and below about a quarter of the full size the SMs are not
      // even all busy. A small rest is therefore shared with the part before it.
      if (numParts > 1 && counts[numParts - 1] < max / 4)
      {
        int both = max + counts[numParts - 1];
        counts[numParts - 2] = engine.RunSize((both + 1) / 2);
        counts[numParts - 1] = both - counts[numParts - 2];
        starts[numParts - 1] = starts[numParts - 2] + counts[numParts - 2];
      }
    }


    void Upload(int part, ReadOnlySpan<byte> input)
      => engine.Upload(part % CNETEngine.NUM_SLOTS, input.Slice((firstPosition + starts[part]) * engine.Input.Size, counts[part] * engine.Input.Size));

    void Launch(int part) => engine.Launch(part % CNETEngine.NUM_SLOTS, counts[part]);


    /// <summary>
    /// Waits for the parts of a batch whose first two parts were launched, launches the others and handles all results.
    /// </summary>
    void Complete(ReadOnlySpan<byte> input, SubBatchOutputHandler handler, Action deviceDone)
    {
      for (int part = 0; part < numParts; part++)
      {
        int slot = part % CNETEngine.NUM_SLOTS;
        engine.Wait(slot);

        // The slot of the part before this one is free again.
        if (part + 2 < numParts)
        {
          Upload(part + 2, input);
          Launch(part + 2);
        }
        if (part == numParts - 1)
        {
          deviceDone?.Invoke();
        }

        int runSize = engine.RunSize(counts[part]);
        handler(firstPosition + starts[part], counts[part], runSize, engine.Output(slot), engine.NumOutputElements(runSize));
      }
    }

    #endregion


    #region Evaluation

    /// <inheritdoc/>
    public int PaddedBatchCapacity(int totalPositions)
    {
      if (totalPositions <= 0)
      {
        return totalPositions;
      }

      // (May be called by another thread while a batch is in progress, therefore without Split. Only the last part has padding.)
      int fullParts = totalPositions / engine.MaxRunSize * engine.MaxRunSize;
      int rest = totalPositions - fullParts;
      return fullParts + (rest == 0 ? 0 : engine.RunSize(rest));
    }


    /// <inheritdoc/>
    public void SetInputBuffer(byte[] buffer, int numBytes) => SetInputBuffer(buffer, numBytes, false);

    /// <summary>
    /// See CNETEngine.SetInputBuffer.
    /// </summary>
    internal bool SetInputBuffer(byte[] buffer, int numBytes, bool isRegistered) => engine.SetInputBuffer(buffer, numBytes, isRegistered);


    /// <inheritdoc/>
    public void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler) => ProcessPart(input, 0, totalPositions, handler);


    /// <summary>
    /// Evaluates a part of the positions of an input.
    /// </summary>
    internal void ProcessPart(byte[] input, int firstPosition, int numPositions, SubBatchOutputHandler handler)
    {
      Prepare(input, firstPosition, numPositions);
      LaunchPrepared();
      Complete(input, handler, null);
    }


    /// <inheritdoc/>
    public bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged
    {
      Prepare(MemoryMarshal.AsBytes<TInput>(input), 0, totalPositions);
      return true;
    }


    void Prepare(ReadOnlySpan<byte> input, int firstPosition, int numPositions)
    {
      this.firstPosition = firstPosition;
      Split(numPositions);
      for (int part = 0; part < Math.Min(2, numParts); part++)
      {
        Upload(part, input);
      }
    }


    /// <inheritdoc/>
    public void LaunchPrepared()
    {
      for (int part = 0; part < Math.Min(2, numParts); part++)
      {
        Launch(part);
      }
    }


    /// <inheritdoc/>
    public void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged
      => Complete(MemoryMarshal.AsBytes<TInput>(input), handler, deviceDone);


    /// <summary>
    /// Evaluates a batch. The output has the layout of a single run: one tensor after the other, for totalPositions each.
    /// </summary>
    public void ProcessBytes(byte[] input, Half[] output, int totalPositions) => ProcessBytesWithHandler(input, totalPositions, CopyingHandler(output, totalPositions));


    /// <summary>
    /// A handler which copies the results of the parts of a batch to their places in the results of the whole batch.
    /// </summary>
    internal unsafe SubBatchOutputHandler CopyingHandler(Half[] output, int totalPositions) => (int start, int count, int runSize, IntPtr results, int numElements) =>
    {
      int from = 0, to = 0;
      foreach ((_, int size) in engine.Outputs)
      {
        new ReadOnlySpan<Half>((Half*)results + from, count * size).CopyTo(output.AsSpan(to + start * size));
        from += CNETEngine.NumElements(runSize, size);
        to += totalPositions * size;
      }
    };


    static NotSupportedException OnlyBytes => new("The input of a .cnet engine consists of bytes.");

    public void Process(Half[] input, Half[] output, int totalPositions) => throw OnlyBytes;
    public void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler) => throw OnlyBytes;
    public void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput, SubBatchOutputHandler handler, Half[] fallbackBuffer) => throw OnlyBytes;

    #endregion


    #region Status messages

    /// <summary>
    /// Describes what was loaded: the sizes of the runs, and the size of the net.
    /// </summary>
    public string Description(CNETFile file)
    {
      const int MAX_SIZES_LISTED = 6;

      int[] sizes = Enumerable.Range(1, engine.MaxRunSize).Select(engine.RunSize).Distinct().ToArray();
      string batches = sizes.Length <= MAX_SIZES_LISTED ? string.Join(", ", sizes) : $"{string.Join(", ", sizes.Take(MAX_SIZES_LISTED - 2))} ... {sizes[^1]}";
      string size = file.NumParameters > 0 ? $"{file.NumParameters / 1E6:F1}M parameters" : $"{engine.WeightBytes / 1E6:F0} MB of weights";
      string cache = engine.ReservedCacheBytes > 0 ? $", {engine.ReservedCacheBytes >> 20} MB of the L2 cache reserved" : "";
      return $"batches=[{batches}], larger ones in several runs, "
           + $"{(useGraphs ? "CUDA graphs (each built on first use)" : "no CUDA graphs")}{cache}, {size}";
    }


    /// <summary>
    /// Measures how long batches of some sizes take, including all transfers, and how many positions per second are evaluated
    /// when full runs are queued one behind the other. Takes about a third of a second.
    /// </summary>
    /// <param name="positionsPerSecond">the speed with full runs</param>
    /// <returns>description of the results</returns>
    public string MeasureSpeed(out double positionsPerSecond)
    {
      const int NUM_REPETITIONS = 5;
      const double SECONDS_WITH_FULL_RUNS = 0.25; // shorter, the device would not reach its power limit and seem faster than it is

      int max = engine.MaxRunSize;

      // Something like the features of a position. (With zeros the device would need less power, and be faster than it really is.)
      const double SHARE_NOT_ZERO = 0.1;
      const byte FEATURE_VALUE = 100;
      Random random = new(0);
      byte[] input = new byte[max * engine.Input.Size];
      for (int i = 0; i < input.Length; i++)
      {
        input[i] = random.NextDouble() < SHARE_NOT_ZERO ? FEATURE_VALUE : (byte)0;
      }

      void Start(int slot, int size)
      {
        engine.Upload(slot, input.AsSpan(0, size * engine.Input.Size));
        engine.Launch(slot, size);
      }

      double Milliseconds(int size)
      {
        double[] times = new double[NUM_REPETITIONS + 1];
        for (int i = 0; i < times.Length; i++)
        {
          long start = Stopwatch.GetTimestamp();
          Start(0, size);
          engine.Wait(0);
          times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        return times.Skip(1).Order().ElementAt(NUM_REPETITIONS / 2); // the first one had to build the CUDA graph
      }

      double PositionsPerSecond()
      {
        for (int run = 0; run < CNETEngine.NUM_SLOTS; run++)
        {
          Start(run, max);
          engine.Wait(run);
        }
        long start = Stopwatch.GetTimestamp();
        int numRuns = 0;
        Start(0, max);
        while (Stopwatch.GetElapsedTime(start).TotalSeconds < SECONDS_WITH_FULL_RUNS)
        {
          Start((numRuns + 1) % CNETEngine.NUM_SLOTS, max);
          engine.Wait(numRuns++ % CNETEngine.NUM_SLOTS);
        }
        double speed = numRuns * max / Stopwatch.GetElapsedTime(start).TotalSeconds;
        engine.Wait(numRuns % CNETEngine.NUM_SLOTS);
        return speed;
      }

      int[] sizes = new[] { 1, 8, 32, 64, 128, 256 }.Where(size => size <= 0.75 * max).Append(max).ToArray();
      string timings = string.Join(", ", sizes.Select(size => Milliseconds(size).ToString("F2")));
      positionsPerSecond = PositionsPerSecond();
      return $"({engine.DeviceName}): batches=[{string.Join(", ", sizes)}] timings=[{timings}] ms, up to {positionsPerSecond:N0} positions/sec";
    }

    #endregion


    public void Dispose() => engine.Dispose();

    public override string ToString() => engine.ToString();
  }
}
