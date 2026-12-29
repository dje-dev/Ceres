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
using System.Threading;

using Ceres.Chess.NNBackends.CNET;
using Ceres.Chess.NNBackends.CNET.Processor;
using Ceres.Chess.NNEvaluators.TensorRT;

#endregion

namespace Ceres.Chess.NNEvaluators.CNET
{
  /// <summary>
  /// Evaluates the batches of NNEvaluatorCNET on the processor (CPU), for computers without a suitable
  /// graphics card.
  ///
  /// Every thread calculates positions of its own, because this gives the most positions per second. Only if
  /// there are fewer positions than threads (small batches, or the rest of a large one) several cores
  /// calculate a position together: 8 cores need about a sixth of the time of one.
  /// </summary>
  public sealed unsafe class CNETProcessorPool : INNEnginePool
  {
    /// <summary>
    /// A batch is calculated in parts, which have at least this many positions for each thread and
    /// altogether.
    /// </summary>
    const int MIN_POSITIONS_PER_THREAD = 8, MIN_PART_SIZE = 256;

    /// <summary>
    /// Where the outputs stand in the results of a position.
    /// </summary>
    static readonly (string Name, int Start, int Size)[] RESULTS = [("policy", 0, 1858), ("value", 1858, 3), ("unc", 1861, 1), ("value2", 1862, 3), ("action", 1865, 3 * 1858)];

    /// <summary>
    /// Number of threads.
    /// </summary>
    public int NumThreads => teams.Threads.NumThreads;

    readonly CNETProcessorTeams teams;
    readonly (string Name, int Size) input;
    readonly (string Name, int Size)[] outputs;
    readonly int[] starts; // of the outputs in the results of a position

    readonly Half* output;

    // The part of a batch which is calculated at present
    byte* partInput;
    int partCount;
    int numSingle; // so many positions are calculated by one thread each, the others by teams
    int teamSize;
    int next;
    readonly Action<int> calculate;

    readonly Lock useLock = new(); // held while a batch is calculated, so that Dispose waits for its end
    bool isDisposed;


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="file">the net</param>
    /// <param name="numThreads">number of threads (at most those of the processor), or 0 for all</param>
    public CNETProcessorPool(CNETFile file, int numThreads = 0)
    {
      input = file.Input;
      outputs = file.Outputs;
      starts = outputs.Select(o => RESULTS.Where(r => r.Name == o.Name && r.Size == o.Size).Select(r => r.Start).Append(-1).First()).ToArray();
      if (starts.Contains(-1))
      {
        throw new Exception($"{file.FileName} has outputs which cannot be calculated on the processor: {string.Join(", ", outputs.Select(o => o.Name))}.");
      }

      teams = CNETProcessorTeams.Get(file, numThreads > 0 ? Math.Min(numThreads, Environment.ProcessorCount) : Environment.ProcessorCount);
      MaxEngineBatchSize = Math.Max(MIN_POSITIONS_PER_THREAD, (MIN_PART_SIZE + NumThreads - 1) / NumThreads) * NumThreads;
      calculate = Calculate;
      try
      {
        output = (Half*)CNETProcessorNet.Allocate(NumOutputElements(MaxEngineBatchSize) * (long)sizeof(Half));
      }
      catch
      {
        teams.Release();
        throw;
      }
    }


    #region Properties

    public int InputElementsPerPosition => input.Size;
    public int OutputElementsPerPosition => outputs.Sum(o => o.Size);
    public long MaxTotalOutputSize => NumOutputElements(MaxEngineBatchSize);
    public int MaxEngineBatchSize { get; }
    public bool UseByteInputs => true;
    public string GetInputName(int index) => input.Name;
    public int PaddedBatchCapacity(int totalPositions) => totalPositions;

    public OutputTensorInfo[] GetOutputTensorInfo()
    {
      long offset = 0;
      OutputTensorInfo[] infos = new OutputTensorInfo[outputs.Length];
      for (int i = 0; i < infos.Length; i++)
      {
        infos[i] = new OutputTensorInfo(outputs[i].Name, offset, (long)outputs[i].Size * MaxEngineBatchSize);
        offset += CNETEngine.NumElements(MaxEngineBatchSize, outputs[i].Size);
      }
      return infos;
    }

    int NumOutputElements(int count) => outputs.Sum(o => CNETEngine.NumElements(count, o.Size));

    #endregion


    #region Evaluation

    /// <inheritdoc/>
    public void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler)
    {
      ArgumentOutOfRangeException.ThrowIfGreaterThan(totalPositions * (long)InputElementsPerPosition, input.Length);
      lock (useLock)
      {
        ObjectDisposedException.ThrowIf(isDisposed, this);
        fixed (byte* first = input)
        {
          for (int start = 0; start < totalPositions; start += MaxEngineBatchSize)
          {
            int count = Math.Min(MaxEngineBatchSize, totalPositions - start);
            CalculatePart(first + start * (long)InputElementsPerPosition, count);
            handler(start, count, count, (IntPtr)output, NumOutputElements(count));
          }
        }
      }
    }


    /// <summary>
    /// Evaluates a batch. The output has the layout of a single part: one tensor after the other, for
    /// totalPositions each.
    /// </summary>
    public void ProcessBytes(byte[] input, Half[] output, int totalPositions) => ProcessBytesWithHandler(input, totalPositions, (start, count, partSize, results, numElements) =>
    {
      int from = 0, to = 0;
      foreach ((_, int size) in outputs)
      {
        new ReadOnlySpan<Half>((Half*)results + from, count * size).CopyTo(output.AsSpan(to + start * size));
        from += CNETEngine.NumElements(partSize, size);
        to += totalPositions * size;
      }
    });


    void CalculatePart(byte* input, int count)
    {
      partInput = input;
      partCount = count;
      next = -1;

      // The positions which are left when every thread has had the same number
      int rest = count % NumThreads;
      teamSize = rest == 0 ? 1 : teams.TeamSize(rest);
      numSingle = teamSize == 1 ? count : count - rest;
      teams.Threads.Run(calculate, count >= NumThreads ? NumThreads : count * teamSize);
    }


    /// <summary>
    /// The work of a thread.
    /// </summary>
    void Calculate(int id)
    {
      float* results = teams.Results[id];
      for (int i = Interlocked.Increment(ref next); i < numSingle; i = Interlocked.Increment(ref next))
      {
        teams.Calculate(1, id, 0, partInput + i * (long)InputElementsPerPosition, results);
        Store(i, results);
      }

      int team = id / teamSize;
      int position = numSingle + team;
      if (position < partCount)
      {
        results = teams.Results[team * teamSize];
        teams.Calculate(teamSize, team, id % teamSize, partInput + position * (long)InputElementsPerPosition, results);
        if (id % teamSize == 0)
        {
          Store(position, results);
        }
      }
    }


    /// <summary>
    /// Puts the results of a position to their places in the output.
    /// </summary>
    void Store(int position, float* values)
    {
      Half* tensor = output;
      for (int k = 0; k < outputs.Length; k++)
      {
        int size = outputs[k].Size;
        CNETProcessor.Functions.ToHalf(values + starts[k], size, tensor + position * (long)size);
        tensor += CNETEngine.NumElements(partCount, size);
      }
    }


    // The batches of this engine have nothing to upload.
    public bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged => false;
    public void LaunchPrepared() => throw new InvalidOperationException("No batch is prepared.");
    public void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged => throw new InvalidOperationException("No batch is prepared.");

    static NotSupportedException OnlyBytes => new("The input of a .cnet engine consists of bytes.");

    public void Process(Half[] input, Half[] output, int totalPositions) => throw OnlyBytes;
    public void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler) => throw OnlyBytes;
    public void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput, SubBatchOutputHandler handler, Half[] fallbackBuffer) => throw OnlyBytes;

    #endregion


    #region Status messages

    /// <summary>
    /// Measures how long batches of some sizes take, and how many positions per second are evaluated. Takes
    /// about half a second.
    /// </summary>
    public string MeasureSpeed()
    {
      const double SECONDS_WARMUP = 0.15, SECONDS = 0.3;
      const byte FEATURE_VALUE = 100;
      const int SQUARES = 64, SQUARES_WITH_PIECES = 16, OWN_PIECE = 1, OTHER_PIECE = 7;

      // Pieces on both sides of the board, because policy and action are calculated for the moves of the
      // pieces.
      byte[] input = new byte[MaxEngineBatchSize * InputElementsPerPosition];
      int bytesPerSquare = InputElementsPerPosition / SQUARES;
      for (int i = 0; i < MaxEngineBatchSize * SQUARES; i++)
      {
        int square = i % SQUARES;
        int feature = square < SQUARES_WITH_PIECES ? OWN_PIECE + square % 6 : square >= SQUARES - SQUARES_WITH_PIECES ? OTHER_PIECE + square % 6 : 0;
        input[i * bytesPerSquare + feature] = FEATURE_VALUE;
      }

      double Milliseconds(int size)
      {
        const int NUM_REPETITIONS = 11;
        double[] times = new double[NUM_REPETITIONS];
        for (int i = 0; i < times.Length; i++)
        {
          long start = Stopwatch.GetTimestamp();
          ProcessBytesWithHandler(input, size, (_, _, _, _, _) => { });
          times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        return times.Order().ElementAt(NUM_REPETITIONS / 2);
      }

      // The operating system needs a moment until each of the new threads has a core of its own.
      for (long start = Stopwatch.GetTimestamp(); Stopwatch.GetElapsedTime(start).TotalSeconds < SECONDS_WARMUP;)
      {
        ProcessBytesWithHandler(input, NumThreads, (_, _, _, _, _) => { });
      }

      int[] sizes = new[] { 1, 8, NumThreads }.Distinct().Order().ToArray();
      string timings = string.Join(", ", sizes.Select(size => Milliseconds(size).ToString("F1")));

      long begin = Stopwatch.GetTimestamp();
      int numPositions = 0;
      do
      {
        ProcessBytesWithHandler(input, 2 * NumThreads, (_, _, _, _, _) => { });
        numPositions += 2 * NumThreads;
      }
      while (Stopwatch.GetElapsedTime(begin).TotalSeconds < SECONDS);
      double positionsPerSecond = numPositions / Stopwatch.GetElapsedTime(begin).TotalSeconds;

      return $"{ToString()}: batches=[{string.Join(", ", sizes)}] timings=[{timings}] ms, up to {positionsPerSecond:N0} positions/sec";
    }


    public override string ToString() => $"processor ({CNETProcessor.Description}), {NumThreads} threads";

    #endregion


    public void Dispose()
    {
      lock (useLock)
      {
        if (isDisposed)
        {
          return;
        }
        isDisposed = true;

        CNETProcessorNet.Free(output);
        teams.Release();
      }
    }
  }
}
